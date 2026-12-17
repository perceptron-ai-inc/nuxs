"""Per-layer persistent FP8 launch derived from the pinned vLLM Apache-2.0 tile.

The fixed-grid FP8 launch is contributed by Perceptron. Arithmetic stays
in vLLM's tile. Derivation and source validation happen only during preparation;
a private function-global dictionary replaces the old process-global mutation.
Unknown source is rejected, never silently called persistent.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import linecache
import textwrap
from types import FunctionType, ModuleType
from typing import Any

import torch

from ...contract import UnsupportedProfileError
from ...weights import FP8_BLOCK_SIZE

# From this many route slots the GEMMs run on the fixed grid. Smaller batches do not fill the GPU.
MIN_ROUTE_SLOTS = 32768
MAX_INNER_DIM = 896
# Decorated fused_moe_kernel, including final LF, from the locked 0.27.1 Linux wheel.
_TILE_SHA256 = "2c427918b59d602dc6dc4eba0bef6b8075ae6133d2a909e6c685eef936b83152"
_PROGRAMS_PER_SM = 2
_TILE_NAME = "_local_fused_moe_tile"
_KERNEL_NAME = "_local_persistent_fused_moe_kernel"


def persistent_eligible(route_slots: int, inner_dim: int, *, fp8: bool) -> bool:
    """Return whether an FP8 projection qualifies for the fixed-grid launcher."""
    return fp8 and route_slots >= MIN_ROUTE_SLOTS and inner_dim <= MAX_INNER_DIM


def _persistent_source(kernel_source: str) -> str | None:
    """Source of the tile helper and the persistent kernel, or None for an unknown vLLM kernel."""
    if hashlib.sha256(kernel_source.encode()).hexdigest() != _TILE_SHA256:
        return None
    function = ast.parse(kernel_source).body[0]
    if not isinstance(function, ast.FunctionDef):
        return None
    arguments = function.args
    parameters = [argument.arg for argument in arguments.args]

    # vLLM launches one program per tile of the buffer's capacity. Null routes
    # can leave most of that grid idle. Instead, launch two programs per SM
    # and let each walk a stride of tile IDs up to the last live group.
    #
    # The hash above pins these statement positions. Keep vLLM's grouped
    # tile mapping and arithmetic, but turn its early returns (12 and 17)
    # into guards inside the loop. A return would skip later tiles assigned
    # to this program. Here -1 means padding, never a remote expert whose
    # output we need to zero.
    body = function.body
    mapping = body[2:10]  # num_pid_m through pid_n, after docstring and program_id
    function.body = [body[10], *body[13:17], *body[18:]]  # offs, token IDs, expert ID, arithmetic
    if any(isinstance(node, ast.Return) for node in ast.walk(function)):
        raise UnsupportedProfileError("persistent tile still contains an early return")

    signature = ast.unparse(arguments)
    function.name = _TILE_NAME
    function.decorator_list = []
    arguments.args[:0] = [ast.arg(arg="pid_m"), ast.arg(arg="pid_n")]
    passed = ", ".join(f"{name}={name}" for name in parameters)
    tile_of_program = textwrap.indent(ast.unparse(ast.Module(body=mapping, type_ignores=[])), "        ")
    return (
        f"{ast.unparse(ast.fix_missing_locations(function))}\n\n\n"
        f"def {_KERNEL_NAME}({signature}, PROGRAMS: tl.constexpr=1):\n"
        f"    live_blocks = tl.cdiv(tl.load(num_tokens_post_padded_ptr), BLOCK_SIZE_M)\n"
        f"    live_groups = tl.cdiv(live_blocks, GROUP_SIZE_M)\n"
        f"    live_ids = min(live_groups * GROUP_SIZE_M, tl.cdiv(EM, BLOCK_SIZE_M)) * tl.cdiv(N, BLOCK_SIZE_N)\n"
        f"    for pid in range(tl.program_id(axis=0), live_ids, PROGRAMS):\n"
        f"{tile_of_program}\n"
        f"        if pid_m < live_blocks:\n"
        f"            if tl.load(expert_ids_ptr + pid_m) != -1:\n"
        f"                {_TILE_NAME}(pid_m, pid_n, {passed})\n"
    )


@functools.cache
def _persistent_kernel(fused_moe: ModuleType) -> Any | None:
    stock = fused_moe.fused_moe_kernel
    try:
        source = _persistent_source(inspect.getsource(stock.fn))
    except (AttributeError, OSError, SyntaxError, TypeError):
        source = None
    if source is None:
        raise UnsupportedProfileError(
            "vLLM fused_moe_kernel source does not match the pinned persistent-grid transform"
        )
    # Triton reads kernel source through inspect, which finds generated code only in linecache.
    filename = f"<local persistent grid of {stock.fn.__module__}.{stock.fn.__qualname__}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    namespace = dict(vars(fused_moe))
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - source derived from the installed vLLM kernel
    jit = namespace["triton"].jit
    namespace[_TILE_NAME] = jit(namespace[_TILE_NAME])
    return jit(namespace[_KERNEL_NAME])


@functools.cache
def _programs(device: torch.device) -> int:
    return _PROGRAMS_PER_SM * int(torch.cuda.get_device_properties(device).multi_processor_count)


class _FixedGrid:
    """Stands in for vLLM's kernel during one launch: same arguments, fixed grid."""

    def __init__(self, stock: Any, persistent: Any, programs: int) -> None:
        self.stock, self.persistent, self.programs = stock, persistent, programs

    def __getitem__(self, grid: Any) -> Any:
        def launch(*args: Any, **kwargs: Any) -> Any:
            if (grid(kwargs) if callable(grid) else grid)[0] <= self.programs:
                return self.stock[grid](*args, **kwargs)
            return self.persistent[(self.programs,)](*args, PROGRAMS=self.programs, **kwargs)

        return launch


class PreparedGemmLauncher:
    """Own a native launcher and, only if eligible, its isolated fixed-grid twin."""

    def __init__(self, fused_moe: ModuleType, device: torch.device, *, persistent_eligible: bool) -> None:
        self.native = fused_moe.invoke_fused_moe_triton_kernel
        self.fixed = None
        self.programs = _programs(device) if persistent_eligible else 0
        if persistent_eligible:
            kernel = _persistent_kernel(fused_moe)
            namespace = dict(self.native.__globals__)
            namespace["fused_moe_kernel"] = _FixedGrid(fused_moe.fused_moe_kernel, kernel, self.programs)
            self.fixed = FunctionType(
                self.native.__code__,
                namespace,
                self.native.__name__,
                self.native.__defaults__,
                self.native.__closure__,
            )
            self.fixed.__kwdefaults__ = self.native.__kwdefaults__

    def __call__(self, *args: Any, route_slots: int, **kwargs: Any) -> None:
        """Use the persistent grid only for eligible FP8 projections with more than two tiles per SM."""
        eligible = persistent_eligible(
            route_slots,
            args[1].size(2),
            fp8=kwargs.get("use_fp8_w8a8", False) and kwargs.get("block_shape") == [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
        )
        if eligible:
            if self.fixed is None:
                raise UnsupportedProfileError("persistent FP8 launch was not prepared for this profile")
            self.fixed(*args, **kwargs)
        else:
            self.native(*args, **kwargs)
