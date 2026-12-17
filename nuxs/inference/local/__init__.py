"""Fixed-capacity local BF16 / block128 E4M3 inference; no reference fallback.

Weights use native concatenated gate/up [E,2F,D] and down [E,D,F] layouts.
Preparation owns workspaces, not weights. Returned output is borrowed until the
next call; one executor must not be called concurrently or on multiple streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.nn.functional as F

from ..._native import VERSIONS, require_hopper, require_runtime
from ...contract import (
    BackendUnavailableError,
    GatedActivation,
    NullExpertConfig,
    UnsupportedProfileError,
    to_execution_routes,
)
from ...routing import route, validate_geometry
from ...weights import FP8_BLOCK_SIZE, expert_bank_shape
from .persistent_gemm import MIN_ROUTE_SLOTS, PreparedGemmLauncher, persistent_eligible

if TYPE_CHECKING:
    from types import ModuleType

_MAX_TOP_K = 32
_MAX_DECODE_TOKENS = 32
_MIN_FUSED_PREFILL_TOKENS = 4096
_ACTIVATION_TOKEN_GRID_MIN_ROUTES = 32768
_MAX_FAST_ALIGN_TOKENS = 8
_DECODE_TOP_K = 8
_DECODE_BLOCK_M = 16
_PREFILL_BLOCK_M = 128
_MIN_PADDED_ROUTER_TOKENS = 129
_ROUTER_ROW_ALIGNMENT = 8


class _SharedMode(StrEnum):
    ABSENT = "absent"
    UNGATED_ADDITIVE = "ungated_additive"
    SIGMOID_GATED_ADDITIVE = "sigmoid_gated_additive"


class AlignmentPath(StrEnum):
    """Prepared route alignment kernel."""

    NATIVE = "native"
    DECODE16 = "decode16"
    PARALLEL = "parallel"


class Gemm1Path(StrEnum):
    """Prepared first projection and activation kernel policy."""

    NATIVE = "native"
    FUSED_BF16_DECODE = "fused_bf16_decode"
    FUSED_BF16_PREFILL = "fused_bf16_prefill"


class Gemm2Path(StrEnum):
    """Prepared second projection and reduction kernel policy."""

    NATIVE = "native"
    ATOMIC_FP32 = "atomic_fp32"


class ActivationPath(StrEnum):
    """Where the prepared executor applies the expert gate."""

    FP8_INPUT_GRID = "private_fp8_token_grid"
    FP8_ROUTE_GRID = "private_fp8_route_grid"
    FUSED_BF16 = "fused_bf16"
    VALID_ROUTE_BF16 = "valid_route_bf16"


@dataclass(frozen=True)
class LocalPaths:
    """Record the chosen local kernel paths and their persistent-GEMM eligibility."""

    alignment: AlignmentPath
    gemm1: Gemm1Path
    gemm2: Gemm2Path
    activation: ActivationPath
    persistent_mm1_eligible: bool
    persistent_mm2_eligible: bool


class _LocalGeometry(TypedDict):
    num_tokens: int
    num_experts: int
    hidden_dim: int
    intermediate_dim: int
    top_k: int
    fp8: bool


class LocalExecutionReceipt(_LocalGeometry):
    """JSON-ready description of a prepared local execution profile."""

    backend: str
    vllm: str
    architecture: str
    alignment: AlignmentPath
    gemm1: Gemm1Path
    gemm2: Gemm2Path
    activation: GatedActivation
    activation_path: ActivationPath
    persistent_mm1_eligible: bool
    persistent_mm2_eligible: bool
    batch_invariant: bool
    fp8_scale_contract: str | None
    output_ownership: str
    native_gemm_config: dict[str, int]


class _RouterFields(TypedDict):
    router_padded: bool
    physical_rows: int
    projection_rows: int
    near_tie_quality_parity: str


class RouterProjectionReceipt(_RouterFields):
    """Physical and padded row counts under the requested batch policy."""

    batch_invariant: bool


def _fp8_activation_path(slots: int) -> ActivationPath:
    if slots >= _ACTIVATION_TOKEN_GRID_MIN_ROUTES:
        return ActivationPath.FP8_INPUT_GRID
    return ActivationPath.FP8_ROUTE_GRID


def select_local_paths(
    *, num_tokens: int, top_k: int, block_m: int, hidden_dim: int, intermediate_dim: int, fp8: bool
) -> LocalPaths:
    """Choose alignment, projection and activation kernels for this shape and precision."""
    if min(num_tokens, top_k, block_m, hidden_dim, intermediate_dim) <= 0:
        raise UnsupportedProfileError("local geometry must be positive")
    decode = num_tokens <= _MAX_DECODE_TOKENS
    fused_m = _DECODE_BLOCK_M if decode else _PREFILL_BLOCK_M
    fused = not fp8 and (decode or num_tokens >= _MIN_FUSED_PREFILL_TOKENS) and block_m % fused_m == 0
    decode_layout = top_k == _DECODE_TOP_K and block_m == _DECODE_BLOCK_M
    atomic = fused and decode and decode_layout and intermediate_dim * top_k >= hidden_dim
    slots = num_tokens * top_k
    fused_path = Gemm1Path.FUSED_BF16_DECODE if decode else Gemm1Path.FUSED_BF16_PREFILL
    if fp8:
        activation = _fp8_activation_path(slots)
    else:
        activation = ActivationPath.FUSED_BF16 if fused else ActivationPath.VALID_ROUTE_BF16
    return LocalPaths(
        AlignmentPath.DECODE16
        if num_tokens <= _MAX_FAST_ALIGN_TOKENS and decode_layout
        else AlignmentPath.PARALLEL
        if slots >= MIN_ROUTE_SLOTS
        else AlignmentPath.NATIVE,
        fused_path if fused else Gemm1Path.NATIVE,
        Gemm2Path.ATOMIC_FP32 if atomic else Gemm2Path.NATIVE,
        activation,
        persistent_eligible(slots, hidden_dim, fp8=fp8),
        persistent_eligible(slots, intermediate_dim, fp8=fp8),
    )


def router_padding_eligible(*, num_tokens: int, rows: int, has_bias: bool, batch_invariant: bool) -> bool:
    """Return whether the router can pad its physical rows for a larger batch."""
    return (
        num_tokens >= _MIN_PADDED_ROUTER_TOKENS
        and rows % _ROUTER_ROW_ALIGNMENT != 0
        and not has_bias
        and not batch_invariant
    )


def validate_local_profile(
    config: NullExpertConfig,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    num_tokens: int,
    up_scales: torch.Tensor | None = None,
    down_scales: torch.Tensor | None = None,
) -> _LocalGeometry:
    """Validate metadata before any CUDA/backend import (including on CPU)."""
    if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens <= 0:
        raise UnsupportedProfileError("num_tokens must be a positive integer fixed before capture")
    shape = expert_bank_shape(up, down)
    e, d, f = shape
    if e != config.num_real_experts:
        raise UnsupportedProfileError("expert banks must match the configured real expert count")
    if not up.is_contiguous() or not down.is_contiguous():
        raise UnsupportedProfileError("native expert banks must be contiguous")
    fp8 = up.dtype == torch.float8_e4m3fn
    if not fp8 and up.dtype != torch.bfloat16:
        raise UnsupportedProfileError("local experts support only BF16 or E4M3fn block128 W8A8")
    if fp8:
        shape.validate_block128_scales(up.device, up_scales, down_scales)
    elif up_scales is not None or down_scales is not None:
        raise UnsupportedProfileError("BF16 weights must not carry quantization scales")
    if config.top_k > _MAX_TOP_K:
        raise UnsupportedProfileError(f"local routing supports top_k<={_MAX_TOP_K}")
    validate_geometry(config)
    return {
        "num_tokens": num_tokens,
        "num_experts": e,
        "hidden_dim": d,
        "intermediate_dim": f,
        "top_k": config.top_k,
        "fp8": fp8,
    }


@cache
def _load_native() -> tuple[ModuleType, ModuleType, ModuleType]:
    # vLLM registers native CUDA operators on import, even for metadata-only callers.
    try:
        require_runtime("vllm")
        ops = import_module("vllm._custom_ops")
        config = import_module("vllm.model_executor.layers.fused_moe.config")
        fused_moe = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    except (ImportError, OSError) as exc:
        raise BackendUnavailableError("the pinned vLLM CUDA/Triton runtime is unavailable") from exc
    return fused_moe, ops, config


class LocalMoE:
    """Prepared single-device executor. Construct with :func:`prepare_local`.

    Input/logit shapes are fixed, route count is device-resident, and no live
    count is copied to the host. Workspaces are retained by this object for graph
    replay. Do not mutate weight storage or destroy the executor while a graph
    references it. Input/output tensors may not alias expert workspace storage.
    """

    @torch.no_grad()
    def __init__(
        self,
        config: NullExpertConfig,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        num_tokens: int,
        up_scales: torch.Tensor | None = None,
        down_scales: torch.Tensor | None = None,
        batch_invariant: bool = False,
    ) -> None:
        geometry = validate_local_profile(
            config, up, down, num_tokens=num_tokens, up_scales=up_scales, down_scales=down_scales
        )
        require_hopper(up.device)
        self.native, self.ops, quant = _load_native()
        # Importing the JIT kernels requires Triton, unlike the CPU profile checks.
        from . import kernels

        self.k = kernels
        self.config, self.up, self.down = config, up, down
        self._shared_mode = _SharedMode(config.shared_expert_mode)
        self.up_scales, self.down_scales = up_scales, down_scales
        self.t, self.d, self.f = num_tokens, geometry["hidden_dim"], geometry["intermediate_dim"]
        self.fp8, self.batch_invariant = geometry["fp8"], bool(batch_invariant)
        self.device = up.device
        self.block_shape = [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE] if self.fp8 else None
        qconfig = (
            quant.fp8_w8a8_moe_quant_config(up_scales, down_scales, block_shape=self.block_shape)
            if self.fp8
            else quant.FUSED_MOE_UNQUANTIZED_CONFIG
        )
        self.native_config = self.native.try_get_optimal_moe_config(
            up.size(),
            down.size(),
            config.top_k,
            qconfig.config_name(torch.bfloat16),
            num_tokens,
            block_shape=self.block_shape,
        )
        self.block_m = self.native_config["BLOCK_SIZE_M"]
        self.paths = select_local_paths(
            num_tokens=num_tokens,
            top_k=config.top_k,
            block_m=self.block_m,
            hidden_dim=self.d,
            intermediate_dim=self.f,
            fp8=self.fp8,
        )
        self.launch = PreparedGemmLauncher(
            self.native,
            self.device,
            persistent_eligible=self.paths.persistent_mm1_eligible or self.paths.persistent_mm2_eligible,
        )
        slots, e = self.t * config.top_k, config.num_real_experts
        capacity = (
            slots * _DECODE_BLOCK_M
            if self.paths.alignment is AlignmentPath.DECODE16
            else slots + e * (self.block_m - 1)
        )
        self.sorted_ids = torch.empty(capacity, dtype=torch.int32, device=self.device)
        self.expert_ids = torch.empty(
            (capacity + self.block_m - 1) // self.block_m, dtype=torch.int32, device=self.device
        )
        self.live_padded = torch.empty(1, dtype=torch.int32, device=self.device)
        self.expert_map = torch.arange(e, dtype=torch.int32, device=self.device)
        self.counts = torch.empty(e, dtype=torch.int32, device=self.device)
        self.cursors = torch.empty_like(self.counts)
        # GEMM1 dies before GEMM2; retain the native workspace alias, not two full banks.
        self.workspace2 = torch.empty(slots * max(2 * self.f, self.d), dtype=torch.bfloat16, device=self.device)
        self.mm1 = self.workspace2[: slots * 2 * self.f].view(self.t, config.top_k, 2 * self.f)
        self.mm2 = self.workspace2[: slots * self.d].view(self.t, config.top_k, self.d)
        self.output = torch.empty((self.t, self.d), dtype=torch.bfloat16, device=self.device)
        self.combined = torch.empty_like(self.output)
        self.atomic_output = (
            self.mm1.view(torch.float32).reshape(-1)[: self.t * self.d].view(self.t, self.d)
            if self.paths.gemm2 is Gemm2Path.ATOMIC_FP32
            else None
        )
        # GEMM2 consumes activations in the same precision as the expert banks.
        self.activated = up.new_empty((slots, self.f))
        if self.fp8:
            self.input_fp8 = up.new_empty((self.t, self.d))
            self.input_scales = up.new_empty((self.t, self.d // FP8_BLOCK_SIZE), dtype=torch.float32)
            self.activation_scales = up.new_empty((slots, self.f // FP8_BLOCK_SIZE), dtype=torch.float32)
        else:
            self.input_fp8 = self.input_scales = self.activation_scales = None
        self.receipt = LocalExecutionReceipt(
            backend="local_triton_real_route_drop",
            vllm=VERSIONS["vllm"],
            architecture="sm90",
            alignment=self.paths.alignment,
            gemm1=self.paths.gemm1,
            gemm2=self.paths.gemm2,
            activation=config.activation,
            activation_path=self.paths.activation,
            persistent_mm1_eligible=self.paths.persistent_mm1_eligible,
            persistent_mm2_eligible=self.paths.persistent_mm2_eligible,
            batch_invariant=self.batch_invariant,
            fp8_scale_contract="power2_scale_floor_1e-10" if self.fp8 else None,
            output_ownership="borrowed_until_next_call",
            native_gemm_config=dict(self.native_config),
            **geometry,
        )

    def _align(self, ids: torch.Tensor) -> None:
        e, slots = self.config.num_real_experts, ids.numel()
        match self.paths.alignment:
            case AlignmentPath.DECODE16:
                self.k._local_decode_fast_align(
                    ids,
                    self.expert_map,
                    self.sorted_ids,
                    self.expert_ids,
                    self.live_padded,
                    num_experts=e,
                    topk=self.config.top_k,
                )
            case AlignmentPath.PARALLEL:
                self.sorted_ids.fill_(slots)
                self.counts.zero_()
                grid = ((slots + 255) // 256,)
                self.k._local_align_count_kernel[grid](ids, self.expert_map, self.counts, slots, e, BLOCK=256)
                blocks = self.expert_ids.numel()
                self.k._local_align_layout_kernel[((blocks + 15) // 16,)](
                    self.counts,
                    self.cursors,
                    self.expert_ids,
                    self.live_padded,
                    e,
                    blocks,
                    self.block_m,
                    EXPERTS=1 << (e - 1).bit_length(),
                    BLOCKS=16,
                )
                self.k._local_align_scatter_kernel[grid](
                    ids, self.expert_map, self.cursors, self.sorted_ids, slots, e, BLOCK=256
                )
            case AlignmentPath.NATIVE:
                self.ops.moe_align_block_size(
                    ids, e, self.block_m, self.sorted_ids, self.expert_ids, self.live_padded, self.expert_map
                )

    def _gemm(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        x_scales: torch.Tensor | None,
        weight_scales: torch.Tensor | None,
        route_weights: torch.Tensor | None,
        ids: torch.Tensor,
        *,
        top_k: int,
    ) -> None:
        self.launch(
            x,
            weights,
            output,
            x_scales,
            weight_scales,
            route_weights,
            self.sorted_ids,
            self.expert_ids,
            self.live_padded,
            route_weights is not None,
            top_k,
            self.native_config,
            compute_type=self.k.tl.bfloat16,
            use_fp8_w8a8=self.fp8,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=self.block_shape,
            B_bias=None,
            route_slots=ids.numel(),
        )

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        *,
        expert_bias: torch.Tensor | None = None,
        shared_output: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the prepared routes and return a borrowed output valid until the next call."""
        if x.shape != (self.t, self.d) or x.dtype != torch.bfloat16 or x.device != self.device or not x.is_contiguous():
            raise UnsupportedProfileError(f"expected contiguous BF16 input [{self.t},{self.d}] on {self.device}")
        if (
            logits.shape != (self.t, self.config.num_real_experts + 1)
            or logits.device != self.device
            or logits.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise UnsupportedProfileError("logits must be BF16/FP32 physical [T,E+1] on the prepared device")
        self._validate_shared(shared_output, shared_gate)
        routes = to_execution_routes(
            route(logits, self.config, expert_bias=expert_bias, backend="triton"), self.config.num_real_experts
        )
        ids, weights = routes.expert_ids.to(torch.int32).contiguous(), routes.weights.contiguous()
        self._align(ids)
        activation, activation_scales = self.activated, self.activation_scales
        match self.paths.gemm1:
            case Gemm1Path.FUSED_BF16_DECODE | Gemm1Path.FUSED_BF16_PREFILL:
                self.k._local_fused_gemm1(
                    x,
                    self.up,
                    activation,
                    sorted_token_ids=self.sorted_ids,
                    expert_ids=self.expert_ids,
                    num_tokens_post_padded=self.live_padded,
                    topk=self.config.top_k,
                    align_block_m=self.block_m,
                    decode=self.paths.gemm1 is Gemm1Path.FUSED_BF16_DECODE,
                    activation=self.config.activation,
                )
            case Gemm1Path.NATIVE:
                source, scales = x, None
                if self.fp8:
                    source, scales = self.input_fp8, self.input_scales
                    assert source is not None
                    assert scales is not None
                    self.k._quantize_input(x, source, scales)
                self._gemm(source, self.up, self.mm1, scales, self.up_scales, None, ids, top_k=self.config.top_k)
                if activation_scales is None:
                    self.k._local_gated_activation_valid_routes(
                        self.mm1,
                        activation,
                        topk_ids=ids,
                        expert_map=self.expert_map,
                        activation=self.config.activation,
                    )
                else:
                    self.k._gated_activation_per_block_quant_routes(
                        self.mm1,
                        topk_ids=ids,
                        expert_map=self.expert_map,
                        path=self.paths.activation,
                        store_nulls=False,  # GEMM2 skips null rows, so their contents can stay stale.
                        output=activation,
                        scales=activation_scales,
                        activation=self.config.activation,
                    )
        if self.atomic_output is not None:
            self.atomic_output.zero_()
            self.k._local_decode_atomic_gemm2(
                activation,
                self.down,
                self.atomic_output,
                topk_weights=weights,
                sorted_token_ids=self.sorted_ids,
                expert_ids=self.expert_ids,
                num_tokens_post_padded=self.live_padded,
            )
            self.output.copy_(self.atomic_output)
        else:
            self._gemm(activation, self.down, self.mm2, activation_scales, self.down_scales, weights, ids, top_k=1)
            self.k._local_moe_sum_valid_routes(self.mm2, self.output, topk_ids=ids, expert_map=self.expert_map)
        if shared_output is None:
            return self.output
        if shared_gate is None:
            torch.add(shared_output, self.output, out=self.combined)
        else:
            self.k._local_gated_shared_combine(self.output, shared_output, shared_gate, self.combined)
        return self.combined

    def _validate_shared(self, shared: torch.Tensor | None, gate: torch.Tensor | None) -> None:
        match self._shared_mode:
            case _SharedMode.ABSENT:
                if shared is not None or gate is not None:
                    raise UnsupportedProfileError("shared branch is absent in this configuration")
                return
            case _SharedMode.UNGATED_ADDITIVE:
                if gate is not None:
                    raise UnsupportedProfileError("ungated additive shared branch must not receive a gate")
            case _SharedMode.SIGMOID_GATED_ADDITIVE:
                if (
                    gate is None
                    or gate.shape != (self.t, 1)
                    or gate.dtype != torch.bfloat16
                    or gate.device != self.device
                ):
                    raise UnsupportedProfileError("gated shared branch requires already-sigmoided BF16 [T,1] gate")
        if (
            shared is None
            or shared.shape != (self.t, self.d)
            or shared.dtype != torch.bfloat16
            or shared.device != self.device
        ):
            raise UnsupportedProfileError("configured shared branch requires BF16 [T,D] output on the prepared device")


def prepare_local(
    config: NullExpertConfig,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    num_tokens: int,
    up_scales: torch.Tensor | None = None,
    down_scales: torch.Tensor | None = None,
    batch_invariant: bool = False,
) -> LocalMoE:
    """Borrow local expert banks and allocate workspaces for a fixed token count."""
    return LocalMoE(
        config,
        up,
        down,
        num_tokens=num_tokens,
        up_scales=up_scales,
        down_scales=down_scales,
        batch_invariant=batch_invariant,
    )


class RouterProjection:
    """Project tokens onto the router rows and discard any padding columns.

    Padding can change the selected experts near a tie. The projection skips
    padding for small batches, aligned rows, biased routers and batch-invariant
    execution. Otherwise it keeps a padded copy of the weights. Call refresh()
    after updating weights and before warmup or capture. Do not refresh while
    a graph still refers to the copy.
    """

    def __init__(
        self, weight: torch.Tensor, *, num_tokens: int, bias: torch.Tensor | None = None, batch_invariant: bool = False
    ) -> None:
        if weight.ndim != 2 or not weight.is_floating_point() or weight.shape[0] < 2 or weight.shape[1] == 0:
            raise UnsupportedProfileError("router weight must be floating point physical [E+1,D]")
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens <= 0:
            raise UnsupportedProfileError("router token count must be a positive integer")
        if bias is not None and (
            bias.shape != (weight.shape[0],) or bias.device != weight.device or bias.dtype != weight.dtype
        ):
            raise UnsupportedProfileError("router bias must match the physical router rows, device and dtype")
        self.weight, self.bias, self.num_tokens = weight, bias, num_tokens
        self.padded = router_padding_eligible(
            num_tokens=num_tokens, rows=weight.shape[0], has_bias=bias is not None, batch_invariant=batch_invariant
        )
        self.projected_weight = (
            F.pad(weight.detach(), (0, 0, 0, -weight.shape[0] % _ROUTER_ROW_ALIGNMENT)) if self.padded else weight
        )
        self.receipt = RouterProjectionReceipt(
            router_padded=self.padded,
            batch_invariant=bool(batch_invariant),
            physical_rows=weight.shape[0],
            projection_rows=self.projected_weight.shape[0],
            near_tie_quality_parity="not_established",
        )

    @torch.no_grad()
    def refresh(self) -> None:
        """Refresh the padded snapshot after a weight transfer and before capture."""
        if self.padded:
            self.projected_weight.zero_()
            self.projected_weight[: self.weight.shape[0]].copy_(self.weight)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Project the prepared batch and return only the physical router logits."""
        if (
            x.shape != (self.num_tokens, self.weight.shape[1])
            or x.device != self.weight.device
            or x.dtype != self.weight.dtype
        ):
            raise UnsupportedProfileError(
                f"expected router input [{self.num_tokens},{self.weight.shape[1]}] "
                f"with dtype {self.weight.dtype} on {self.weight.device}"
            )
        return F.linear(x, self.projected_weight, self.bias)[:, : self.weight.shape[0]]
