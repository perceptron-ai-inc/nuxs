"""Literal E+M banks on the unmodified vLLM 0.27.1 fused_experts API.

Only fixture initialization is borrowed from LayerArm. No reference expert
computation, production route-drop kernel, loader or SDK overlay is executed.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import json
import sys
from importlib.metadata import distribution, version
from pathlib import Path
from types import CodeType

import torch
from bench_layer import LayerArm, LayerProfile
from bench_paired import native_manifest
from torch.nn import functional as F

from nuxs.contract import BackendUnavailableError, LogicalRoutes, UnsupportedProfileError
from nuxs.inference.local import _load_native
from nuxs.weights import FP8_BLOCK_SIZE, ExpertBankShape

# The BF16/block128 forward and tuning ABI, not every helper defined in the SDK.
STOCK_CALLABLES = {
    "model_executor.layers.fused_moe.fused_moe": (
        "write_zeros_to_output",
        "fused_moe_kernel",
        "invoke_fused_moe_triton_kernel",
        "dispatch_fused_moe_kernel",
        "get_config_file_name",
        "get_moe_configs",
        "_ensure_block_size_k_divisible",
        "get_default_config",
        "try_get_optimal_moe_config",
        "_prepare_expert_assignment",
        "fused_experts",
        "fused_experts_op",
        "_get_config_quant_dtype",
        "fused_experts_impl",
    ),
    "model_executor.layers.fused_moe.activation": ("apply_moe_activation",),
    "model_executor.layers.fused_moe.config": ("_get_config_dtype_str", "fp8_w8a8_moe_quant_config"),
    "model_executor.layers.fused_moe.utils": (
        "_fp8_quantize",
        "moe_kernel_quantize_input",
        "enable_swap_ab",
        "resolve_moe_use_td",
        "warn_if_moe_use_td_ineffective",
    ),
    "model_executor.layers.fused_moe.moe_align_block_size": ("moe_align_block_size",),
    "model_executor.layers.quantization.utils.fp8_utils": (
        "per_token_group_quant_fp8",
        "_per_token_group_quant_fp8",
        "_per_token_group_quant_fp8_colmajor",
    ),
    "_custom_ops": ("moe_align_block_size", "moe_sum", "scaled_fp8_quant"),
    "model_executor.layers.fused_moe": ("get_config",),
}


def _stock_operator_schema():
    native = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    for symbol, suffix in (
        ("moe_kernel_quantize_input", "utils"),
        ("moe_align_block_size", "moe_align_block_size"),
        ("apply_moe_activation", "activation"),
        ("enable_swap_ab", "utils"),
        ("resolve_moe_use_td", "utils"),
        ("warn_if_moe_use_td_ineffective", "utils"),
        ("_get_config_dtype_str", "config"),
    ):
        owner = importlib.import_module("vllm.model_executor.layers.fused_moe." + suffix)
        if getattr(native, symbol) is not getattr(owner, symbol):
            raise UnsupportedProfileError(f"stock control found a patched native import: {symbol}")
    utils = importlib.import_module("vllm.model_executor.layers.fused_moe.utils")
    fp8_utils = importlib.import_module("vllm.model_executor.layers.quantization.utils.fp8_utils")
    if utils.per_token_group_quant_fp8 is not fp8_utils.per_token_group_quant_fp8:
        raise UnsupportedProfileError("stock control found a patched native import: per_token_group_quant_fp8")
    ops = importlib.import_module("vllm._custom_ops")
    for suffix in ("fused_moe.utils", "fused_moe.moe_align_block_size", "quantization.utils.fp8_utils"):
        owner = importlib.import_module("vllm.model_executor.layers." + suffix)
        if owner.ops is not ops:
            raise UnsupportedProfileError(f"stock control found a patched native import: {owner.__name__}.ops")
    if native.ops is not ops:
        raise UnsupportedProfileError("stock control found a patched native import: fused_moe.ops")
    packet = torch.ops.vllm.fused_experts
    if type(packet) is not torch._ops.OpOverloadPacket or type(packet.default) is not torch._ops.OpOverload:
        raise UnsupportedProfileError("stock control found a patched native operator: vllm::fused_experts")
    schema = str(packet.default._schema)
    expected_schema = torch.library.infer_schema(
        native.fused_experts_op, mutates_args=[], op_name="vllm::fused_experts"
    )
    if schema != str(torch._C.parse_schema(expected_schema)) or not torch._C._dispatch_has_kernel_for_dispatch_key(
        "vllm::fused_experts", "CUDA"
    ):
        raise UnsupportedProfileError("stock control requires the native fused_experts CUDA ABI")
    return schema


def _stock_receipt():
    # The stock control needs Triton; importing fixtures for CPU checks does not.
    from triton.runtime.jit import JITFunction

    vllm_root = Path(distribution("vllm").locate_file("vllm")).resolve()
    manifest, hashes = native_manifest(vllm_root)
    admitted = {}
    for suffix, symbols in STOCK_CALLABLES.items():
        name = "vllm." + suffix
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(vllm_root):
            raise UnsupportedProfileError(f"stock control requires the installed vLLM distribution: {name}")
        source = path.read_bytes()
        code = compile(source, str(path), "exec", dont_inherit=True)
        definitions = {item.co_name: item for item in code.co_consts if isinstance(item, CodeType)}
        declarations = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        for symbol in symbols:
            original = definitions[symbol]
            decorators = [ast.unparse(item) for item in declarations[symbol].decorator_list]
            value = getattr(module, symbol, None)
            kind = "python"
            if decorators == ["triton.jit"] and type(value) is JITFunction:
                value, kind = value.fn, "triton.jit"
            elif decorators == ["functools.lru_cache"] and type(value) is functools._lru_cache_wrapper:
                value, kind = value.__wrapped__, "functools.lru_cache"
            elif decorators:
                raise UnsupportedProfileError(f"stock control found a patched callable: {name}.{symbol}")
            # Do not unwrap arbitrary __wrapped__/fn attributes supplied by a replacement.
            if not inspect.isfunction(value) or value.__code__ != original or value.__globals__ is not vars(module):
                raise UnsupportedProfileError(f"stock control found a patched callable: {name}.{symbol}")
            admitted[f"{name}.{symbol}"] = kind
    schema = _stock_operator_schema()
    libraries = {Path(p).resolve() for p in torch.ops.loaded_libraries if Path(p).is_file()}
    libraries.update(
        Path(module.__file__).resolve()
        for name, module in tuple(sys.modules.items())
        if name.startswith("vllm.")
        and getattr(module, "__file__", "")
        and str(module.__file__).endswith((".so", ".pyd"))
    )
    binaries = sorted(p.relative_to(vllm_root).as_posix() for p in libraries if p.is_relative_to(vllm_root))
    if not binaries:
        raise BackendUnavailableError("stock control could not identify loaded vLLM CUDA binaries")
    return {
        "loaded_callables": admitted,
        "native_operator": {"name": "vllm::fused_experts", "schema": schema, "dispatch_key": "CUDA"},
        "manifest_sha256": manifest,
        "loaded_cuda_binaries": {name: hashes[name] for name in binaries},
    }


def _literal_routes(logits, config):
    """Literal logical selection; null IDs remain positive physical bank IDs."""
    scores = logits.float() if config.score_function == "softmax" else logits.float().sigmoid()
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, : config.top_k].contiguous()
    real = ids < config.num_real_experts
    selected = logits.float().gather(1, ids)
    if config.score_function == "softmax":
        selected = selected.masked_fill(~real, -torch.inf)
        maximum = selected.max(dim=1, keepdim=True).values
        maximum = torch.where(real.any(dim=1, keepdim=True), maximum, 0)
        weights = torch.where(real, (selected - maximum).exp(), 0)
    else:
        weights = torch.where(real, selected.sigmoid(), 0)
    mass = weights.sum(dim=1, keepdim=True)
    weights = weights / torch.where(mass > 0, mass, 1)
    weights = torch.where((real.sum(dim=1, keepdim=True) == 1) & (mass > 0), real.float(), weights)
    return LogicalRoutes((weights * config.route_scale).contiguous(), ids.to(torch.int32))


def _recover_fp8(weight, scales):
    # LayerArm stores exact BF16 reconstructions of E4M3 times power-of-two scales.
    expanded = scales.repeat_interleave(FP8_BLOCK_SIZE, -2).repeat_interleave(FP8_BLOCK_SIZE, -1)
    quantized = (weight.float() / expanded).to(torch.float8_e4m3fn).contiguous()
    if not torch.equal((quantized.float() * expanded).to(weight.dtype), weight):
        raise UnsupportedProfileError("fixture FP8 reconstruction is not losslessly recoverable")
    return quantized


def _validate_literal_fixture(p, device, fp8):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise BackendUnavailableError("literal native control requires an existing CUDA device")
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise UnsupportedProfileError("literal comparison profile is SM90 only")
    if p.K > 32 or p.D % FP8_BLOCK_SIZE or p.F % FP8_BLOCK_SIZE:
        raise UnsupportedProfileError("literal comparison requires D,F multiples of 128 and K<=32")
    extra = p.M * (3 * p.F * p.D * (1 if fp8 else 2) + p.D * 2)
    if p.resident_bytes + extra > p.max_resident_bytes:
        raise UnsupportedProfileError("literal E+M fixture exceeds explicit allocation budget")


class LiteralNativeControl:
    """Run the installed vLLM kernels on the literal zero-expert control."""

    @torch.no_grad()
    def __init__(self, profile, device, *, fp8):
        p = LayerProfile(**profile) if isinstance(profile, dict) else profile
        p.validate()
        if p.training or p.fp8 != fp8:
            raise UnsupportedProfileError(
                "stock local controls are inference-only; factory precision must match profile"
            )
        self.device = torch.device(device)
        _validate_literal_fixture(p, self.device, fp8)
        self.native, _, quant = _load_native()
        source = _stock_receipt()
        activation = importlib.import_module("vllm.model_executor.layers.fused_moe.activation")
        package = importlib.import_module("vllm.model_executor.layers.fused_moe")
        envs = importlib.import_module("vllm.envs")
        if package.get_config() or envs.VLLM_TUNED_CONFIG_FOLDER is not None or envs.VLLM_BATCH_INVARIANT:
            raise UnsupportedProfileError(
                "stock control forbids config overrides, external tuning folders and batch-invariant mode"
            )
        fp8_utils = importlib.import_module("vllm.model_executor.layers.quantization.utils.fp8_utils")
        power2 = bool(fp8_utils.is_deep_gemm_e8m0_used()) if fp8 else None
        if fp8 and not power2:
            raise UnsupportedProfileError("local block128 comparison requires native power-of-two activation scales")
        fixture = LayerArm(p, "torch-reference", self.device)
        self.profile, self.config = p, fixture.config
        self.x, self.target = fixture.x, fixture.target
        self.shared, self.shared_gate = fixture.shared, fixture.shared_gate
        self.router = fixture.router
        self.logical_router = torch.cat((self.router[: p.E], self.router[-1:].expand(p.M, -1)), dim=0).contiguous()
        real_up, real_down = fixture.model.up.detach(), fixture.model.down.detach()
        if fp8:
            real_up = _recover_fp8(real_up, fixture.up_scales)
            real_down = _recover_fp8(real_down, fixture.down_scales)
        self.up = torch.zeros((p.E + p.M, 2 * p.F, p.D), dtype=real_up.dtype, device=self.device)
        self.down = torch.zeros((p.E + p.M, p.D, p.F), dtype=real_down.dtype, device=self.device)
        self.up[: p.E].copy_(real_up)
        self.down[: p.E].copy_(real_down)
        self.up_scales = self.down_scales = None
        block = [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE] if fp8 else None
        if fp8:
            # Native zero banks need finite positive scales even though their route weights are zero.
            up_shape, down_shape = ExpertBankShape(p.E + p.M, p.D, p.F).block128_scale_shapes()
            self.up_scales = torch.ones(up_shape, dtype=torch.float32, device=self.device)
            self.down_scales = torch.ones(down_shape, dtype=torch.float32, device=self.device)
            self.up_scales[: p.E].copy_(fixture.up_scales)
            self.down_scales[: p.E].copy_(fixture.down_scales)
            self.quant_config = quant.fp8_w8a8_moe_quant_config(self.up_scales, self.down_scales, block_shape=block)
        else:
            self.quant_config = quant.FUSED_MOE_UNQUANTIZED_CONFIG
        self.activation = activation.MoEActivation.SILU
        dtype = self.quant_config.config_name(torch.bfloat16)
        selected = self.native.try_get_optimal_moe_config(
            self.up.size(), self.down.size(), p.K, dtype, p.T, block_shape=block
        )
        filename = self.native.get_config_file_name(p.E + p.M, p.F, dtype, block)
        tuning_file = Path(self.native.__file__).resolve().parent / "configs" / filename
        if tuning_file.is_file():
            entries = json.loads(tuning_file.read_text())
            entries.pop("triton_version", None)
            closest = min(entries, key=lambda key: abs(int(key) - p.T))
            expected_tuning = entries[closest]
        else:
            expected_tuning = self.native.get_default_config(p.T, p.E + p.M, p.F, p.D, p.K, dtype, block)
        if dict(selected) != expected_tuning:
            raise UnsupportedProfileError("stock tuning cache differs from the declared installed file/default")
        self._receipt = {
            "native": True,
            "backend": "vllm_stock_fused_experts_literal_EplusM",
            "control": "literal_EplusM_real_plus_M_distinct_zero_banks",
            "physical_experts": p.E + p.M,
            "real_experts": p.E,
            "null_banks": p.M,
            "null_ids": "positive logical IDs E..E+M-1; no remap or filtering",
            "zero_score_real_routes": "retained",
            "expert_map": None,
            "router": "literal E+M BF16 projection, stable real-first selection, selected-real normalization",
            "shared": "same fixture sigmoid-gated additive branch" if p.shared else "absent",
            "training": False,
            "dependencies": {
                "vllm": version("vllm"),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "triton": version("triton"),
                **source,
            },
            "kernel": "vllm.model_executor.layers.fused_moe.fused_moe.fused_experts",
            "tuning": {
                "expert_count": p.E + p.M,
                "selected": dict(selected),
                "file": filename if tuning_file.is_file() else None,
                "policy": "installed stock file or stock default; no override",
            },
            "quant_profile": {
                "weights": "E4M3FN block128" if fp8 else "BF16",
                "activation": "dynamic native per-token group128 E4M3FN" if fp8 else "BF16",
                "power_of_two_activation_scales": power2,
                "null_weight_scales": 1.0 if fp8 else None,
                "silu": "unmodified upstream fused SiLU-and-multiply; no private masked producer",
            },
            "setup_excluded": [
                "fixture initialization",
                "literal router/bank materialization",
                "FP8 recovery",
                "native binding admission",
                "tuning resolution",
            ],
            "qualification": "unqualified until actual CUDA oracle and paired measurements pass; not publication proof",
        }

    def execution_receipt(self):
        return json.loads(json.dumps(self._receipt))

    def _apply_experts(self, routes):
        return self.native.fused_experts(
            self.x,
            self.up,
            self.down,
            routes.weights,
            routes.expert_ids,
            activation=self.activation,
            apply_router_weight_on_input=False,
            global_num_experts=self.profile.E + self.profile.M,
            expert_map=None,
            quant_config=self.quant_config,
        )

    @torch.no_grad()
    def execute(self):
        logits = F.linear(self.x, self.logical_router)
        self.last_routes = _literal_routes(logits, self.config)
        output = self._apply_experts(self.last_routes)
        if self.shared is not None:
            shared = self.shared(self.x)
            gate = torch.sigmoid(self.shared_gate(self.x).float()).to(self.x.dtype)
            output = (output + (shared * gate).to(self.x.dtype)).to(self.x.dtype)
        return output

    def run(self):
        output = self.execute()
        return {"output": output.detach().clone()}


def bf16_control(profile, device):
    return LiteralNativeControl(profile, device, fp8=False)


def fp8_control(profile, device):
    return LiteralNativeControl(profile, device, fp8=True)
