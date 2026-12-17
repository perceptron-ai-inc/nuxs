"""Explicit post-load, per-layer vLLM 0.27.1 integration.

Nothing is registered or replaced at import. The owner calls the returned adapter
instead of the original layer at its local forward seam. The native layer and its
weight/scale storage are borrowed unchanged; no synthetic null expert bank is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..._native import require_hopper
from ...contract import NullExpertConfig, UnsupportedProfileError
from ...weights import FP8_BLOCK_SIZE
from . import LocalExecutionReceipt, LocalMoE, RouterProjection, _load_native, _RouterFields, prepare_local


class VllmLocalReceipt(LocalExecutionReceipt, _RouterFields):
    """Combined execution and router profile with one shared batch-invariance policy."""

    integration: str
    online_weight_sync: str


def _experts(layer: Any) -> Any:
    try:
        experts = layer.quant_method.moe_kernel.fused_experts
    except AttributeError as exc:
        raise UnsupportedProfileError("layer has no post-load modular TritonExperts instance") from exc
    return experts


def _fingerprint(tensors: tuple[torch.Tensor, ...]) -> tuple[Any, ...]:
    return tuple(
        (id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device, None if t.is_inference() else t._version)
        for t in tensors
    )


@dataclass
class VllmLocalLayer:
    """An explicit local call site, never a process-global SDK patch.

    Prepare after final weight loading and before warmup/capture. Call
    assert_weights_unchanged before capture/serving. Online weight sync, loader
    relocation, EP/TP composition and concurrent calls are deliberately unsupported.
    A CUDA graph borrows this object's workspaces and must be destroyed first.
    Pointer/version snapshots cannot detect writes through .data or inference
    tensors; the owner must keep these borrowed tensors immutable, including replay.
    """

    layer: Any
    executor: LocalMoE
    router: RouterProjection
    expert_bias: torch.Tensor | None
    _tensors: tuple[torch.Tensor, ...]
    _snapshot: tuple[Any, ...]

    @property
    def receipt(self) -> VllmLocalReceipt:
        """Describe the borrowed layer, router projection and execution profile."""
        return {
            **self.executor.receipt,
            **self.router.receipt,
            "integration": "explicit_per_layer_post_load",
            "online_weight_sync": "unsupported",
        }

    def assert_weights_unchanged(self) -> None:
        """Reject replaced expert storage or changed tensor fingerprints before execution."""
        if self.layer.w13_weight is not self.executor.up or self.layer.w2_weight is not self.executor.down:
            raise UnsupportedProfileError("native expert banks were replaced; prepare a new local adapter")
        if self.executor.fp8:
            experts = _experts(self.layer)
            if experts.w1_scale is not self.executor.up_scales or experts.w2_scale is not self.executor.down_scales:
                raise UnsupportedProfileError("native scales were replaced; prepare a new local adapter")
        if _fingerprint(self._tensors) != self._snapshot:
            raise UnsupportedProfileError(
                "weights/scales/router changed after preparation; destroy graphs and prepare a new adapter"
            )

    @torch.no_grad()
    def __call__(
        self, x: torch.Tensor, *, shared_output: torch.Tensor | None = None, shared_gate: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Check the borrowed weights, project the router logits and run local experts."""
        self.assert_weights_unchanged()
        return self.executor(
            x, self.router(x), expert_bias=self.expert_bias, shared_output=shared_output, shared_gate=shared_gate
        )


def _native_scales(experts: Any, quant: Any, *, fp8: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not fp8:
        if quant.quant_dtype is not None or quant.weight_quant_dtype is not None:
            raise UnsupportedProfileError("only native BF16 or block128 E4M3 weights are supported")
        return None, None
    if not (
        quant.use_fp8_w8a8
        and quant.quant_dtype == quant.weight_quant_dtype == torch.float8_e4m3fn
        and experts.block_shape == [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]
        and not experts.per_act_token_quant
    ):
        raise UnsupportedProfileError("FP8 integration requires dynamic E4M3 W8A8 with native [128,128] blocks")
    from vllm.model_executor.layers.quantization.utils.fp8_utils import is_deep_gemm_e8m0_used

    if not is_deep_gemm_e8m0_used():
        raise UnsupportedProfileError(
            "local power2 FP8 integration requires the native E8M0 scale mode before preparation"
        )
    up_scales, down_scales = experts.w1_scale, experts.w2_scale
    if not isinstance(up_scales, torch.Tensor) or not isinstance(down_scales, torch.Tensor):
        raise UnsupportedProfileError("FP8 integration requires two native scale tensors")
    return up_scales, down_scales


def _native_banks(
    layer: Any, config: NullExpertConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    experts = _experts(layer)
    if type(experts) is not TritonExperts:
        raise UnsupportedProfileError(
            "explicit local integration requires native TritonExperts, not an EP/fused backend"
        )
    try:
        parallel = experts.moe_config.moe_parallel_config
        if (
            parallel.tp_size != 1
            or parallel.ep_size != 1
            or parallel.dp_size != 1
            or parallel.pcp_size != 1
            or parallel.sp_size != 1
            or parallel.enable_eplb
            or parallel.use_all2all_kernels
        ):
            raise UnsupportedProfileError("local adapter requires TP=EP=DP=PCP=SP=1 without EPLB/all-to-all")
        if experts.moe_config.is_lora_enabled or getattr(experts, "_lora_context", None) is not None:
            raise UnsupportedProfileError("local adapter does not support LoRA")
        quant = experts.quant_config
        if (
            quant.gemm1_clamp_limit is not None
            or quant.gemm1_alpha not in (None, 1.0)
            or quant.gemm1_beta not in (None, 0.0)
        ):
            raise UnsupportedProfileError("local adapter does not support activation clamps, scales or offsets")
        if experts.w1_bias is not None or experts.w2_bias is not None:
            raise UnsupportedProfileError("expert GEMM biases are unsupported")
        matches = (layer.activation == MoEActivation.SILU and config.activation in ("swiglu", "swiglu-tanh")) or (
            layer.activation == MoEActivation.GELU_TANH and config.activation == "geglu"
        )
        if not matches:
            raise UnsupportedProfileError(
                f"loaded vLLM activation {layer.activation} does not match {config.activation!r}; "
                "use prepare_local with explicit banks for other gates"
            )
        if layer.apply_router_weight_on_input:
            raise UnsupportedProfileError("local adapter requires output-side route weights")
        up, down = layer.w13_weight, layer.w2_weight
        if not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
            raise UnsupportedProfileError("vLLM must expose both expert banks as tensors")
        native_map = layer.expert_map
        if native_map is not None and not torch.equal(
            native_map, torch.arange(config.num_real_experts, device=up.device, dtype=native_map.dtype)
        ):
            raise UnsupportedProfileError("local native expert map must be absent or the real-expert identity map")
        up_scales, down_scales = _native_scales(experts, quant, fp8=up.dtype == torch.float8_e4m3fn)
    except AttributeError as exc:
        raise UnsupportedProfileError("loaded vLLM layer lacks required pinned local-profile metadata") from exc
    return up, down, up_scales, down_scales


def prepare_vllm_layer(
    layer: Any,
    config: NullExpertConfig,
    router_weight: torch.Tensor,
    *,
    num_tokens: int,
    router_bias: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
    batch_invariant: bool | None = None,
) -> VllmLocalLayer:
    """Borrow an actual loaded local FusedMoE layer and its native weight layout.

    router_weight is physical [E+1,D], independent of vLLM model/checkpoint schemas.
    expert_bias is the neutral real-expert [E] selection bias, not an expert GEMM bias.
    Shared expert output and already-sigmoided gate are explicit per-call tensors;
    this adapter never relocates or re-registers shared-gate parameters/state-dict keys.
    """
    # Delay all vLLM imports until the pinned runtime is available and selected.
    require_hopper(router_weight.device)
    _load_native()

    from vllm import envs

    up, down, up_scales, down_scales = _native_banks(layer, config)
    if router_weight.shape != (config.num_real_experts + 1, up.shape[-1]):
        raise UnsupportedProfileError("router must have exactly E+1 physical rows and the native hidden width")
    if router_weight.device != up.device or router_weight.dtype != torch.bfloat16:
        raise UnsupportedProfileError("vLLM router must be BF16 on the native expert device")
    if config.uses_expert_bias != (expert_bias is not None):
        raise UnsupportedProfileError("expert_bias presence must match the neutral configuration")
    if expert_bias is not None and (expert_bias.shape != (config.num_real_experts,) or expert_bias.device != up.device):
        raise UnsupportedProfileError("expert_bias must be real-expert [E] on the native device")
    native_invariant = bool(envs.VLLM_BATCH_INVARIANT)
    if native_invariant and batch_invariant is False:
        raise UnsupportedProfileError("cannot disable the native batch-invariant router guard")
    invariant = native_invariant if batch_invariant is None else bool(batch_invariant)
    executor = prepare_local(
        config, up, down, num_tokens=num_tokens, up_scales=up_scales, down_scales=down_scales, batch_invariant=invariant
    )
    router = RouterProjection(router_weight, num_tokens=num_tokens, bias=router_bias, batch_invariant=invariant)
    tensors = tuple(
        t for t in (up, down, up_scales, down_scales, router_weight, router_bias, expert_bias) if t is not None
    )
    return VllmLocalLayer(layer, executor, router, expert_bias, tensors, _fingerprint(tensors))
