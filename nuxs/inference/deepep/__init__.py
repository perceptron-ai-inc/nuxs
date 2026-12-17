"""DeepEP V1 real-row serving: torch-only contracts, lazy native integration.

Native modules deliberately import the pinned vLLM interfaces only on request.
There is no reference fallback or alternate collective implementation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import torch

from ..._native import require_hopper, require_runtime
from ...contract import (
    GATED_ACTIVATIONS,
    BackendUnavailableError,
    ExecutionRoutes,
    GatedActivation,
    LogicalRoutes,
    UnsupportedProfileError,
    to_execution_routes,
)
from ...routing import route
from .._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K

if TYPE_CHECKING:
    from typing import Protocol

    from vllm.config import CompilationConfig
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase

    from ...contract import NullExpertConfig
    from .overlap import NativeSharedOverlapRunner

    class _RoutingFunction(Protocol):
        def __call__(
            self, *, hidden_states: torch.Tensor, gating_output: torch.Tensor, topk: int, renormalize: bool
        ) -> tuple[torch.Tensor, torch.Tensor]: ...


_EP_SIZES = (2, 8)


def _require_gated_activation(activation: GatedActivation) -> None:
    if activation not in GATED_ACTIVATIONS:
        raise UnsupportedProfileError(f"unsupported DeepEP gated activation: {activation!r}")


@dataclass(frozen=True)
class DeepEPProfile:
    """Specify the layer dimensions, parallelism and execution mode for DeepEP."""

    ep_size: int
    tp_size: int = 1
    dp_size: int | None = None
    nodes: int = 1
    num_experts: int = NUM_EXPERTS
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    top_k: int = TOP_K
    dtype: torch.dtype = torch.bfloat16
    quantization: str = "bf16"
    graph_mode: str = "NONE"
    worker_backend: str = "mp"
    dbo: bool = False
    eplb: bool = False
    ue8m0: bool = False
    activation: GatedActivation = "swiglu"

    @property
    def parallelism(self) -> tuple[int, int, int]:
        """Return the requested TP, DP and EP sizes. DP defaults to EP."""
        return self.tp_size, self.ep_size if self.dp_size is None else self.dp_size, self.ep_size

    def validate_loaded_parallelism(self, *, tp: int, dp: int, ep: int) -> None:
        """Require the loaded kernel to match this profile before changing the layer."""
        if (tp, dp, ep) != self.parallelism:
            raise UnsupportedProfileError(f"DeepEP requires TP/DP/EP {self.parallelism}, loaded {(tp, dp, ep)}")

    def validate(self) -> None:
        """Check that DeepEP supports this configuration before loading the layer."""
        _require_gated_activation(self.activation)
        tp, dp, ep = self.parallelism
        if ep not in _EP_SIZES or tp != 1 or dp != ep or self.nodes != 1:
            raise UnsupportedProfileError("DeepEP requires one node, TP=1 and DP=EP with 2 or 8 ranks")
        if (
            self.num_experts != NUM_EXPERTS
            or self.hidden_size != HIDDEN_SIZE
            or self.intermediate_size != INTERMEDIATE_SIZE
            or self.top_k != TOP_K
        ):
            raise UnsupportedProfileError(
                "DeepEP requires 256 experts, hidden width 2048, intermediate width 512 and K=8"
            )
        if self.dtype is not torch.bfloat16 or self.quantization not in ("bf16", "e4m3_block128"):
            raise UnsupportedProfileError("requires BF16 activation and BF16 or dynamic E4M3 block128 weights")
        if self.dbo or self.eplb or self.ue8m0 or self.worker_backend not in ("mp", "uni"):
            raise UnsupportedProfileError("DBO, EPLB, UE8M0, Ray and Ray DAG are unsupported")
        if self.graph_mode not in ("NONE", "FULL_DECODE_ONLY"):
            raise UnsupportedProfileError("set graph_mode to NONE or FULL_DECODE_ONLY for DeepEP")


def to_optimized_ep_routes(
    routes: LogicalRoutes, *, num_real_experts: int, indices_dtype: torch.dtype = torch.int64
) -> ExecutionRoutes:
    """Prepare original combine slots with DeepEP's native FP32 weights and integer IDs."""
    return to_execution_routes(routes, num_real_experts, indices_dtype=indices_dtype, weights_dtype=torch.float32)


def _require_separate_dispatch_output(ids: torch.Tensor, out: torch.Tensor) -> None:
    if out.untyped_storage().data_ptr() == ids.untyped_storage().data_ptr():
        raise ValueError("dispatch output must not alias original combine IDs")


def unique_dispatch_ids(ids: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Deduplicate sends only. Native combine keeps original IDs and weights."""
    # Standalone callers pass raw tensors. Native prepare_async checks its own inputs and uses preallocated IDs.
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("dispatch IDs require [tokens, top_k] int32 or int64")
    if out is None:
        out = torch.empty_like(ids)
    elif out.shape != ids.shape or out.dtype != ids.dtype or out.device != ids.device:
        raise ValueError("dispatch output must match input shape, dtype and device")
    if not ids.numel():
        return out
    if ids.is_cuda:
        from .dispatch import unique_dispatch_ids_triton

        unique_dispatch_ids_triton(ids, out)
    else:
        _require_separate_dispatch_output(ids, out)
        columns = torch.arange(ids.shape[1], device=ids.device)
        earlier = columns[:, None] > columns[None, :]
        duplicate = ((ids[:, :, None] == ids[:, None, :]) & earlier).any(dim=-1)
        out.copy_(ids).masked_fill_(duplicate, -1)
    return out


def require_native_dependencies() -> None:
    """Check the pinned CUDA dependencies and load the DeepEP V1 transport for vLLM."""
    require_hopper()
    require_runtime("vllm", "nvidia-nvshmem-cu13", "nuxs-kernels")
    try:
        from nuxs_kernels import deep_ep

        if not hasattr(deep_ep.Buffer, "low_latency_dispatch") or not hasattr(deep_ep.Buffer, "low_latency_combine"):
            raise BackendUnavailableError("requires the pinned public DeepEP V1 Buffer API")
        if deep_ep.topk_idx_t is not torch.int64:
            raise BackendUnavailableError("DeepEP adapter requires the native int64 top-k ABI")
        # vLLM 0.27.1 imports `deep_ep` by name. Bind it only in an opted-in
        # worker, before vLLM loads the transport, and never replace a live module.
        if sys.modules.setdefault("deep_ep", deep_ep) is not deep_ep:
            raise BackendUnavailableError("Another DeepEP is already loaded; start a fresh NuXS worker")
        import_module(".transport", __package__)
    except (ImportError, OSError, AttributeError) as error:
        raise BackendUnavailableError("maintained vLLM/DeepEP CUDA dependencies are unavailable") from error


def make_deepep_routing_function(config: NullExpertConfig) -> _RoutingFunction:
    """Return the pinned public custom-router callback, with no model wrapper."""
    if config.num_real_experts != NUM_EXPERTS or config.top_k != TOP_K or config.uses_expert_bias:
        raise UnsupportedProfileError("native custom routing requires E256/K8 without expert bias")

    def routing(
        *, hidden_states: torch.Tensor, gating_output: torch.Tensor, topk: int, renormalize: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if topk != config.top_k or not renormalize:
            raise UnsupportedProfileError("native router must keep selected-real normalization")
        if hidden_states.shape[0] != gating_output.shape[0]:
            raise ValueError("router and hidden token counts must agree")
        logical = route(gating_output, config, backend="triton")
        lowered = to_optimized_ep_routes(logical, num_real_experts=config.num_real_experts)
        return lowered.weights, lowered.expert_ids

    return routing


def install_before_load(
    method: FusedMoEMethodBase,
    *,
    profile: DeepEPProfile,
    runner: NativeSharedOverlapRunner | None = None,
    compilation: CompilationConfig | None = None,
) -> None:
    """Install on one native quant-method instance before its normal weight load.

    Pass the native MoERunner when shared experts exist. Use
    NativeEPOptimizedWorker for every MP/uni execution/result boundary. This
    neither constructs another model runner nor patches any SDK global.
    """
    profile.validate()
    require_native_dependencies()
    from .integration import install_deepep_before_load

    install_deepep_before_load(method, profile=profile, runner=runner, compilation=compilation)
