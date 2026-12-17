"""Fused backend for routing and preselected expert execution.

Native storage has capacity T*K, but expert_offsets[-1] and token_offsets[-1]
are the device-resident live count A. Both route orders are permutations of
[0, A); no route suffix is readable. Native projections use variable-K flags
with this fixed-capacity storage.

Pinned QuACK weight-gradient GEMMs overwrite every output bank, including
exact zeros for empty grouped-K reductions. Poisoned-output tests enforce this.
"""

import warnings

import torch

from ..contract import (
    BackendUnavailableError,
    ExecutionRoutes,
    LogicalRoutes,
    NullExpertConfig,
    RouterStatistics,
    UnsupportedProfileError,
)
from ..routing import LiveRouteMetadata
from ..routing._compact import compact_routes
from ..weights import ExpertBankShape, expert_bank_shape
from . import _projections, _router
from ._runtime import _load_native
from .constants import (
    FUSED_MAX_EXPERTS,
    FUSED_MAX_TOP_K,
    PROJECTION_ALIGNMENT,
    ROUTER_ALIGNMENT,
    UNQUALIFIED_NUMERICAL_PROFILES,
)


class FusedBackend:
    """Run fused training directly on the caller's tensors without detaching them from autograd."""

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        shape: tuple[int, int, int],
        *,
        config: NullExpertConfig | None = None,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.shape = shape
        self.config = config

    def _input(self, x: torch.Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.shape[1] or x.device != self.device or x.dtype != self.dtype:
            raise UnsupportedProfileError("input must be [T,D] BF16 on the prepared CUDA device")
        if not x.is_contiguous():
            raise UnsupportedProfileError("Fused input must be contiguous")

    def _validate_banks(self, up: torch.Tensor, down: torch.Tensor) -> None:
        e, d, f = self.shape
        if (
            up.shape != (e, 2 * f, d)
            or down.shape != (e, d, f)
            or up.device != self.device
            or down.device != self.device
            or up.dtype != self.dtype
            or down.dtype != self.dtype
            or not up.is_contiguous()
            or not down.is_contiguous()
        ):
            raise UnsupportedProfileError(
                f"expected contiguous up[{e},{2 * f},{d}] and down[{e},{d},{f}] "
                f"with dtype {self.dtype} on {self.device}"
            )

    def _project(
        self, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, metadata: LiveRouteMetadata, top_k: int
    ) -> torch.Tensor:
        compact_scores, expert_offsets, gather, scatter, reverse, token_offsets = metadata
        if x.shape[0] == 0:
            # Keep exact empty gradients for every differentiable input, without native zero-size GEMMs.
            empty = up.reshape(-1)[:0].sum() + down.reshape(-1)[:0].sum() + compact_scores.reshape(-1)[:0].sum()
            return x * 0 + empty.to(x.dtype)

        activation = self.config.activation if self.config is not None else "swiglu"
        a, h = _projections.LiveUpProjection.apply(
            x,
            up.permute(1, 2, 0),
            expert_offsets,
            gather,
            reverse,
            token_offsets,
            top_k,
            not torch.is_grad_enabled(),
            activation,
        )
        return _projections.LiveDownProjection.apply(
            a,
            h,
            down.permute(1, 2, 0),
            compact_scores,
            expert_offsets,
            gather,
            scatter,
            reverse,
            token_offsets,
            top_k,
            activation,
        )

    def route_and_project(
        self,
        x: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        router_weight: torch.Tensor,
        *,
        collect_router_statistics: bool,
    ) -> tuple[torch.Tensor, RouterStatistics | None]:
        """Route tokens and run the selected experts with the configuration set at construction."""
        config = self.config
        if config is None:
            raise UnsupportedProfileError("fused routing requires a config at preparation")
        self._input(x)
        self._validate_banks(up, down)
        routed = _router.route(
            x, router_weight, config.num_real_experts, config.num_null_slots, config.top_k, collect_router_statistics
        )
        out = self._project(x, up, down, routed.live_metadata(config.route_scale), config.top_k)
        statistics = None
        if collect_router_statistics:
            statistics = RouterStatistics(
                routed.physical_counts,
                routed.physical_probs,
                routed.log_z,
                config.num_real_experts + config.num_null_slots,
            )
        return out, statistics

    def experts(
        self, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes
    ) -> torch.Tensor:
        """Execute supplied fixed routes, including zero-score real IDs; no selection or normalization."""
        self._input(x)
        self._validate_banks(up, down)
        if routes.weights.shape[0] != x.shape[0]:
            raise UnsupportedProfileError("routes must align with the input rows")
        if routes.weights.device != x.device:
            raise UnsupportedProfileError("routes and input must share device")
        k = routes.weights.shape[1]
        if not 1 <= k <= FUSED_MAX_TOP_K:
            raise UnsupportedProfileError(f"native expert execution requires 1 <= K <= {FUSED_MAX_TOP_K}")
        tensors = compact_routes(routes.weights.float(), routes.expert_ids.contiguous(), self.shape[0])
        return self._project(x, up, down, LiveRouteMetadata(*tensors), k)


def _fused_bank_shape(up: torch.Tensor, down: torch.Tensor) -> ExpertBankShape:
    shape = expert_bank_shape(up, down)
    _, d, f = shape
    if up.dtype != torch.bfloat16:
        raise UnsupportedProfileError("Fused training requires BF16 expert banks")
    if d % PROJECTION_ALIGNMENT or f % PROJECTION_ALIGNMENT or not up.is_contiguous() or not down.is_contiguous():
        raise UnsupportedProfileError(
            f"Fused training requires contiguous banks and D,F divisible by {PROJECTION_ALIGNMENT}"
        )
    return shape


def prepare_fused_backend(
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    config: NullExpertConfig | None = None,
) -> FusedBackend:
    """Prepare preselected expert execution and, with a config, fused routing."""
    shape = _fused_bank_shape(up, down)
    if config is not None:
        e, d, f = shape
        if config.score_function != "softmax" or config.uses_expert_bias:
            raise UnsupportedProfileError("Fused routing supports softmax without selection bias only")
        if (
            e != config.num_real_experts
            or e % ROUTER_ALIGNMENT
            or e > FUSED_MAX_EXPERTS
            or config.top_k > min(e, FUSED_MAX_TOP_K)
        ):
            raise UnsupportedProfileError(
                f"native router requires matching E%{ROUTER_ALIGNMENT}=0, E<={FUSED_MAX_EXPERTS}, "
                f"K<=min(E,{FUSED_MAX_TOP_K})"
            )
        if (*shape, config.top_k) in UNQUALIFIED_NUMERICAL_PROFILES:
            warnings.warn(
                f"At E={e}, D={d}, F={f}, K={config.top_k}, historical BF16 replays with changing routes "
                "recorded finite gradient differences above the L2 tolerance (1% of the reference norm + 1e-6). "
                "Compare gradients against backend='reference' for your workload.",
                RuntimeWarning,
                stacklevel=2,
            )
    if not up.is_cuda:
        raise BackendUnavailableError("Fused training requires CUDA; select backend='reference' explicitly for CPU")
    _load_native(up.device)
    return FusedBackend(up.device, up.dtype, shape, config=config)
