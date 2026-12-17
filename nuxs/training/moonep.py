"""Null-aware MoonEP training: native transport, fused experts, owner-local grads.

No backend import or collective occurs on import. Preparation is collective;
forward/backward must be called by every EP rank, including empty sources.
"""

from __future__ import annotations

import socket
import weakref
from typing import TYPE_CHECKING, Never, Protocol

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from .._ops import Function
from ..contract import (
    BackendUnavailableError,
    ExecutionRoutes,
    LogicalRoutes,
    MoEOutput,
    NullExpertConfig,
    UnsupportedProfileError,
    to_execution_routes,
)
from ..reference import route_reference
from ..routing.statistics import router_statistics
from ._runtime import _load_native
from .constants import MOONEP_EP_SIZES, MOONEP_MAX_TOP_K
from .fused import FusedBackend, _fused_bank_shape

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from nuxs_kernels.moonep.planning import MoonEPCommPlan


def balanced_targets(gathered_counts: torch.Tensor) -> torch.Tensor:
    """Evenly divide the real-route total, giving leftover routes to the first ranks."""
    total = gathered_counts.sum(dtype=torch.int64)
    world = gathered_counts.shape[0]
    rank = torch.arange(world, device=gathered_counts.device)
    return total.floor_divide(world) + (rank < total.remainder(world))


def route_counts(expert_ids: torch.Tensor, num_real_experts: int) -> torch.Tensor:
    """Count IDs, including real routes whose score happens to equal zero."""
    # Null/invalid IDs contribute zero; clamp only to keep scatter indices in bounds.
    valid = (expert_ids >= 0) & (expert_ids < num_real_experts)
    indices = expert_ids.clamp(0, num_real_experts - 1).reshape(-1).long()
    counts = torch.zeros(num_real_experts, device=expert_ids.device, dtype=torch.int32)
    return counts.scatter_add_(0, indices, valid.reshape(-1).to(torch.int32))


def decode_destinations(
    dst: torch.Tensor, rows_per_rank: int, inactive_route: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the active mask and rank from MoonEP's packed destination rows.

    A row is ``rank * rows_per_rank + offset``, so integer division drops
    the within-rank offset. ``-row - 1`` shares a payload but still counts
    as a route. Only the inactive sentinel maps to rank -1; widen before
    negating it because the int32 minimum has no positive int32 counterpart.
    """
    active = dst != inactive_route
    wide = dst.to(torch.int64)
    raw = torch.where(wide >= 0, wide, -wide - 1)
    return active, torch.where(active, raw // rows_per_rank, -1)


class _MoonEPContext(Protocol):
    owner: ParallelExperts
    plan: MoonEPCommPlan
    groups: torch.Tensor
    saved_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    def set_materialize_grads(self, value: bool) -> None: ...
    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _MoonEP(Function):
    @staticmethod
    def forward(
        ctx: _MoonEPContext,
        x: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        owner: ParallelExperts,
        will_backward: bool,
    ) -> torch.Tensor:
        owner._require_open()
        try:
            received, received_scores, ends, plan = owner.buffer.dispatch(
                x.contiguous(),
                scores.contiguous(),
                ids.to(torch.int32).contiguous(),
                route_counts(ids, owner.config.num_real_experts),
                zero_copy=False,
            )
            if received_scores is None or ends is None:
                raise RuntimeError("native dispatch omitted routing weights or VM boundaries")
            # Only the cu_seqlens-covered prefix is defined. Padded segment
            # rows are zero-filled by native dispatch, but the suffix is poison.
            rows = owner._rows
            group = torch.searchsorted(ends, rows, right=True).long()
            # The first E VM groups are global home IDs; the remaining groups index this rank's replica tail.
            E, local = owner.config.num_real_experts, owner.local_experts
            first = owner.rank * local
            home = (group >= first) & (group < first + local)
            group = torch.where(home, group - first, torch.where(group >= E, group - E + local, -1))
            group = torch.where(rows < ends[-1], group, -1).unsqueeze(1)
            owner._prefetch(plan)
            expert_output = owner.backend.experts(
                received,
                owner._compact_up,
                owner._compact_down,
                ExecutionRoutes(received_scores.unsqueeze(1), group),
            )
            output, _, _ = owner.buffer.combine(plan=plan, hidden_nvsh=expert_output.contiguous())
            if not isinstance(output, torch.Tensor):
                raise TypeError("native combine must return a token tensor")
            if will_backward:
                # The context is alive exactly as long as this pending backward graph.
                owner._leases.add(ctx)
            ctx.owner, ctx.plan, ctx.groups = owner, plan, group
            ctx.set_materialize_grads(False)
            # These are owned tensors, not aliases of the reusable comm shard.
            # Saving home parameters also enforces version checks across updates.
            ctx.save_for_backward(received, received_scores, up, down)
            owner.last_plan = plan
        except Exception:
            owner._failed = True
            raise
        else:
            return output

    @staticmethod
    @once_differentiable
    def backward(
        ctx: _MoonEPContext, grad_output: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor, torch.Tensor, None, None]:
        owner, plan = ctx.owner, ctx.plan
        owner._require_open()
        try:
            received, scores, up, _down = ctx.saved_tensors
            if grad_output is None:
                grad_output = torch.zeros(owner.num_tokens, owner.hidden_dim, device=up.device, dtype=up.dtype)
            received_grad, _, _, _ = owner.buffer.dispatch(
                grad_output.contiguous(),
                plan=plan,
                zero_copy=False,
            )
            # Replica slot i can hold a different expert after another forward.
            # Reload the saved plan's experts so the gradients use the same
            # weights as forward and the reduction sends them to the right owners.
            owner._prefetch(plan)
            with torch.enable_grad():
                # Dispatch ran without autograd. Its fresh copies are already
                # leaves; detach only the reusable banks so their flags stay
                # unchanged. Other ranks may need all four gradients.
                rx = received.requires_grad_()
                rs = scores.requires_grad_()
                wu = owner._compact_up.detach().requires_grad_()
                wd = owner._compact_down.detach().requires_grad_()
                out = owner.backend.experts(rx, wu, wd, ExecutionRoutes(rs.unsqueeze(1), ctx.groups))
                gx, gs, gu, gd = torch.autograd.grad(out, (rx, rs, wu, wd), received_grad)
            grad_x, grad_scores, _ = owner.buffer.combine(
                plan=plan,
                hidden_nvsh=gx.contiguous(),
                route_weights_nvs=gs.float().contiguous(),
            )
            if grad_scores is None:
                raise RuntimeError("native dispatch VJP omitted route-score gradients")
            if not isinstance(grad_x, torch.Tensor) or not isinstance(grad_scores, torch.Tensor):
                raise TypeError("native dispatch VJP must return token and route-score tensors")
            # Finish transport before entering the shared barrier/reduction
            # resource. All ranks publish their replica gradients, even empty.
            local_grads = owner._reduce(plan, gu, gd)
            owner._leases.discard(ctx)
            owner._completion = torch.cuda.current_stream().record_event()
        except Exception:
            owner._failed = True
            raise
        else:
            return grad_x, grad_scores, None, *local_grads, None, None


def _parallel_group(group: dist.ProcessGroup) -> tuple[int, int]:
    if not dist.is_initialized():
        raise BackendUnavailableError("initialize the borrowed NCCL process group before MoonEP preparation")
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    if world not in MOONEP_EP_SIZES:
        raise UnsupportedProfileError(f"MoonEP requires EP in {MOONEP_EP_SIZES}")
    if dist.get_backend(group) != "nccl":
        raise UnsupportedProfileError("MoonEP requires a single-node NCCL group")
    return world, rank


class ParallelExperts(torch.nn.Module):
    """Distribute real expert work across ranks with owner-local BF16 parameters.

    Supply only this rank's contiguous real expert banks. Use the same
    NullExpertConfig, token count, bank shapes, num_sms and token_padding on
    every rank. Enter collectives in the same order on the single-node NCCL
    group you supply. You own the group and control its lifetime.
    MoonEP supports first-order gradients in eager mode and both reentrant
    and nonreentrant checkpointing. It does not support CUDA graphs or torch.compile.
    Load checkpoints in place, including through a parent module. `assign=True`
    would replace the parameters that MoonEP maps across ranks.
    """

    def __init__(
        self,
        config: NullExpertConfig,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        num_tokens: int,
        group: dist.ProcessGroup,
        num_sms: int = 32,
        token_padding: int = 128,
    ):
        super().__init__()
        if not torch.cuda.is_available() or not up.is_cuda:
            raise BackendUnavailableError("MoonEP training requires native CUDA on supported NVSwitch GPUs")
        world, rank = _parallel_group(group)
        if up.device.index != torch.cuda.current_device():
            raise UnsupportedProfileError("set the rank's current CUDA device before preparation")
        # Compare before local checks: a rank that rejects its config must not strand its peers.
        profile = (socket.gethostname(), num_tokens, tuple(up.shape), tuple(down.shape), config, num_sms, token_padding)
        profiles = [None] * world
        dist.all_gather_object(profiles, profile, group=group)
        if any(p != profile for p in profiles):
            raise UnsupportedProfileError(
                "EP ranks must agree on host, capacities, bank shapes and routing configuration"
            )
        E = config.num_real_experts
        if E % world or config.top_k > MOONEP_MAX_TOP_K:
            raise UnsupportedProfileError(f"MoonEP requires E divisible by EP and K<={MOONEP_MAX_TOP_K}")
        if config.shared_expert_mode != "absent":
            raise UnsupportedProfileError("add a shared branch explicitly outside ParallelExperts")
        local_e, d, f = _fused_bank_shape(up, down)
        if local_e != E // world:
            raise UnsupportedProfileError("each rank must supply exactly E/EP owner-local experts")
        if not 0 < num_tokens * config.top_k < torch.iinfo(torch.int32).max or num_sms <= 0 or token_padding <= 0:
            raise UnsupportedProfileError("positive fixed capacities and int32 route extent required")
        _load_native(up.device)
        # Import the optional CUDA extension only after the rank has selected its device.
        try:
            from nuxs_kernels.moonep import Buffer
            from nuxs_kernels.moonep._C import nvl_multicast_supported
            from nuxs_kernels.moonep.buffer import (
                create_nvl_dist_tensor,
                create_nvl_expert_views,
                pad_dim0_for_alignment,
            )
        except (ImportError, OSError) as error:
            raise BackendUnavailableError("build the pinned patched MoonEP native dependency first") from error
        if not all(
            callable(getattr(Buffer, method, None))
            for method in ("prepare_training", "prefetch_tensors", "publish_gradients", "reduce_local_grad_tensors")
        ):
            raise BackendUnavailableError("MoonEP is missing the patched training transport")
        if not nvl_multicast_supported():
            raise UnsupportedProfileError("MoonEP needs native NVSwitch multicast support")
        shapes = [list(up.shape), list(down.shape)]
        if any(pad_dim0_for_alignment(s, dtype) != s[0] for s in shapes for dtype in (torch.bfloat16, torch.float32)):
            raise UnsupportedProfileError("owner/replica banks must be exactly VMM-granularity aligned")
        self.config, self.group, self.rank = config, group, rank
        self.local_experts, self.num_tokens, self.hidden_dim = E // world, num_tokens, up.shape[2]
        self._leases: weakref.WeakSet[_MoonEPContext] = weakref.WeakSet()
        self._closed = self._failed = False
        self._completion: torch.cuda.Event | None = None
        self.last_plan: MoonEPCommPlan | None = None
        home_up, self._full_up, self._compact_up = create_nvl_expert_views(
            shapes[0], up.dtype, rank, world, group=group
        )
        home_down, self._full_down, self._compact_down = create_nvl_expert_views(
            shapes[1], down.dtype, rank, world, group=group
        )
        with torch.no_grad():
            home_up.copy_(up)
            home_down.copy_(down)
        self.up, self.down = torch.nn.Parameter(home_up), torch.nn.Parameter(home_down)
        self.register_load_state_dict_pre_hook(self._before_load)
        self._reduce_buffers = tuple(
            create_nvl_dist_tensor(s, torch.float32, rank, world, group=group).view(world, *s) for s in shapes
        )
        self._local_grads = tuple(torch.empty(s, dtype=torch.float32, device=up.device) for s in shapes)
        self.buffer = Buffer(
            S=num_tokens,
            H=self.hidden_dim,
            K=config.top_k,
            E=E,
            num_ep_ranks=world,
            B=E // world,
            group=group,
            num_sms=num_sms,
            token_padding=token_padding,
            explicitly_destroy=True,
        )
        self.backend = FusedBackend(up.device, up.dtype, (2 * local_e, d, f), config=config)
        self.buffer.prepare_training(
            full_tensors=(self._full_up, self._full_down),
            local_grads=self._local_grads,
            reduce_buffers=self._reduce_buffers,
        )
        # Cache IDs at setup so dispatch doesn't allocate arange each step. Use the SDK's actual receive extent.
        self._rows = torch.arange(self.buffer._require_ctx()["NvS"], dtype=torch.int32, device=up.device)
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def _require_open(self) -> None:
        if self._closed or self._failed:
            raise RuntimeError("MoonEP layer is closed or poisoned by a failed collective; abort the distributed job")
        if torch.compiler.is_compiling():
            raise UnsupportedProfileError("ParallelExperts supports eager/checkpoint execution, not torch.compile")
        if torch.cuda.is_current_stream_capturing():
            raise UnsupportedProfileError("ParallelExperts supports eager/checkpoint execution, not CUDA graphs")

    def _prefetch(self, plan: MoonEPCommPlan) -> None:
        self.buffer.prefetch_tensors(plan=plan, full_tensors=(self._full_up, self._full_down))

    def _reduce(self, plan: MoonEPCommPlan, gu: torch.Tensor, gd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.local_experts
        for grad, target, replica in zip((gu, gd), self._local_grads, self._reduce_buffers, strict=True):
            target.copy_(grad[:local])
            replica[self.rank].copy_(grad[local:])
        self.buffer.publish_gradients()
        self.buffer.reduce_local_grad_tensors(
            plan=plan, local_grads=self._local_grads, reduce_buffers=self._reduce_buffers
        )
        # Return owned tensors: autograd can accumulate multiple microbatches
        # while the preallocated fp32 reduction workspaces are reused.
        up, down = self._local_grads
        return up.to(torch.bfloat16), down.to(torch.bfloat16)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Never:  # noqa: ARG002
        raise UnsupportedProfileError(
            "MoonEP maps weights across ranks; build a new layer instead of moving or casting them"
        )

    def _before_load(
        self,
        _module: torch.nn.Module,
        _state_dict: Mapping[str, object],
        _prefix: str,
        local_metadata: dict[str, object],
        *_args: object,
    ) -> None:
        # Parent loads bypass child load_state_dict overrides. PyTorch writes the
        # flag into checkpoint metadata, so remove it before a possible retry.
        if local_metadata.pop("assign_to_params_buffers", False):
            raise UnsupportedProfileError("MoonEP requires in-place loading; call load_state_dict with assign=False")
        self.finish()

    def execute(self, x: torch.Tensor, routes: LogicalRoutes) -> torch.Tensor:
        """Run precomputed logical routes. Real routes receive gradients even when their weights are zero."""
        self._require_open()
        if (
            x.shape != (self.num_tokens, self.hidden_dim)
            or x.device != self.up.device
            or x.dtype != torch.bfloat16
            or routes.weights.shape != (self.num_tokens, self.config.top_k)
            or routes.weights.device != x.device
            or routes.weights.dtype != torch.float32
        ):
            raise UnsupportedProfileError(
                f"MoonEP expects BF16 x[{self.num_tokens},{self.hidden_dim}] and FP32 route weights"
                f"[{self.num_tokens},{self.config.top_k}] on {self.up.device}"
            )
        logical_count = self.config.num_real_experts + self.config.num_null_slots
        torch._assert_async(
            ((routes.expert_ids >= 0) & (routes.expert_ids < logical_count)).all(),
            "MoonEP execute requires valid logical route IDs",
        )
        torch._assert_async(torch.isfinite(routes.weights).all(), "MoonEP route weights must be finite")
        lowered = to_execution_routes(routes, self.config.num_real_experts)
        will_backward = torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, lowered.weights, self.up, self.down)
        )
        return _MoonEP.apply(x, lowered.weights, lowered.expert_ids, self.up, self.down, self, will_backward)

    def forward(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        expert_bias: torch.Tensor | None = None,
        *,
        collect_router_statistics: bool = False,
    ) -> MoEOutput:
        """Select logical routes and dispatch real assignments across the borrowed group."""
        routes = route_reference(logits, self.config, expert_bias)
        statistics = router_statistics(logits, routes, self.config) if collect_router_statistics else None
        return MoEOutput(self.execute(x, routes), statistics)

    def finish(self) -> None:
        """Complete reductions before optimizer.step(); no hidden averaging."""
        self._require_open()
        if self._leases:
            raise RuntimeError("MoonEP still owns live forward graphs; run/discard their backward before finish/close")
        if self._completion is not None:
            self._completion.synchronize()
        torch.cuda.current_stream().synchronize()

    def close(self) -> None:
        """Release native storage collectively before the borrowed group teardown.

        Optimizer references and captured/autograd graphs must be discarded
        before close; the released layer cannot be reused.
        """
        if self._closed:
            return
        self.finish()
        self.last_plan = None
        self.buffer.destroy()
        del self._full_up, self._full_down, self._compact_up, self._compact_down
        self._reduce_buffers = self._local_grads = ()
        self.register_parameter("up", None)
        self.register_parameter("down", None)
        self._closed = True
