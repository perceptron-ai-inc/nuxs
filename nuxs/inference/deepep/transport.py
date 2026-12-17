# Adapted from the recovered real-row native adapter; native interfaces retain
# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Native DeepEP LL adapter for null-excluding, graph-compatible transport.

Install after native modular kernel construction and before warmup/capture.
The native factory, BatchedTritonExperts, combine and shared-expert scheduling
remain in charge. No AG/RS fallback or alternate MoE runner is used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol, cast

import torch
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import (
    DeepEPLLPrepareAndFinalize,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

from ...contract import UnsupportedProfileError
from ...weights import FP8_BLOCK_SIZE
from .._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K
from . import _EP_SIZES
from .dispatch import unique_dispatch_ids_triton
from .experts import NativeEPValidTokenTritonExperts
from .health import ResourceHealth

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    from ...contract import GatedActivation


class _HealthOwner(Protocol):
    __dict__: dict[str, object]
    _null_expert_resource_health: ResourceHealth


def _existing_resource_health(resource: object) -> ResourceHealth | None:
    # Exact pinned WorkspaceManager and Buffer are mutable Python instances.
    # Inspect their owned extension field without a global registry or creating
    # health state on baseline workers. This is an intentional SDK boundary.
    value = cast("_HealthOwner", resource).__dict__.get("_null_expert_resource_health")
    if value is not None and not isinstance(value, ResourceHealth):
        raise RuntimeError("invalid native EP resource health attachment")
    return value


def _resource_health(resource: object) -> ResourceHealth:
    health = _existing_resource_health(resource)
    if health is None:
        health = ResourceHealth()
        cast("_HealthOwner", resource)._null_expert_resource_health = health
    return health


def _current_workspace_health() -> ResourceHealth | None:
    try:
        workspace = mk.current_workspace_manager()
    except AssertionError:
        # Native GPU worker initialization has not established a workspace yet.
        return None
    return _existing_resource_health(workspace)


def require_current_workspace_healthy() -> None:
    """Guard native worker entries BEFORE any eager work or cached graph replay.

    Healthy/baseline workers perform no CUDA work or health-state mutation.
    Kernel apply guards alone cannot protect cached replay or queued RPCs.
    """
    health = _current_workspace_health()
    if health is not None:
        health.require_healthy()


def mark_current_workspace_unhealthy(reason: str) -> None:
    """Permanently quarantine optimized resources after native execution failure.

    Graph replay bypasses Python transport callbacks. The owning worker must
    mark failures at native execution/result-consumption boundaries before
    reraising. Store only the first plain reason, never an exception traceback.
    Unknown device state must not be drained or cleared here. Untagged baseline
    workers remain unchanged; this function creates no health or CUDA resources.
    """
    health = _current_workspace_health()
    if health is None:
        return
    health.mark_unhealthy(reason)
    for buffer in health.buffer_dependencies:
        buffer.mark_unhealthy(reason)


class _ReceiveStatus(Enum):
    UNAVAILABLE = auto()
    NOT_STARTED = auto()
    ENQUEUING = auto()
    COMPLETE = auto()
    FAILED = auto()


@dataclass(slots=True)
class _PendingDispatch:
    call_token: object
    inputs: tuple[torch.Tensor, ...]
    hook: Callable[[], None] | None = None
    receiver: mk.ReceiverType | None = None
    status: _ReceiveStatus = _ReceiveStatus.UNAVAILABLE


@dataclass(slots=True)
class _PendingCombine:
    call_token: object
    root: torch.cuda.Stream
    output: torch.Tensor
    fused_expert_output: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    # The pinned SDK returns an untyped handle tuple. Retain it without
    # interpreting or copying its root-owned tensors and integer metadata.
    handle: tuple[object, ...]
    receive_hook: Callable[[], None] | None
    native_receiver: Callable[[], None] | None
    resources: tuple[ResourceHealth, ...]
    receive_status: _ReceiveStatus = _ReceiveStatus.UNAVAILABLE
    receive_error: BaseException | None = None
    done_recorded: bool = False


@dataclass(slots=True)
class _CombineSlot:
    stream: torch.cuda.Stream
    ready: torch.cuda.Event
    done: torch.cuda.Event
    pending: _PendingCombine | None = None


def _require_no_dbo() -> None:
    if dbo_enabled():
        raise ValueError("optimized native EP does not support DBO")


def _pending_combine(state: _CombineSlot, call_token: object) -> _PendingCombine:
    pending = state.pending
    if pending is None or pending.call_token is not call_token:
        raise RuntimeError("native combine call is no longer pending")
    return pending


def _poison_resources(pending: _PendingCombine, reason: str) -> None:
    for health in pending.resources:
        health.mark_unhealthy(reason)


def _record_combine_done(state: _CombineSlot, pending: _PendingCombine) -> None:
    if not pending.done_recorded:
        with torch.cuda.stream(state.stream):
            state.done.record(state.stream)
        pending.done_recorded = True


def _enqueue_native_receive(state: _CombineSlot, call_token: object) -> None:
    pending = _pending_combine(state, call_token)
    if pending.receive_status is not _ReceiveStatus.NOT_STARTED:
        raise RuntimeError("native combine receive hook unavailable or already enqueued")
    hook = pending.receive_hook
    assert hook is not None
    # Consume before invoking the native callback: an exception can mean an
    # unknown partial enqueue, so this callback must never be blindly retried.
    pending.receive_hook = None
    pending.receive_status = _ReceiveStatus.ENQUEUING
    try:
        with torch.cuda.stream(state.stream):
            hook()
    except BaseException as error:
        pending.receive_error = error
        pending.receive_status = _ReceiveStatus.FAILED
        _poison_resources(pending, "native receive completion unknown; worker must abort")
        raise
    pending.receive_status = _ReceiveStatus.COMPLETE
    _record_combine_done(state, pending)


def _has_routing_tables(source: DeepEPLLPrepareAndFinalize) -> bool:
    return (
        source.global_to_physical is not None
        or source.physical_to_global is not None
        or source.local_expert_global_ids is not None
    )


class NativeEPOptimizedPrepareAndFinalize(DeepEPLLPrepareAndFinalize):
    """Deduplicate dispatch only; native combine uses all original route slots.

    DeepEP's LL send buffer has one slot per expert and source token. Thus a
    duplicate token/expert must be sent once, but every original contribution
    must still be accumulated by native combine with its own routing weight.
    """

    def __init__(
        self,
        source: DeepEPLLPrepareAndFinalize,
        *,
        top_k: int,
        num_experts: int,
        rank: int,
        device: torch.device,
    ) -> None:
        _require_no_dbo()
        if torch.device(device).type != "cuda":
            raise ValueError("native DeepEP transport requires CUDA; no CPU transport exists")
        if source.num_dispatchers() not in _EP_SIZES:
            raise ValueError("optimized native EP requires EP2 or EP8")
        if num_experts != NUM_EXPERTS or top_k != TOP_K:
            raise ValueError("optimized native EP requires 256 real experts and top_k=8")
        if not 0 <= rank < source.num_dispatchers():
            raise ValueError("rank must belong to the expert parallel group")
        if source.max_tokens_per_rank <= 0:
            raise ValueError("dispatch capacity must be positive")
        if _has_routing_tables(source):
            raise ValueError("optimized native EP does not support EPLB routing tables")
        if source.use_ue8m0_dispatch:
            raise ValueError("optimized native EP requires unrounded FP32 block128 scales, not UE8M0")
        super().__init__(
            source.buffer,
            max_tokens_per_rank=source.max_tokens_per_rank,
            num_dispatchers=source.num_dispatchers(),
            use_fp8_dispatch=source.use_fp8_dispatch,
        )
        self.top_k = top_k
        self.num_experts = num_experts
        self._buffer_health = _resource_health(self.buffer)
        self._workspace_owner: object | None = None
        self._resources: tuple[ResourceHealth, ...] = (self._buffer_health,)
        self._owner_impl: mk.FusedMoEKernelModularImpl | None = None
        num_local_experts = num_experts // self.num_dispatchers()
        self.dispatch_ids: tuple[torch.Tensor, ...] = tuple(
            torch.empty((self.max_tokens_per_rank, top_k), dtype=torch.int64, device=device) for _ in self.handles
        )
        # Resolve an unindexed CUDA device to the actual allocation device once,
        # before capture, rather than rejecting CUDA:rank inputs as unequal to CUDA.
        self.device = self.dispatch_ids[0].device
        # Reuse metadata and count storage in both eager and captured execution.
        self._metadata: tuple[mk.ExpertTokensMetadata, ...] = tuple(
            mk.ExpertTokensMetadata(
                expert_num_tokens=torch.zeros(num_local_experts, dtype=torch.int32, device=device),
                expert_num_tokens_cpu=None,
            )
            for _ in self.handles
        )
        self._combine_slots: tuple[_CombineSlot, ...] = ()
        self._dispatch_borrows: list[_PendingDispatch | None] = [None for _ in self.handles]
        if self.device.type == "cuda":
            self._initialize_combine_overlap()

    def _initialize_combine_overlap(self) -> None:
        _require_no_dbo()
        if self._combine_slots:
            return
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("initialize native combine streams before warmup/capture")
        root = torch.cuda.current_stream(self.device)
        states: list[_CombineSlot] = []
        for _ in self.handles:
            stream = torch.cuda.Stream(device=self.device)
            ready = torch.cuda.Event(enable_timing=False)
            done = torch.cuda.Event(enable_timing=False)
            # Events are lazy CUDA resources: realize both before capture, with
            # a complete fork/join and no host synchronization.
            ready.record(root)
            stream.wait_event(ready)
            done.record(stream)
            root.wait_event(done)
            states.append(_CombineSlot(stream=stream, ready=ready, done=done))
        self._combine_slots = tuple(states)

    def _check_resources(self, *, bind_workspace: bool = False) -> None:
        # Once bound, workspace health includes every Buffer it has used.
        if bind_workspace:
            workspace = mk.current_workspace_manager()
            if self._workspace_owner is not None and workspace is not self._workspace_owner:
                raise RuntimeError("native EP owning WorkspaceManager changed")
            if self._workspace_owner is None:
                self._buffer_health.require_healthy()
                self._workspace_owner = workspace
                workspace_health = _resource_health(workspace)
                # A cached graph may belong to another WorkspaceManager yet
                # share this Buffer. Its outer worker check must see Buffer
                # poison too. Dependencies are per-owner, never a registry.
                if not any(health is self._buffer_health for health in workspace_health.buffer_dependencies):
                    workspace_health.buffer_dependencies.append(self._buffer_health)
                self._resources = (self._buffer_health, workspace_health)
        self._resources[-1].require_healthy()

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        """Configure native batched experts and reject packed UE8M0 dispatch scales."""
        if not isinstance(fused_experts, BatchedTritonExperts):
            # An unsupported vLLM configuration, not an ill-typed call.
            raise ValueError("optimized native EP requires native BatchedTritonExperts")  # noqa: TRY004
        # BatchedTriton consumes ordinary FP32 block scales, never packed UE8M0.
        super().post_init_setup(fused_experts)
        if self.use_ue8m0_dispatch:
            raise ValueError("optimized native EP requires unrounded FP32 block128 scales")

    def prepare_async(  # noqa: C901 - Preserve native borrow and receive ordering.
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[Callable[[], None], mk.ReceiverType]:
        """Dispatch unique token-expert pairs and return the receive hook and metadata receiver."""
        _require_no_dbo()
        self._check_resources()
        slot = dbo_current_ubatch_id()
        if self._combine_slots and self._combine_slots[slot].pending is not None:
            raise RuntimeError("previous native combine is still pending")
        if _has_routing_tables(self):
            raise ValueError("optimized native EP does not support EPLB routing tables")
        if a1.ndim != 2 or a1.shape[1] != HIDDEN_SIZE or a1.dtype is not torch.bfloat16:
            raise ValueError("optimized native EP requires [tokens, 2048] BF16 input")
        if a1.shape[0] > self.max_tokens_per_rank:
            raise ValueError("input exceeds persistent dispatch capacity")
        if (
            num_experts != self.num_experts
            or topk_ids.shape != (a1.shape[0], self.top_k)
            or topk_weights.shape != topk_ids.shape
            or topk_ids.dtype is not torch.int64
            or topk_weights.dtype is not torch.float32
            or a1.device != self.device
            or topk_ids.device != self.device
            or topk_weights.device != self.device
        ):
            raise ValueError(
                "optimized native EP requires matching native int64 IDs and FP32 weights on the input device"
            )
        if apply_router_weight_on_input:
            raise ValueError("optimized native EP applies original top-k weights only in combine")
        if quant_config.quant_dtype is not None and (
            quant_config.quant_dtype is not torch.float8_e4m3fn
            or quant_config.block_shape != [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]
            or not self.use_fp8_dispatch
        ):
            raise ValueError("optimized native EP supports only BF16 or serialized E4M3 block128 FP8")
        if self.use_fp8_dispatch and quant_config.quant_dtype is None:
            raise ValueError("FP8 dispatch requires block128 FP8 expert quantization")
        ids = self.dispatch_ids[slot][: a1.shape[0]]
        unique_dispatch_ids_triton(topk_ids, ids)
        # No early return for zero input, all nulls, or no local destinations:
        # every EP rank must participate in native dispatch and combine.
        pending = _PendingDispatch(object(), (a1, topk_weights, topk_ids, ids))
        self._dispatch_borrows[slot] = pending
        for health in self._resources:
            health.active_token = pending.call_token
        try:
            pending.hook, pending.receiver = super().prepare_async(
                a1,
                topk_weights,
                ids,
                num_experts,
                expert_map,
                apply_router_weight_on_input,
                quant_config,
                defer_input_quant,
            )
        except BaseException:
            for health in self._resources:
                health.mark_unhealthy("native dispatch completion unknown; worker must abort")
            raise
        pending.status = _ReceiveStatus.NOT_STARTED

        def run_hook() -> None:
            if pending.status is not _ReceiveStatus.NOT_STARTED:
                raise RuntimeError("native dispatch hook has already been consumed")
            pending.status = _ReceiveStatus.ENQUEUING
            try:
                assert pending.hook is not None
                pending.hook()
            except BaseException:
                pending.status = _ReceiveStatus.FAILED
                for health in self._resources:
                    health.mark_unhealthy("native dispatch receive completion unknown; worker must abort")
                raise
            pending.status = _ReceiveStatus.COMPLETE

        def receive() -> mk.PrepareResultType:
            if pending.status is not _ReceiveStatus.COMPLETE or self._dispatch_borrows[slot] is not pending:
                raise RuntimeError("native dispatch receiver requires one completed receive hook")
            try:
                assert pending.receiver is not None
                expert_x, scales, metadata, expert_ids, expert_weights = pending.receiver()
                assert metadata is not None
                persistent = self._metadata[slot]
                persistent.expert_num_tokens.copy_(metadata.expert_num_tokens)
                assert expert_ids is None
                assert expert_weights is None
            except BaseException:
                for health in self._resources:
                    health.mark_unhealthy("native dispatch result completion unknown; worker must abort")
                raise
            self._dispatch_borrows[slot] = None
            for health in self._resources:
                assert health.active_token is pending.call_token
                health.active_token = None
            pending.inputs = ()
            pending.hook = pending.receiver = None
            # Keep original non-deduplicated IDs/weights in the modular kernel.
            return expert_x, scales, persistent, None, None

        return run_hook, receive

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> tuple[Callable[[], None], Callable[[], None]]:
        """Combine with original route slots and return callbacks to receive and join the result."""
        _require_no_dbo()
        self._check_resources()
        if apply_router_weight_on_input or _has_routing_tables(self):
            raise ValueError("optimized native combine requires original weights and no routing tables")
        if not self._combine_slots:
            raise RuntimeError("initialize native CUDA combine streams before warmup/capture")
        slot = dbo_current_ubatch_id()
        state = self._combine_slots[slot]
        if state.pending is not None:
            raise RuntimeError("previous native combine is still pending")
        handle = self.handles[slot]
        assert handle is not None
        root = torch.cuda.current_stream(self.device)
        call_token = object()
        # Retain borrows and quarantine BOTH resource identities even if the
        # native SEND raises before returning a usable receive callback.
        pending = _PendingCombine(
            call_token=call_token,
            root=root,
            output=output,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            handle=handle,
            receive_hook=None,
            native_receiver=None,
            resources=self._resources,
        )
        state.pending = pending
        for health in pending.resources:
            health.active_token = call_token
        state.ready.record(root)
        state.stream.wait_event(state.ready)
        try:
            with torch.cuda.stream(state.stream):
                native_hook, native_receiver = super().finalize_async(
                    output,
                    fused_expert_output,
                    topk_weights,
                    topk_ids,
                    apply_router_weight_on_input,
                    weight_and_reduce_impl,
                )
            assert native_hook is not None
        except BaseException as error:
            pending.receive_error = error
            _poison_resources(
                pending,
                "native SEND did not provide a receive callback; worker must abort",
            )
            raise
        pending.receive_hook = native_hook
        pending.native_receiver = native_receiver
        pending.receive_status = _ReceiveStatus.NOT_STARTED

        def run_receive_hook() -> None:
            _require_no_dbo()
            _enqueue_native_receive(state, call_token)

        def receive() -> None:
            _require_no_dbo()
            pending = _pending_combine(state, call_token)
            if pending.receive_status is not _ReceiveStatus.COMPLETE or not pending.done_recorded:
                raise RuntimeError("native combine receive hook must complete before receiver")
            self._join_combine(slot, call_token)

        # Completed callbacks retain only the slot/token/adapter, never the
        # per-call native hook, handle or fused workspace after root join.
        return run_receive_hook, receive

    def _join_combine(self, slot: int, call_token: object) -> None:
        state = self._combine_slots[slot]
        pending = _pending_combine(state, call_token)
        assert pending.done_recorded
        # Root-owned borrows stay live until this mandatory join is ENQUEUED.
        # A failed join retains all borrows and shared-resource quarantine.
        pending.root.wait_event(state.done)
        self.handles[slot] = None
        state.pending = None
        for health in pending.resources:
            assert health.active_token is call_token
            health.active_token = None
        receiver = pending.native_receiver if pending.receive_status is _ReceiveStatus.COMPLETE else None
        del pending
        if receiver is not None:
            receiver()

    def drain_pending_combines(self) -> None:
        """Exceptional cleanup, not recovery from an unknown native receive.

        Known-complete receives may retry completion/join enqueue. Failed or
        unavailable receives permanently poison their shared resources; never
        retry those callbacks. Queued graph entries require the outer worker
        health guard, and unrecoverable failures must reach engine shutdown.
        """
        failures: list[BaseException] = []
        for slot, state in enumerate(self._combine_slots):
            pending = state.pending
            if pending is None:
                continue
            call_token = pending.call_token
            if pending.receive_status is _ReceiveStatus.NOT_STARTED:
                try:
                    _enqueue_native_receive(state, call_token)
                # Drain all slots before raising the accumulated failures.
                except BaseException as error:  # noqa: BLE001
                    failures.append(error)
            elif pending.receive_status in (
                _ReceiveStatus.UNAVAILABLE,
                _ReceiveStatus.ENQUEUING,
            ):
                _poison_resources(
                    pending,
                    "native receive callback or completion unavailable; worker must abort",
                )
                failures.append(pending.receive_error or RuntimeError("native receive completion unavailable"))
            elif pending.receive_status is _ReceiveStatus.FAILED:
                _poison_resources(pending, "native receive completion unknown; worker must abort")
                assert pending.receive_error is not None
                failures.append(pending.receive_error)
            if pending.receive_status is not _ReceiveStatus.COMPLETE:
                # Unknown partial native work retains every borrow until worker abort.
                continue
            try:
                _record_combine_done(state, pending)
                self._join_combine(slot, call_token)
            except BaseException as error:  # noqa: BLE001 - Drain all slots before raising the accumulated failures.
                failures.append(error)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup("native combine exceptional drain failed", failures)


class _NativeApply(Protocol):
    def __call__(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation = MoEActivation.SILU,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        shared_experts: mk.SharedExperts | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class _NativeFinalize(Protocol):
    def __call__(
        self,
        output: torch.Tensor,
        fused_out: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        shared_experts: mk.SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor: ...


class _NativeCallOwner(Protocol):
    apply: _NativeApply
    _finalize: _NativeFinalize


def _install_call_boundaries(
    impl: mk.FusedMoEKernelModularImpl,
    adapter: NativeEPOptimizedPrepareAndFinalize,
) -> None:
    if adapter._owner_impl is impl:
        return
    if adapter._owner_impl is not None:
        raise ValueError("native prepare/finalize adapter already has a different call owner")
    # Pinned native impl is a mutable Python instance. Keep its original bound
    # methods and signatures; never replace the SDK class, runner, or kernel.
    owner = cast("_NativeCallOwner", impl)
    original_apply = owner.apply
    original_finalize = owner._finalize

    def guarded_apply(
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: MoEActivation = MoEActivation.SILU,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        shared_experts: mk.SharedExperts | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _require_no_dbo()
        if activation is not MoEActivation.SILU:
            raise ValueError("native DeepEP calls must retain vLLM's SILU split gate/up layout")
        adapter._check_resources(bind_workspace=True)
        try:
            return original_apply(
                hidden_states,
                w1,
                w2,
                topk_ids,
                topk_weights,
                activation,
                global_num_experts,
                expert_map,
                apply_router_weight_on_input,
                shared_experts,
                shared_experts_input,
            )
        except BaseException as error:
            for health in adapter._resources:
                health.mark_unhealthy(f"native execution failed: {type(error).__name__}")
            raise

    def guarded_finalize(
        output: torch.Tensor,
        fused_out: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        shared_experts: mk.SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        _require_no_dbo()
        try:
            return original_finalize(
                output,
                fused_out,
                hidden_states,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                shared_experts,
                shared_experts_input,
            )
        except BaseException as original_error:
            try:
                adapter.drain_pending_combines()
            # Report both failures, including interrupted cleanup.
            except BaseException as cleanup_error:  # noqa: BLE001
                raise BaseExceptionGroup(
                    "native finalize failed and exceptional combine drain failed",
                    [original_error, cleanup_error],
                ) from None
            raise

    owner.apply = guarded_apply
    owner._finalize = guarded_finalize
    adapter._owner_impl = impl


def install_deepep(
    kernel: mk.FusedMoEKernel,
    *,
    weight_dtype: torch.dtype | None = None,
    activation: GatedActivation = "swiglu",
) -> NativeEPOptimizedPrepareAndFinalize:
    """Install native P/F and instance-local owning-call lifetime guards.

    Call before model warmup and graph capture.

    The caller selects deepep_low_latency + frontend triton and supplies
    to_optimized_ep_routes() IDs/weights to the unmodified native MoERunner.
    Keep MoEActivation.SILU for vLLM's split gate/up layout and workspace;
    the valid-token kernel alone applies the selected gated activation.
    This function never patches SDK globals or checkpoints.
    """
    _require_no_dbo()
    impl = kernel.impl
    if not isinstance(impl, mk.FusedMoEKernelModularImpl):
        # A valid input kernel can have an unsupported implementation.
        raise ValueError("optimized native EP requires the native modular kernel")  # noqa: TRY004
    source = impl.prepare_finalize
    if not isinstance(source, DeepEPLLPrepareAndFinalize) or not isinstance(impl.fused_experts, BatchedTritonExperts):
        # Unsupported configuration of native experts and transport.
        raise ValueError("optimized native EP requires native DeepEP LL and BatchedTritonExperts; no dense fallback")  # noqa: TRY004
    if weight_dtype is not None:
        loaded_dtype = impl.fused_experts.quant_config.weight_quant_dtype or torch.bfloat16
        if loaded_dtype is not weight_dtype:
            raise UnsupportedProfileError(f"DeepEP profile requires {weight_dtype} weights, loaded {loaded_dtype}")
    config = kernel.moe_config
    parallel = config.moe_parallel_config
    if (
        not parallel.use_ep
        or (parallel.tp_size, parallel.dp_size, parallel.ep_size) not in ((1, 2, 2), (1, 8, 8))
        or parallel.pcp_size != 1
        or parallel.sp_size != 1
        or parallel.enable_eplb
        or parallel.all2all_backend != "deepep_low_latency"
        or config.moe_backend != "triton"
        or config.hidden_dim != HIDDEN_SIZE
        or config.has_bias
        or config.is_lora_enabled
        or config.in_dtype is not torch.bfloat16
        or config.num_local_experts != NUM_EXPERTS // parallel.ep_size
        or config.num_logical_experts != NUM_EXPERTS
        or config.intermediate_size != INTERMEDIATE_SIZE
        or source.num_dispatchers() != parallel.ep_size
    ):
        raise ValueError(
            "optimized native EP requires TP1/DP=EP2 or EP8, BF16 hidden2048, LL and frontend triton, no EPLB"
        )
    if isinstance(source, NativeEPOptimizedPrepareAndFinalize):
        if type(impl.fused_experts) is not NativeEPValidTokenTritonExperts:
            raise ValueError("installed optimized native EP has an inconsistent expert class")
        if impl.fused_experts.gated_activation != activation:
            raise ValueError("optimized native EP cannot change its installed gated activation")
        _install_call_boundaries(impl, source)
        return source
    experts = NativeEPValidTokenTritonExperts.from_native(impl.fused_experts, activation=activation)
    adapter = NativeEPOptimizedPrepareAndFinalize(
        source,
        top_k=config.experts_per_token,
        num_experts=config.num_experts,
        rank=parallel.ep_rank,
        device=torch.device(config.device),
    )
    adapter.post_init_setup(experts)
    impl.fused_experts = experts
    impl.prepare_finalize = adapter
    _install_call_boundaries(impl, adapter)
    return adapter
