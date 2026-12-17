# Adapted from the recovered real-row native adapter; native interfaces retain
# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Admission and qualification for the pinned SDK's native shared overlap.

The explicit optimized bundle selects the SDK auxiliary shared executor so the
entire origin-local gated FFN can overlap routed experts. SDK SharedExperts
retains its stream waits and single-consume output. Do not relocate the input,
repeat its sigmoid gate, or confuse the older MK combine-side overlap with this
requested shared/routed schedule.

Admission is not proof of concurrent device execution. Final qualification must
supply correlated CUDA kernel intervals from a profiler trace, including graph
replay. Python forward hooks alone cannot observe replayed CUDA graph kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Protocol

import torch
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)

from . import _EP_SIZES
from .shared import NativeEPAuxSharedExperts

if TYPE_CHECKING:
    from pathlib import Path

    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig


class _AsyncPrepareFinalize(Protocol):
    def supports_async(self) -> bool: ...


class _NativeKernel(Protocol):
    is_monolithic: bool
    can_overlap_shared_experts: bool
    prepare_finalize: _AsyncPrepareFinalize


class _NativeQuantMethod(Protocol):
    is_monolithic: bool
    mk_can_overlap_shared_experts: bool
    moe_kernel: _NativeKernel | None


class _NativeRoutedExperts(Protocol):
    quant_method: _NativeQuantMethod


class NativeSharedOverlapRunner(Protocol):
    """The pinned MoERunner attributes needed after communication setup."""

    moe_config: FusedMoEConfig
    enable_dbo: bool
    _shared_experts: SharedExperts | None
    routed_experts: _NativeRoutedExperts

    @property
    def shared_experts(self) -> SharedExperts | None:
        """Return the runner's shared expert wrapper, if configured."""
        ...


@dataclass(frozen=True, slots=True)
class NativeSharedOverlapConfig:
    """Observed scheduling configuration, deliberately not measured evidence."""

    order: SharedExpertsOrder
    all2all_backend: str
    prepare_finalize_type: str
    origin_local_tokens: int
    hidden_size: int


def _require_overlap_parallelism(parallel: FusedMoEParallelConfig) -> None:
    if parallel.enable_eplb:
        raise ValueError("Native shared overlap does not support EPLB")
    if (
        not parallel.use_ep
        or parallel.tp_size != 1
        or parallel.dp_size not in _EP_SIZES
        or parallel.ep_size != parallel.dp_size
        or parallel.pcp_size != 1
        or parallel.sp_size != 1
    ):
        raise ValueError("Native shared overlap requires TP1 with DP=EP=2 or 8")
    if parallel.all2all_backend != "deepep_low_latency":
        raise ValueError("Native shared overlap requires graph-capable deepep_low_latency transport")


def _require_overlap_kernel(quant_method: _NativeQuantMethod) -> _NativeKernel:
    if quant_method.is_monolithic:
        raise ValueError("Native shared overlap requires a modular quant method")
    kernel = quant_method.moe_kernel
    if kernel is None:
        raise ValueError("Native shared overlap requires an initialized native modular kernel")
    if kernel.is_monolithic:
        raise ValueError("Native shared overlap requires a modular kernel")
    if not kernel.prepare_finalize.supports_async():
        raise ValueError("Native shared overlap requires async prepare/finalize")
    if not quant_method.mk_can_overlap_shared_experts or not kernel.can_overlap_shared_experts:
        raise ValueError("Native shared overlap is disabled by the native modular kernel")
    return kernel


def require_native_shared_overlap(
    runner: NativeSharedOverlapRunner,
    shared_input: torch.Tensor,
    *,
    gated_shared_expert: torch.nn.Module,
) -> NativeSharedOverlapConfig:
    """Fail closed after native communication setup, before capture/serving.

    ``gated_shared_expert`` must be the existing checkpoint-owned shared module,
    including its sigmoid gate. No weights, streams, tensors or runner methods
    are changed. CPU tensors permit SDK admission tests, not GPU qualification.
    Recheck after replacing any quant method or prepare/finalize implementation.
    """
    shared = runner.shared_experts
    if shared is None:
        raise ValueError("Native shared overlap requires shared experts")
    if type(shared) is not NativeEPAuxSharedExperts:
        raise ValueError("Native shared overlap requires the owned SDK auxiliary schedule")
    if shared._stream is None:
        raise ValueError("Native shared overlap requires the SDK auxiliary stream")
    if shared._layer is not gated_shared_expert:
        raise ValueError("Native shared module identity differs from the gated shared expert")
    if runner.enable_dbo or shared.enable_dbo:
        raise ValueError("Native shared overlap has not qualified DBO")
    config = runner.moe_config
    if shared._moe_config is not config:
        raise ValueError("Native shared overlap requires the runner's shared configuration identity")
    parallel = config.moe_parallel_config
    _require_overlap_parallelism(parallel)
    kernel = _require_overlap_kernel(runner.routed_experts.quant_method)
    if shared_input.dtype is not torch.bfloat16:
        raise ValueError("Native shared overlap requires BF16 origin-local input")
    if shared_input.ndim != 2 or shared_input.shape[1] != config.hidden_dim:
        raise ValueError("Native shared overlap input must have the configured hidden dimension")
    if any(output is not None for output in shared._output):
        raise ValueError("Native shared overlap found an unconsumed shared output")
    order = shared._determine_shared_experts_order(shared_input)
    expected = (
        SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        if shared_input.is_cuda
        else SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    if order is not expected:
        raise ValueError("Native shared overlap cannot fall back from its qualified auxiliary schedule")
    return NativeSharedOverlapConfig(
        order=order,
        all2all_backend=parallel.all2all_backend,
        prepare_finalize_type=type(kernel.prepare_finalize).__qualname__,
        origin_local_tokens=shared_input.shape[0],
        hidden_size=shared_input.shape[1],
    )


@dataclass(frozen=True, slots=True)
class DeviceKernelInterval:
    """One CUDA kernel on a shared profiler clock, in microseconds.

    Use kernel activity timestamps, never CPU launch ranges or the span from
    first launch to last completion. Stream and device IDs come from the trace.
    """

    device: int
    stream: int
    start_us: float
    end_us: float

    def __post_init__(self) -> None:
        if (
            self.device < 0
            or self.stream < 0
            or not isfinite(self.start_us)
            or not isfinite(self.end_us)
            or self.start_us < 0
            or self.end_us <= self.start_us
        ):
            raise ValueError("Invalid device kernel interval")


@dataclass(frozen=True, slots=True)
class SharedOverlapEvidence:
    """Trace-correlated evidence for one rank/layer/forward invocation.

    The qualification caller owns trace collection and kernel attribution. Graph
    replay provenance must come from the trace, not a requested graph flag.
    ``shared_invocations`` counts gated branches attributed to this invocation,
    not shared kernels (an FFN launches several). Retain the trace
    artifact for independent review. Empty-input invocations cannot prove overlap.
    """

    trace_path: Path
    rank: int
    layer_name: str
    invocation: int
    graph_replay: bool
    shared_invocations: int
    shared_kernels: tuple[DeviceKernelInterval, ...]
    combine_kernels: tuple[DeviceKernelInterval, ...]

    def require_overlap(self, *, require_graph_replay: bool = True) -> float:
        """Return actual intersecting kernel time in us, or reject the proof.

        No minimum speedup is asserted here. Parent correctness and performance
        thresholds are separate and unchanged. No file/device I/O occurs here.
        """
        if self.rank < 0 or self.invocation < 0 or not self.layer_name or not self.trace_path.name:
            raise ValueError("Shared overlap evidence requires trace and invocation provenance")
        if self.shared_invocations != 1:
            raise ValueError("The gated shared expert must execute exactly once")
        if require_graph_replay and not self.graph_replay:
            raise ValueError("Shared overlap qualification requires actual graph replay evidence")
        if not self.shared_kernels or not self.combine_kernels:
            raise ValueError("Shared overlap evidence requires shared and combine device kernels")
        devices = {kernel.device for kernel in (*self.shared_kernels, *self.combine_kernels)}
        if len(devices) != 1:
            raise ValueError("Shared and combine kernels must use the same device")
        intersections: list[tuple[float, float]] = []
        for shared in self.shared_kernels:
            for combine in self.combine_kernels:
                start = max(shared.start_us, combine.start_us)
                end = min(shared.end_us, combine.end_us)
                if end > start:
                    if shared.stream == combine.stream:
                        raise ValueError("Concurrent shared/combine kernels cannot use the same stream")
                    intersections.append((start, end))
        # Intersections may overlap; measure their union, not their sum.
        duration = 0.0
        union_end = float("-inf")
        for start, stop in sorted(intersections):
            duration += max(0.0, stop - max(start, union_end))
            union_end = max(union_end, stop)
        if duration <= 0:
            raise ValueError("No measured shared/combine device kernel overlap")
        return duration
