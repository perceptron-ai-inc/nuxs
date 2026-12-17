# Adapted from the recovered real-row native adapter; native interfaces retain
# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Native-only shared ordering with the unmodified SDK auxiliary executor.

This module owns selection policy, not another CUDA stream/event scheduler.
Physical shared/routed-GEMM overlap still requires full-SDK GPU attribution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts, SharedExpertsOrder

if TYPE_CHECKING:
    import torch


class NativeEPAuxSharedExperts(SharedExperts):
    """Opt-in ordering override; SDK retains stream waits and single-use output.

    Private fields are deliberately pinned to the qualified vLLM0.27.1 adapter
    boundary. The original gated layer/config/capability callback and stream are
    reused, not copied, patched globally, or represented by fake SDK objects.
    """

    @classmethod
    def from_native(cls, source: SharedExperts) -> NativeEPAuxSharedExperts:
        """Select auxiliary scheduling while retaining the SDK's idle stream and gated layer."""
        if type(source) not in (SharedExperts, cls):
            raise ValueError("requires the original SDK shared expert wrapper")
        if source.enable_dbo:
            raise ValueError("native auxiliary shared scheduling does not support DBO")
        if any(output is not None for output in source._output):
            raise ValueError("cannot replace a shared wrapper with pending output")
        if not source._mk_can_overlap_shared_experts():
            raise ValueError("native auxiliary shared scheduling requires async kernel support")
        if source._stream is None:
            raise ValueError("native auxiliary shared scheduling requires the SDK auxiliary stream")
        if source._disable_shared_experts_overlap:
            raise ValueError("native shared/routed overlap is disabled by unsupported configuration")
        if type(source) is cls:
            return source
        owned = cls(
            source._layer,
            source._moe_config,
            source.enable_dbo,
            source._mk_can_overlap_shared_experts,
        )
        # Keep the existing native stream and whole gated module/lifetime rules.
        owned._stream = source._stream
        return owned

    def _determine_shared_experts_order(self, hidden_states: torch.Tensor) -> SharedExpertsOrder:
        native_async = self._mk_can_overlap_shared_experts()
        if not hidden_states.is_cuda:
            if self._disable_shared_experts_overlap or not native_async:
                return SharedExpertsOrder.NO_OVERLAP
            return SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        if not native_async:
            raise ValueError("native shared overlap requires the qualified async transport")
        if self._disable_shared_experts_overlap or self._stream is None:
            raise ValueError("native shared overlap requires the enabled SDK auxiliary stream")
        # An empty source rank keeps the schedule so it can receive peer work.
        return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
