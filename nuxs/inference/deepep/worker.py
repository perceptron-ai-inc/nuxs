# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Check shared buffers before a worker can replay a cached CUDA graph.

In vLLM 0.27.1, model execution, dummy batches and sampling use separate
worker calls. Check each call outside the captured graph. For asynchronous
results, check for delayed CUDA errors when the caller invokes get_output().
This covers single-process and multiprocessing workers. Ray compiled DAGs
bypass these calls.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import Worker

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput


def require_native_ep_worker_workspace_healthy() -> None:
    """Consult current shared-resource health without importing unused transport.

    Optimized resources can only be installed through this app transport module.
    If it has never loaded, baseline workers have no such resources to check.
    Recheck module presence and actual workspace health on every RPC; never cache
    a healthy decision, clear poison, allocate, synchronize or launch CUDA work.
    """
    if f"{__package__}.transport" not in sys.modules:
        return
    from .transport import require_current_workspace_healthy

    require_current_workspace_healthy()


def mark_native_ep_worker_workspace_unhealthy(reason: str) -> None:
    """Record terminal shared-resource poison without loading unused transport."""
    if f"{__package__}.transport" not in sys.modules:
        return
    from .transport import mark_current_workspace_unhealthy

    mark_current_workspace_unhealthy(reason)


class _HealthObservedAsyncOutput(AsyncModelRunnerOutput):
    """Own the native result, not a bound callback; preserve deferred SDK observation."""

    def __init__(self, native_output: AsyncModelRunnerOutput) -> None:
        self._native_output = native_output

    def get_output(self) -> ModelRunnerOutput:
        require_native_ep_worker_workspace_healthy()
        try:
            return self._native_output.get_output()
        except Exception as error:
            mark_native_ep_worker_workspace_unhealthy(f"native async get_output failed: {type(error).__name__}")
            raise


class NativeEPOptimizedWorker(Worker):
    """Check shared buffers before execution and prevent reuse after a failure."""

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Check workspace health before execution and guard deferred results."""
        require_native_ep_worker_workspace_healthy()
        try:
            output = super().execute_model(scheduler_output)
        except Exception as error:
            mark_native_ep_worker_workspace_unhealthy(f"native execute_model failed: {type(error).__name__}")
            raise
        return _HealthObservedAsyncOutput(output) if isinstance(output, AsyncModelRunnerOutput) else output

    def execute_dummy_batch(self) -> None:
        """Guard the native dummy forward used to keep data-parallel ranks in step."""
        require_native_ep_worker_workspace_healthy()
        try:
            super().execute_dummy_batch()
        except Exception as error:
            mark_native_ep_worker_workspace_unhealthy(f"native execute_dummy_batch failed: {type(error).__name__}")
            raise

    def sample_tokens(self, grammar_output: GrammarOutput | None) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        """Guard sampling and record failures even when the SDK defers result delivery."""
        require_native_ep_worker_workspace_healthy()
        try:
            output = super().sample_tokens(grammar_output)
        except Exception as error:
            mark_native_ep_worker_workspace_unhealthy(f"native sample_tokens failed: {type(error).__name__}")
            raise
        return _HealthObservedAsyncOutput(output) if isinstance(output, AsyncModelRunnerOutput) else output
