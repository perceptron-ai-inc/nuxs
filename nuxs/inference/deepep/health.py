# Adapted from the recovered real-row native adapter; native interfaces retain
# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Host-only fail-closed ownership, shared by native buffer and workspace."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ResourceHealth:
    """Block reuse of a busy or failed DeepEP Buffer, including replay by any workspace that uses it."""

    active_token: object | None = None
    poisoned_reason: str | None = None
    buffer_dependencies: list[ResourceHealth] = field(default_factory=list)

    def mark_unhealthy(self, reason: str) -> None:
        """Quarantine the resource permanently, preserving the first failure reason."""
        if self.poisoned_reason is None:
            self.poisoned_reason = reason

    def require_healthy(self) -> None:
        """Reject reuse if this resource or a dependent buffer is poisoned or still borrowed."""
        if self.poisoned_reason is not None:
            raise RuntimeError(f"native EP shared resource poisoned; worker must abort: {self.poisoned_reason}")
        if self.active_token is not None:
            raise RuntimeError("undrained native combine pending on shared resource")
        for buffer in self.buffer_dependencies:
            buffer.require_healthy()
