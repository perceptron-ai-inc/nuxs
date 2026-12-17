"""Load optional GPU dependencies at training preparation, never on the CPU reference path."""

from importlib import import_module

import torch

from .._native import TRAINING_PACKAGES, require_hopper, require_runtime
from ..contract import BackendUnavailableError
from . import _router
from .constants import QUACK_GATHER_ABI


def _load_native(device: torch.device) -> None:
    require_hopper(device)
    require_runtime(*TRAINING_PACKAGES)
    try:
        from nuxs_kernels import quack

        if getattr(quack, "NULL_EXPERT_GATHER_ABI", None) != QUACK_GATHER_ABI:
            raise BackendUnavailableError(f"requires the maintained QuACK gathered-load fork (ABI {QUACK_GATHER_ABI})")
        # Fail during preparation rather than on the first forward or graph capture.
        import_module("nuxs_kernels.quack.gemm_interface")
        import_module("._topk", __package__)
        import_module("._reduce", __package__)
        import_module("..routing._metadata", __package__)
        _router._triton_kernels()
    except (ImportError, OSError) as exc:
        raise BackendUnavailableError("install the pinned QuACK training environment") from exc
