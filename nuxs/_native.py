"""Shared wheel-side native requirements, checked against the release lock in CI."""

from importlib.metadata import PackageNotFoundError, version

import torch

from .contract import BackendUnavailableError, UnsupportedProfileError

_HOPPER_CAPABILITY = (9, 0)
TORCH_ABI = ("2.13.0+cu130", "13.0")
VERSIONS = {
    "triton": "3.7.1",
    "nuxs-kernels": "0.1.0",
    "nvidia-cutlass-dsl": "4.6.0",
    "vllm": "0.27.1",
    "nvidia-nvshmem-cu13": "3.4.5",
}
TRAINING_PACKAGES = ("nuxs-kernels", "nvidia-cutlass-dsl")


def require_hopper(device: torch.device | None = None) -> torch.device:
    """Check the selected GPU at preparation, before loading native dependencies."""
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        raise BackendUnavailableError("Native execution requires CUDA on NVIDIA Hopper (SM90)")
    if device is None or device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) != _HOPPER_CAPABILITY:
        raise UnsupportedProfileError(f"Native execution requires Hopper (SM90); {device} is SM{major}{minor}")
    return device


def require_runtime(*packages: str) -> dict[str, str]:
    """Check the common Torch/CUDA/Triton ABI plus only the selected backend's packages."""
    actual = torch.__version__, torch.version.cuda
    if actual != TORCH_ABI:
        raise UnsupportedProfileError(f"Native Torch/CUDA ABI requires {TORCH_ABI}, found {actual}")
    installed = {}
    for name in ("triton", *packages):
        expected = VERSIONS[name]
        try:
            installed[name] = version(name)
        except PackageNotFoundError as error:
            raise BackendUnavailableError(f"Missing {name}=={expected}") from error
        if name == "nuxs-kernels" and packages == TRAINING_PACKAGES and installed[name] == f"{expected}+training":
            continue
        if installed[name] != expected:
            raise BackendUnavailableError(f"Requires {name}=={expected}, found {installed[name]}")
    return installed
