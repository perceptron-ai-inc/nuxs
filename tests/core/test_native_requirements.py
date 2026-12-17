import json
import sys
from pathlib import Path

import pytest
import torch

import setup_native
from nuxs._native import TORCH_ABI, TRAINING_PACKAGES, VERSIONS, require_hopper
from nuxs.contract import BackendUnavailableError, NullExpertConfig, UnsupportedProfileError
from nuxs.inference.deepep import require_native_dependencies
from nuxs.inference.local.vllm import prepare_vllm_layer


def test_native_test_command_blocks_when_cuda_is_hidden(monkeypatch, capfd):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(setup_native, "NATIVE_ENV", Path(sys.prefix))
    monkeypatch.setattr(sys, "argv", ["setup_native.py", "test"])

    assert setup_native.main() == setup_native._Exit.BLOCKED
    report = json.loads(capfd.readouterr().out)
    assert report["profile"] == "training"
    assert report["blockers"]


def test_installer_and_wheel_admit_the_same_native_dependencies():
    # Wheels ship without uv.lock; their runtime checks must still accept what setup installs.
    training = setup_native._locked_versions(setup_native._Profile.TRAINING)
    full = setup_native._locked_versions(setup_native._Profile.ALL)
    assert TORCH_ABI == setup_native._torch_abi(training) == setup_native._torch_abi(full)
    for package in ("triton", *TRAINING_PACKAGES):
        assert training[package] == VERSIONS[package]
    for package, required in VERSIONS.items():
        assert full[package] == required


def test_vllm_rejects_cpu_router_before_loading_sdk():
    # Even a missing vLLM installation must not mask an incompatible router device.
    router = torch.zeros(9, 128, dtype=torch.bfloat16)
    with pytest.raises(BackendUnavailableError, match="CUDA"):
        prepare_vllm_layer(None, NullExpertConfig(8, 8, 2), router, num_tokens=1)


def test_hopper_admission_uses_the_requested_gpu_and_follows_rank_selection(monkeypatch):
    # A process can prepare a layer on one GPU and then select another for DeepEP.
    hopper, blackwell = torch.device("cuda:0"), torch.device("cuda:1")
    capabilities = {hopper: (9, 0), blackwell: (10, 0)}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    assert require_hopper(hopper) == hopper
    with pytest.raises(UnsupportedProfileError, match=r"SM90.*cuda:1.*SM100"):
        require_native_dependencies()
