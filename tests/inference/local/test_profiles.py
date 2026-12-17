import json
from importlib.resources import files
from types import SimpleNamespace

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from nuxs.contract import BackendUnavailableError, NullExpertConfig, UnsupportedProfileError
from nuxs.inference.local import (
    ActivationPath,
    RouterProjection,
    prepare_local,
    router_padding_eligible,
    select_local_paths,
    validate_local_profile,
)
from nuxs.inference.local.vllm import VllmLocalLayer, _fingerprint


def banks(d=256, f=128, dtype=torch.bfloat16):
    return torch.empty((8, 2 * f, d), dtype=dtype), torch.empty((8, d, f), dtype=dtype)


@pytest.mark.parametrize(("experts", "nulls"), [(1025, 1), (8, 2**31 - 8)])
def test_local_rejects_unsupported_selector_before_loading_cuda(experts, nulls):
    up = torch.empty(experts, 256, 128, dtype=torch.bfloat16, device="meta")
    down = torch.empty(experts, 128, 128, dtype=torch.bfloat16, device="meta")
    with pytest.raises(UnsupportedProfileError, match="triton routing"):
        prepare_local(NullExpertConfig(experts, nulls, 8), up, down, num_tokens=1)


def test_local_top_k_is_stricter_than_the_selector():
    up, down = banks()
    assert validate_local_profile(NullExpertConfig(8, 32, 32), up, down, num_tokens=1)["top_k"] == 32
    with pytest.raises(UnsupportedProfileError, match="top_k<=32"):
        prepare_local(NullExpertConfig(8, 32, 33), up, down, num_tokens=1)


@given(t=st.integers(1, 4096), rows=st.integers(2, 513), bias=st.booleans(), invariant=st.booleans())
def test_router_padding_exact_guard(t, rows, bias, invariant):
    # Padding can change a near-tie; bias and batch invariance must opt out even above the threshold.
    assert router_padding_eligible(num_tokens=t, rows=rows, has_bias=bias, batch_invariant=invariant) == (
        t >= 129 and rows % 8 != 0 and not bias and not invariant
    )


@pytest.mark.parametrize(("t", "expected"), [(128, False), (129, True)])
def test_router_padding_threshold(t, expected):
    projection = RouterProjection(torch.randn(9, 16), num_tokens=t)
    assert projection.padded is expected
    # Only the GEMM sees extra rows; consumers must still receive exactly one physical null logit.
    assert json.loads(json.dumps(projection.receipt)) == {
        "router_padded": expected,
        "batch_invariant": False,
        "physical_rows": 9,
        "projection_rows": 16 if expected else 9,
        "near_tie_quality_parity": "not_established",
    }
    assert projection(torch.randn(t, 16)).shape == (t, 9)


def test_router_snapshot_refresh_is_explicit():
    # Padding takes a copy, so a transfer to the borrowed bank is invisible until refresh.
    weight = torch.randn(9, 16)
    projection = RouterProjection(weight, num_tokens=129)
    x = torch.randn(129, 16)
    before = projection(x).clone()
    weight.add_(1)
    torch.testing.assert_close(projection(x), before, rtol=0, atol=0)
    projection.refresh()
    torch.testing.assert_close(
        projection(x), torch.nn.functional.linear(x, projection.projected_weight)[:, :9], rtol=0, atol=0
    )
    assert not torch.equal(projection(x), before)


@given(t=st.integers(1, 5000), k=st.integers(1, 32), block=st.sampled_from([16, 32, 64, 128]), fp8=st.booleans())
def test_path_guard_properties(t, k, block, fp8):
    # Pin the launch guards independently: private kernels trust these decisions without checking again.
    path = select_local_paths(num_tokens=t, top_k=k, block_m=block, hidden_dim=256, intermediate_dim=128, fp8=fp8)
    assert (path.alignment == "decode16") == (t <= 8 and k == 8 and block == 16)
    assert (path.alignment == "parallel") == (t * k >= 32768)
    assert not fp8 or path.gemm1 == path.gemm2 == "native"
    if fp8:
        assert path.activation is (ActivationPath.FP8_INPUT_GRID if t * k >= 32768 else ActivationPath.FP8_ROUTE_GRID)
    assert (path.gemm1 == "fused_bf16_decode") == (not fp8 and t <= 32 and block % 16 == 0)
    assert (path.gemm1 == "fused_bf16_prefill") == (not fp8 and t >= 4096 and block % 128 == 0)
    assert (path.gemm2 == "atomic_fp32") == (not fp8 and t <= 32 and k == 8 and block == 16)
    assert path.persistent_mm1_eligible == (fp8 and t * k >= 32768)
    assert path.persistent_mm2_eligible == (fp8 and t * k >= 32768)


def test_guard_receipt_semantic_snapshot():
    # The two projections qualify separately: the inner width is D for GEMM1 but F for GEMM2.
    receipt = select_local_paths(num_tokens=4096, top_k=8, block_m=64, hidden_dim=2048, intermediate_dim=512, fp8=True)
    assert json.loads(json.dumps(receipt.__dict__)) == {
        "alignment": "parallel",
        "gemm1": "native",
        "gemm2": "native",
        "activation": "private_fp8_token_grid",
        "persistent_mm1_eligible": False,
        "persistent_mm2_eligible": True,
    }
    assert (
        select_local_paths(num_tokens=8, top_k=8, block_m=16, hidden_dim=256, intermediate_dim=128, fp8=False).gemm2
        == "atomic_fp32"
    )
    assert not select_local_paths(
        num_tokens=4096, top_k=8, block_m=64, hidden_dim=1024, intermediate_dim=1024, fp8=True
    ).persistent_mm2_eligible
    assert (
        select_local_paths(num_tokens=4096, top_k=8, block_m=128, hidden_dim=256, intermediate_dim=128, fp8=False).gemm1
        == "fused_bf16_prefill"
    )


@pytest.mark.parametrize(
    ("e", "d", "f", "k"), [(8, 2880, 128, 8), (8, 256, 2880, 8), (32, 2880, 2880, 4), (128, 2880, 2880, 4)]
)
def test_fp8_2880_rejected_before_native_import(e, d, f, k):
    # Meta tensors exercise the consumer-visible guard without allocating huge banks.
    up = torch.empty((e, 2 * f, d), dtype=torch.float8_e4m3fn, device="meta")
    down = torch.empty((e, d, f), dtype=torch.float8_e4m3fn, device="meta")
    with pytest.raises(UnsupportedProfileError, match="block128 FP8 requires"):
        prepare_local(NullExpertConfig(e, e, k), up, down, num_tokens=1)


def test_fp8_native_scale_layout_and_bf16_eligibility():
    cfg = NullExpertConfig(8, 8, 8)
    up, down = banks()
    assert validate_local_profile(cfg, up, down, num_tokens=8)["fp8"] is False
    with pytest.raises(BackendUnavailableError):
        prepare_local(cfg, up, down, num_tokens=8)
    fp8_up, fp8_down = banks(dtype=torch.float8_e4m3fn)
    scales1, scales2 = torch.ones(8, 2, 2), torch.ones(8, 2, 1)
    assert validate_local_profile(cfg, fp8_up, fp8_down, num_tokens=8, up_scales=scales1, down_scales=scales2)["fp8"]
    # Square scales keep the right shape after transposition but violate native contiguous indexing.
    with pytest.raises(UnsupportedProfileError):
        validate_local_profile(
            cfg, fp8_up, fp8_down, num_tokens=8, up_scales=scales1.transpose(1, 2), down_scales=scales2
        )


def test_native_weight_snapshot_detects_mutation_without_sdk_patch():
    # Rebinding the layer does not touch the old tensor's version; in-place writes do.
    up, down = banks()
    layer = SimpleNamespace(w13_weight=up, w2_weight=down)
    executor = SimpleNamespace(up=up, down=down, fp8=False)
    view = VllmLocalLayer(layer, executor, None, None, (up, down), _fingerprint((up, down)))
    view.assert_weights_unchanged()
    layer.w13_weight = up.clone()
    with pytest.raises(UnsupportedProfileError, match="replaced"):
        view.assert_weights_unchanged()
    layer.w13_weight = up
    up.zero_()
    with pytest.raises(UnsupportedProfileError):
        view.assert_weights_unchanged()


def test_installed_tuning_geometry():
    # Check the packaged table on both sides of the decode-to-prefill tile change.
    resource = files("nuxs.inference.local").joinpath(
        "tuning", "E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8,block_shape=[128,128].json"
    )
    table = json.loads(resource.read_text(encoding="utf-8"))
    decode = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    }
    assert table["1"] == {**decode, "num_stages": 4}
    assert table["512"] == decode
    assert table["513"] == {**decode, "BLOCK_SIZE_M": 64, "GROUP_SIZE_M": 32}
