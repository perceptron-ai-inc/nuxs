import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from nuxs.contract import GATED_ACTIVATIONS, LogicalRoutes, UnsupportedProfileError
from nuxs.inference._ep_bundle import RankBundle, load_rank_bundle
from nuxs.inference.deepep import (
    DeepEPProfile,
    to_optimized_ep_routes,
    unique_dispatch_ids,
)
from nuxs.inference.deepep._layer import layer_profile
from nuxs.inference.deepep.health import ResourceHealth


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ([], "supplied requests need"),
        (["--output-dir", "out", "--graph"], "eager, routed-only"),
        (["--output-dir", "out", "--shared"], "eager, routed-only"),
    ],
)
def test_supplied_layer_rejects_unsupported_modes_before_native_startup(tmp_path, flags, message):
    script = Path(__file__).resolve().parents[3] / "examples/inference_examples.py"
    result = subprocess.run(
        [sys.executable, str(script), "deepep", "--vllm-layer", "--input-dir", str(tmp_path), *flags],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert message in result.stderr


@pytest.mark.parametrize("fp8", [False, True])
def test_rank_bundle_enforces_cpu_tensor_abi(fp8):
    # Pin the on-disk EP8 geometry independently of the loader's shape calculations.
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    tensors = dict(
        up=torch.empty((32, 1024, 2048), dtype=dtype),
        down=torch.empty((32, 2048, 512), dtype=dtype),
        x=torch.zeros((1, 2, 2048), dtype=torch.bfloat16),
        logits=torch.zeros((1, 2, 257), dtype=torch.float32),
    )
    if fp8:
        tensors.update(up_scales=torch.ones((32, 8, 16)), down_scales=torch.ones((32, 16, 4)))
    bundle = RankBundle(8, fp8, **tensors)
    assert bundle.up is tensors["up"]
    assert bundle.x is tensors["x"]
    with pytest.raises(ValueError, match="logits must be a contiguous CPU"):
        replace(bundle, world=8, fp8=fp8, logits=bundle.logits.to("meta"))
    if fp8:
        with pytest.raises(ValueError, match="block scales must be positive and finite"):
            replace(bundle, world=8, fp8=fp8, up_scales=torch.zeros_like(tensors["up_scales"]))


def test_rank_bundle_file_requires_exact_tensor_keys(tmp_path):
    # An extra key must fail schema admission before the loader inspects tensor shapes.
    path = tmp_path / "rank-0.pt"
    torch.save({key: torch.empty(0) for key in ("up", "down", "x", "logits", "unexpected")}, path)
    with pytest.raises(ValueError, match="Expected exactly these tensors"):
        load_rank_bundle(path, 2, fp8=False)


def test_null_lowering_zero_real_and_original_combine_multiplicity():
    # Send expert 2 once but count both weights in combine; zero weight alone doesn't mean null.
    ids = torch.tensor([[2, 2, 1, 256, 257, 258, 0, 255]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.25, 0.0, 0.8, 0.9, 1.0, 0.0, 0.5]], dtype=torch.bfloat16)
    original = LogicalRoutes(weights, ids)
    lowered = to_optimized_ep_routes(original, num_real_experts=256)
    assert lowered.expert_ids.dtype == torch.int64
    assert lowered.weights.dtype == torch.float32
    dispatch = unique_dispatch_ids(lowered.expert_ids)
    assert dispatch.tolist() == [[2, -1, 1, -1, -1, -1, 0, 255]]
    assert lowered.expert_ids.tolist() == [[2, 2, 1, -1, -1, -1, 0, 255]]
    assert lowered.weights.tolist()[0][2] == 0.0
    assert torch.equal(ids, original.expert_ids)
    assert torch.equal(weights, original.weights)
    expert_values = torch.arange(256, dtype=torch.float32)
    native_results = {int(e): expert_values[e] for e in dispatch[0] if e >= 0}
    combined = sum(
        native_results[int(e)] * w for e, w in zip(lowered.expert_ids[0], lowered.weights[0], strict=True) if e >= 0
    )
    torch.testing.assert_close(combined, torch.tensor(128.5))


@given(st.lists(st.lists(st.integers(-1, 15), min_size=8, max_size=8), max_size=16))
def test_dispatch_dedup_conserves_unique_token_expert_pairs(rows):
    ids = torch.tensor(rows, dtype=torch.int64).reshape(-1, 8)
    before = ids.clone()
    out = unique_dispatch_ids(ids)
    # A serial first-occurrence oracle doesn't share the vectorized pairwise comparison.
    for source, sent in zip(rows, out.tolist(), strict=True):
        seen = set()
        expected = []
        for expert in source:
            expected.append(-1 if expert in seen else expert)
            seen.add(expert)
        assert sent == expected
        assert {e for e in sent if e >= 0} == {e for e in source if e >= 0}
    assert torch.equal(ids, before)


def test_shifted_alias_is_rejected_and_strides_supported():
    # Shifted views have different data pointers but a write would still corrupt combine.
    backing = torch.arange(17, dtype=torch.int64)
    with pytest.raises(ValueError, match="dispatch output must not alias original combine IDs"):
        unique_dispatch_ids(backing[:16].view(2, 8), out=backing[1:].view(2, 8))
    ids = torch.tensor([[2, 2], [1, 1], [0, 0], [-1, -1]]).T
    assert not ids.is_contiguous()
    assert unique_dispatch_ids(ids).tolist() == [[2, 1, 0, -1], [2, 1, 0, -1]]
    out = torch.empty_like(ids)
    assert unique_dispatch_ids(ids, out=out) is out
    assert torch.equal(out, ids)


def test_empty_dispatch_still_checks_supplied_output():
    # A bad reusable buffer should fail at admission even on an idle rank.
    ids = torch.empty((0, 8), dtype=torch.int64)
    for out in (ids.T, ids.int(), ids.to("meta")):
        with pytest.raises(ValueError, match="dispatch output must match"):
            unique_dispatch_ids(ids, out=out)


@pytest.mark.parametrize(
    "change",
    [
        dict(ep_size=4),
        dict(tp_size=2),
        dict(dp_size=1),
        dict(nodes=2),
        dict(num_experts=128),
        dict(top_k=4),
        dict(dtype=torch.float16),
        dict(quantization="ue8m0"),
        dict(activation="silu"),
        dict(ue8m0=True),
        dict(dbo=True),
        dict(eplb=True),
        dict(worker_backend="ray"),
        dict(graph_mode="FULL"),
    ],
)
def test_unsupported_profiles_fail_before_native_import(change):
    # Change one axis at a time so another invalid field can't mask a missing guard.
    with pytest.raises(UnsupportedProfileError):
        replace(DeepEPProfile(2), **change).validate()


@pytest.mark.parametrize("ep", [2, 8])
@pytest.mark.parametrize("quant", ["bf16", "e4m3_block128"])
@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
def test_admitted_profiles(ep, quant, activation):
    # The activation is independent of topology and weight precision.
    DeepEPProfile(ep, quantization=quant, graph_mode="FULL_DECODE_ONLY", activation=activation).validate()


@pytest.mark.parametrize(
    ("requested", "tp", "dp", "ep"),
    [(2, 1, 8, 8), (8, 1, 2, 2), (2, 2, 2, 2), (2, 1, 8, 2), (2, 1, 2, 8)],
)
def test_loaded_parallelism_must_match_the_request(requested, tp, dp, ep):
    with pytest.raises(UnsupportedProfileError, match="TP/DP/EP"):
        DeepEPProfile(requested).validate_loaded_parallelism(tp=tp, dp=dp, ep=ep)


def test_layer_profile_keeps_the_requested_activation(monkeypatch):
    # The standalone runner builds its profile from torchrun's per-process environment.
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert layer_profile(fp8=False, graph=False).activation == "swiglu"
    assert layer_profile(fp8=True, graph=True, activation="geglu").activation == "geglu"
    with pytest.raises(UnsupportedProfileError, match="activation"):
        layer_profile(fp8=False, graph=False, activation="silu")


def test_shared_workspace_poison_and_live_borrow_exclude_reentry():
    # Distinct workspaces can replay graphs that borrow the same cached DeepEP buffer.
    buffer = ResourceHealth()
    first = ResourceHealth(buffer_dependencies=[buffer])
    second = ResourceHealth(buffer_dependencies=[buffer])
    token = object()
    buffer.active_token = token
    with pytest.raises(RuntimeError):
        second.require_healthy()
    buffer.active_token = None
    first.require_healthy()
    buffer.mark_unhealthy("partial receive")
    buffer.mark_unhealthy("later unrelated failure")
    assert buffer.poisoned_reason == "partial receive"
    for owner in (buffer, first, second):
        with pytest.raises(RuntimeError):
            owner.require_healthy()
    assert buffer.active_token is None  # Poison, not just ownership, forbids reuse.


def test_unknown_partial_failure_keeps_borrow_and_first_reason():
    # A failed send may already be enqueued; releasing its storage would allow a racing writer.
    owner = ResourceHealth(active_token=object())
    token = owner.active_token
    owner.mark_unhealthy("unknown native SEND completion")
    with pytest.raises(RuntimeError):
        owner.require_healthy()
    assert owner.active_token is token
