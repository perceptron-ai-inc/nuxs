"""CPU tensor/property/lifetime coverage; does not qualify a native backend."""

import gc
import hashlib
import json
import weakref
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given
from hypothesis import strategies as st

from nuxs.contract import (
    GATED_ACTIVATIONS,
    BackendUnavailableError,
    ExecutionRoutes,
    LogicalRoutes,
    NullExpertConfig,
    UnsupportedProfileError,
)
from nuxs.inference.local import validate_local_profile
from nuxs.inference.megamoe import (
    DEEPGEMM_COMMIT,
    TP8_35B,
    TP8_397B,
    MegaMoESpec,
    MegaMoETopology,
    NaturalWeights,
    RowLimit,
    SharedLayout,
    TPRowPlan,
    WorkspaceLifetime,
    route_values_valid,
    stage_owned_rows,
)
from nuxs.inference.megamoe._weights import quantize_block128
from nuxs.inference.megamoe.fixtures import shared_weights
from nuxs.inference.megamoe.runtime import deepgemm_source_identity


@given(tokens=st.integers(0, 32768), ranks=st.sampled_from((2, 8)))
def test_contiguous_rows_have_one_owner_and_restore_original_order(tokens, ranks):
    # A fixed-width all-gather must reconstruct token order even when some ranks own no rows.
    plans = [TPRowPlan(tokens, rank, ranks) for rank in range(ranks)]
    assert len({p.rows_per_rank for p in plans}) == 1
    assert sum(p.valid_rows for p in plans) == tokens
    assert [i for p in plans for i in range(p.start, p.stop)] == list(range(tokens))
    assert all(0 <= p.valid_rows <= p.rows_per_rank for p in plans)
    assert plans[0].rows_per_rank >= 1


@given(tokens=st.integers(0, 73), ranks=st.sampled_from((2, 8)), lowered=st.booleans())
def test_staging_never_routes_padding_and_keeps_zero_score_real_rows(tokens, ranks, lowered):
    hidden = torch.arange(tokens * 4, dtype=torch.float32).reshape(tokens, 4).to(torch.bfloat16)
    ids = torch.arange(tokens * 3).reshape(tokens, 3) % 16
    scores = torch.ones((tokens, 3), dtype=torch.float32)
    # Only the ID marks padding. A real expert can receive a zero score.
    scores[:, 0] = 0
    route_type, pad_id = (ExecutionRoutes, -1) if lowered else (LogicalRoutes, 16)
    routes = route_type(scores, ids)
    staged, staged_ids, staged_scores = [], [], []
    for rank in range(ranks):
        plan = TPRowPlan(tokens, rank, ranks)
        x, r = stage_owned_rows(hidden, routes, plan, num_experts=16)
        assert isinstance(r, route_type)
        assert torch.equal(r.expert_ids[: plan.valid_rows], ids[plan.start : plan.stop])
        assert torch.count_nonzero(r.expert_ids[plan.valid_rows :] != pad_id) == 0
        assert torch.count_nonzero(r.weights[plan.valid_rows :]) == 0
        assert torch.count_nonzero(x[plan.valid_rows :]) == 0
        staged.append(x)
        staged_ids.append(r.expert_ids)
        staged_scores.append(r.weights)
    assert torch.equal(torch.cat(staged)[:tokens], hidden)
    assert torch.equal(torch.cat(staged_ids)[:tokens], ids)
    assert torch.equal(torch.cat(staged_scores)[:tokens], scores)


@pytest.mark.parametrize("tokens", [0, 1, 3, 4])
@pytest.mark.parametrize(("route_type", "pad_id"), [(LogicalRoutes, 4), (ExecutionRoutes, -1)])
def test_preallocated_staging_overwrites_live_rows_and_padding(tokens, route_type, pad_id):
    x = torch.arange(tokens * 5, dtype=torch.bfloat16).reshape(tokens, 5)
    routes = route_type(torch.ones(tokens, 1), torch.arange(tokens, dtype=torch.int32).reshape(tokens, 1))
    plan = TPRowPlan(tokens, 1)
    rows = plan.rows_per_rank
    output = (
        torch.full((rows, 5), float("nan"), dtype=torch.bfloat16),
        torch.full((rows, 1), 999),
        torch.full((rows, 1), float("nan")),
    )
    staged, selected = stage_owned_rows(x, routes, plan, num_experts=4, out=output)
    assert staged.data_ptr() == output[0].data_ptr()
    assert selected.expert_ids.data_ptr() == output[1].data_ptr()
    assert selected.weights.data_ptr() == output[2].data_ptr()
    live = plan.valid_rows
    assert torch.equal(staged[:live], x[plan.start : plan.stop])
    assert torch.equal(selected.expert_ids[:live], routes.expert_ids[plan.start : plan.stop])
    assert torch.all(selected.weights[:live] == 1)
    assert torch.all(staged[live:] == 0)
    assert torch.all(selected.expert_ids[live:] == pad_id)
    assert torch.all(selected.weights[live:] == 0)


@pytest.mark.parametrize("expanded", [0, 1, 2], ids=["hidden", "ids", "scores"])
def test_staging_rejects_shared_live_and_padding_rows_before_writing(expanded):
    x = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
    routes = ExecutionRoutes(torch.ones(3, 1), torch.arange(3).reshape(3, 1))
    out = [x.new_full((2, 2), 7), torch.full((2, 1), 9), torch.full((2, 1), 10.0)]
    # An expanded row aliases the live row: zeroing padding would erase the input we just staged.
    out[expanded] = out[expanded][:1].expand_as(out[expanded])
    before = [tensor.clone() for tensor in out]
    with pytest.raises(ValueError, match="contiguous"):
        stage_owned_rows(x, routes, TPRowPlan(3, 1), num_experts=4, out=tuple(out))
    for tensor, previous in zip(out, before, strict=True):
        assert torch.equal(tensor, previous)


def test_staging_accepts_disjoint_views_into_one_allocation():
    # Allocators can carve unrelated inputs and outputs from the same backing buffer.
    bank = torch.tensor([3.0, -1.0, 4.0, 7.0, 8.0])
    x = bank[:3:2].view(1, 2)
    out = (bank[3:].view(1, 2), torch.empty((1, 1), dtype=torch.int32), torch.empty((1, 1)))
    routes = LogicalRoutes(torch.tensor([[0.5]]), torch.tensor([[0]], dtype=torch.int32))
    stage_owned_rows(x, routes, TPRowPlan(1, 0), num_experts=2, out=out)
    assert bank.tolist() == [3.0, -1.0, 4.0, 3.0, 4.0]
    assert out[1].item() == 0
    assert out[2].item() == 0.5


@pytest.mark.parametrize("alias", ["input", "view", "strided", "buffer", "outputs"])
def test_staging_rejects_aliases_without_writing(alias):
    x = torch.tensor([[3.0, 4.0]])
    routes = LogicalRoutes(torch.tensor([[0.5]]), torch.tensor([[0]], dtype=torch.int32))
    owned = torch.full((1, 2), 7.0)
    ids = torch.full((1, 1), 9, dtype=torch.int32)
    scores = torch.full((1, 1), 10.0)
    match alias:
        case "input":
            owned = x
        case "view":
            bank = torch.tensor([3.0, 4.0, 5.0])
            x, owned = bank[:2].view(1, 2), bank[1:].view(1, 2)
        case "strided":
            bank = torch.tensor([3.0, -1.0, 4.0, 5.0])
            x, owned = bank[:3:2].view(1, 2), bank[2:].view(1, 2)
        case "buffer":
            # Separate storage objects can still point at overlapping bytes.
            bank = bytearray(range(12))
            x = torch.frombuffer(bank, dtype=torch.float32, count=2).view(1, 2)
            owned = torch.frombuffer(bank, dtype=torch.float32, count=2, offset=4).view(1, 2)
        case "outputs":
            scores = ids.view(torch.float32)
    tensors = x, routes.expert_ids, routes.weights, owned, ids, scores
    before = [t.clone() for t in tensors]
    with pytest.raises(ValueError, match="byte spans must not overlap"):
        stage_owned_rows(x, routes, TPRowPlan(1, 0), num_experts=2, out=(owned, ids, scores))
    for tensor, previous in zip(tensors, before, strict=True):
        torch.testing.assert_close(tensor, previous, rtol=0, atol=0)


@given(e=st.integers(1, 12), k=st.integers(1, 12))
def test_distinct_real_ids_are_required_independent_of_score(e, k):
    ids = torch.arange(k).remainder(e).reshape(1, k)
    routes = LogicalRoutes(torch.zeros((1, k)), ids)
    assert bool(route_values_valid(routes, e, 1)) == (k <= e)
    # Repeated nulls are legal, but the logical and execution sentinels aren't interchangeable.
    nulls = LogicalRoutes(torch.zeros((1, k)), torch.full((1, k), e))
    assert bool(route_values_valid(nulls, e, 1))
    assert not bool(route_values_valid(ExecutionRoutes(nulls.weights, nulls.expert_ids), e, 1))
    lowered = ExecutionRoutes(torch.zeros((1, k)), torch.full((1, k), -1))
    assert bool(route_values_valid(lowered, e, 1))
    assert not bool(route_values_valid(LogicalRoutes(lowered.weights, lowered.expert_ids), e, 1))


@pytest.mark.parametrize(
    ("ids", "scores"),
    [
        ([[0, 0]], [[0.0, 1.0]]),
        ([[0, -2]], [[1.0, 0.0]]),
        ([[0, 9]], [[1.0, 1.0]]),
        ([[0, 9]], [[1.0, 0.0]]),
        ([[0, 1]], [[float("nan"), 1.0]]),
        ([[0, 1]], [[float("inf"), 0.0]]),
    ],
)
def test_route_validation_rejects_duplicate_and_malformed_input(ids, scores):
    # A zero score can't make an out-of-range ID safe to dispatch.
    assert not bool(route_values_valid(LogicalRoutes(torch.tensor(scores), torch.tensor(ids)), 4, 2))


@pytest.mark.parametrize(
    "change",
    [
        dict(ep_size=4),
        dict(num_experts=7, ep_size=2),
        dict(top_k=33),
        dict(hidden_size=128),
        dict(intermediate_size=64),
        dict(max_tokens_per_rank=0),
        dict(ep_size=True),
    ],
)
def test_geometry_rejects_unsupported_profiles(change):
    # Reject one invalid field at a time, including bools masquerading as integer dimensions.
    with pytest.raises(UnsupportedProfileError):
        replace(MegaMoESpec(8, 4, 256, 128, 129, 2), **change)


def test_capacity_and_configuration_are_not_live_route_counts():
    spec = MegaMoESpec(8, 4, 256, 128, 129, 2)
    # Rounding the workspace up to a tile must not change expert ownership or the selected K.
    assert spec.token_capacity == 256
    assert list(spec.expert_ids(1)) == [4, 5, 6, 7]
    spec.validate_config(NullExpertConfig(8, 8, 4))
    with pytest.raises(UnsupportedProfileError):
        spec.validate_config(NullExpertConfig(8, 8, 3))


def test_generic_ep8_does_not_imply_tp8():
    # Eight independent sources need no TP profile; splitting one source across eight ranks does.
    MegaMoETopology(1, 8, 8)
    MegaMoETopology(2, 1, 2)
    with pytest.raises(UnsupportedProfileError):
        MegaMoETopology(8, 1, 8)
    for profile in (TP8_35B, TP8_397B):
        topology = MegaMoETopology(8, 1, 8, profile)
        spec = profile.spec(16384)
        topology.validate_spec(spec, 16384)
        assert spec.max_tokens_per_rank == 2048
        assert profile.spec(32768, RowLimit.BENCHMARK_32K).max_tokens_per_rank == 4096
        with pytest.raises(UnsupportedProfileError):
            profile.spec(32768)
        with pytest.raises(UnsupportedProfileError):
            replace(profile, num_layers=1)
        with pytest.raises(UnsupportedProfileError):
            topology.validate_spec(replace(spec, hidden_size=256), 16384)
        with pytest.raises(UnsupportedProfileError):
            replace(profile, num_layers=float(profile.num_layers))
        config = NullExpertConfig(
            profile.num_experts, profile.num_experts, profile.top_k, shared_expert_mode="sigmoid_gated_additive"
        )
        profile.validate_config(config)
        for change in (
            dict(num_null_slots=1),
            dict(route_scale=2.0),
            dict(score_function="sigmoid"),
            dict(uses_expert_bias=True),
            dict(shared_expert_mode="ungated_additive"),
        ):
            with pytest.raises(UnsupportedProfileError):
                profile.validate_config(replace(config, **change))


def test_natural_weight_contract_and_consumed_ownership():
    spec = MegaMoESpec(2, 1, 256, 128, 1, 2)
    up = torch.zeros((1, 256, 256), dtype=torch.float8_e4m3fn)
    weights = NaturalWeights(
        up, torch.ones(1, 2, 2), torch.zeros((1, 256, 128), dtype=torch.float8_e4m3fn), torch.ones(1, 2, 1)
    )
    weights.pairs(spec)
    original = weights.retire()
    assert weights.gate_up is None
    assert weights.down is None
    assert original() is up
    # Retirement transfers ownership; the source wrapper must not pin the original bank.
    del up
    gc.collect()
    assert original() is None
    with pytest.raises(RuntimeError):
        weights.pairs(spec)
    with pytest.raises(RuntimeError):
        weights.retire()


@pytest.mark.parametrize("defect", ["none", "bank_axes", "scale_axes", "scale_dtype", "scale_device"])
def test_local_and_megamoe_admit_same_natural_fp8_layout(defect):
    spec = MegaMoESpec(4, 1, 512, 128, 1, 2)
    config = NullExpertConfig(2, 2, 1)
    up = torch.empty((2, 256, 512), dtype=torch.float8_e4m3fn, device="meta")
    down = torch.empty((2, 512, 128), dtype=torch.float8_e4m3fn, device="meta")
    up_scales = torch.empty((2, 2, 4), device="meta", dtype=torch.float32)
    down_scales = torch.empty((2, 4, 1), device="meta", dtype=torch.float32)
    # Keep transposed tensors contiguous so a stride check can't mask a layout mismatch.
    if defect == "bank_axes":
        down = down.transpose(1, 2).contiguous()
    elif defect == "scale_axes":
        up_scales = up_scales.transpose(1, 2).contiguous()
    elif defect == "scale_dtype":
        down_scales = down_scales.bfloat16()
    elif defect == "scale_device":
        up_scales = torch.ones(up_scales.shape)

    def local():
        return validate_local_profile(config, up, down, num_tokens=1, up_scales=up_scales, down_scales=down_scales)

    weights = NaturalWeights(up, up_scales, down, down_scales)
    if defect == "none":
        assert local()["fp8"]
        (actual_up, actual_scales), _ = weights.pairs(spec)
        assert actual_up is up
        assert actual_scales is up_scales
    else:
        with pytest.raises(UnsupportedProfileError):
            local()
        with pytest.raises(UnsupportedProfileError):
            weights.pairs(spec)


def test_block128_scale_is_physical_not_reciprocal_or_packed():
    weight = torch.zeros((1, 256, 128), dtype=torch.bfloat16)
    # Saturate both blocks at the E4M3 maximum with different physical scales.
    weight[:, :128] = 448
    weight[:, 128:] = 224
    q, scale = quantize_block128(weight)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32
    torch.testing.assert_close(scale, torch.tensor([[[1.0], [0.5]]]), rtol=0, atol=0)
    assert torch.all(q.float() == 448)
    zero, zs = quantize_block128(torch.zeros_like(weight))
    assert torch.count_nonzero(zero.float()) == 0
    torch.testing.assert_close(zs, torch.full_like(zs, 1e-4 / 448), rtol=0, atol=0)


@pytest.mark.parametrize("gated", [False, True])
def test_shared_bf16_rounding_and_gate(gated):
    shared = shared_weights(
        8, 16, tp_size=1, rank=0, layout=SharedLayout.REPLICATED, gated=gated, seed=42, device=torch.device("cpu")
    )
    mode = "sigmoid_gated_additive" if gated else "ungated_additive"
    shared.validate(8, 16, torch.device("cpu"), mode)
    x = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8) / 8
    # Round SiLU and its product separately in BF16; an FP32 fused expression can obscure a mismatch.
    gate, up = F.linear(x, shared.gate_up).chunk(2, -1)
    expected = F.linear(F.silu(gate) * up, shared.down)
    if gated:
        expected = expected * torch.sigmoid(F.linear(x, shared.gate))
    torch.testing.assert_close(shared.forward(x), expected, rtol=0, atol=0)
    assert expected.dtype == torch.bfloat16


def test_shared_shards_preserve_matching_gate_up_columns_and_replicated_gate():
    full = shared_weights(
        8, 16, tp_size=2, rank=0, layout=SharedLayout.REPLICATED, gated=True, seed=42, device=torch.device("cpu")
    )
    shards = [
        shared_weights(
            8, 16, tp_size=2, rank=r, layout=SharedLayout.TP_SHARDED, gated=True, seed=42, device=torch.device("cpu")
        )
        for r in range(2)
    ]
    # Reassemble gate and value halves independently to catch a shard that paired the wrong columns.
    assert torch.equal(torch.cat([s.gate_up[:8] for s in shards]), full.gate_up[:16])
    assert torch.equal(torch.cat([s.gate_up[8:] for s in shards]), full.gate_up[16:])
    assert torch.equal(torch.cat([s.down for s in shards], dim=1), full.down)
    assert all(torch.equal(s.gate, full.gate) for s in shards)


def test_workspace_requires_serial_owner_graph_clear_and_layer_close():
    state = WorkspaceLifetime()
    layer1, layer2, graph = object(), object(), object()
    state.attach_layer(layer1)
    state.attach_layer(layer2)
    state.acquire(layer1)
    with pytest.raises(RuntimeError):
        state.acquire(layer2)
    with pytest.raises(RuntimeError):
        state.release(layer2)
    with pytest.raises(RuntimeError):
        state.begin_close()
    state.release(layer1)
    hidden = torch.ones(1, 4)
    routes = ExecutionRoutes(torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32))
    inputs = [weakref.ref(tensor) for tensor in (hidden, routes.weights, routes.expert_ids)]
    # Captured pointers must outlive the caller's references, but not the graph itself.
    state.retain_graph(graph, hidden, routes)
    del hidden, routes
    gc.collect()
    assert all(ref() is not None for ref in inputs)
    with pytest.raises(RuntimeError):
        state.detach_layer(layer1)
    with pytest.raises(RuntimeError):
        state.begin_close()
    state.acquire(graph)
    with pytest.raises(RuntimeError):
        state.release_graph(graph)
    state.release(graph)
    state.release_graph(graph)
    gc.collect()
    assert all(ref() is None for ref in inputs)
    state.detach_layer(layer1)
    state.detach_layer(layer2)
    assert state.begin_close()
    state.finish_close()
    assert not state.begin_close()
    with pytest.raises(RuntimeError):
        state.acquire(layer1)


@given(steps=st.lists(st.booleans(), max_size=100))
def test_repeated_lifecycle_and_poison_never_reopen(steps):
    for poison in steps:
        state = WorkspaceLifetime()
        owner = object()
        state.acquire(owner)
        if poison:
            # A failed collective leaves ownership uncertain, even after the current lease ends.
            state.poison()
        state.release(owner)
        if poison:
            with pytest.raises(RuntimeError):
                state.acquire(owner)
            with pytest.raises(RuntimeError):
                state.begin_close()
            with pytest.raises(RuntimeError):
                state.attach_layer(owner)
            assert state.state == "poisoned"
        else:
            state.begin_close()
            state.finish_close()
            assert state.state == "closed"


@pytest.mark.parametrize("changed", ["commit", "torch", "cuda", "extension", "header", "sm90_header_sha256"])
def test_deepgemm_wheel_admission_requires_matching_receipt(tmp_path, monkeypatch, changed):
    package = tmp_path / "nuxs_kernels/deep_gemm"
    header = package / "include/deep_gemm/impls/sm90_fp8_mega_moe.cuh"
    header.parent.mkdir(parents=True)
    header.write_bytes(b"pinned header")
    extension = package / "_C.cpython-312-x86_64-linux-gnu.so"
    extension.write_bytes(b"qualified extension")
    dist = tmp_path / "nuxs_kernels-0.1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: nuxs-kernels\nVersion: 0.1.0\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    digest = hashlib.sha256(header.read_bytes()).hexdigest()
    monkeypatch.setattr("nuxs.inference.megamoe.runtime.GATED_SM90_HEADER_SHA256", digest)
    receipt = {
        "commit": DEEPGEMM_COMMIT,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "sm90_header_sha256": digest,
    }
    path = package / "_null_expert_build.json"
    path.write_text(json.dumps(receipt))
    identity = deepgemm_source_identity()
    assert identity["install"] == "wheel"
    assert identity["activations"] == GATED_ACTIVATIONS
    # Change one artifact or receipt field after a successful check to expose stale admission decisions.
    if changed in {"commit", "torch", "cuda", "sm90_header_sha256"}:
        path.write_text(json.dumps(receipt | {changed: "different"}))
    else:
        (extension if changed == "extension" else header).write_bytes(b"changed")
    with pytest.raises(BackendUnavailableError, match="requires the pinned DeepGEMM build"):
        deepgemm_source_identity()
