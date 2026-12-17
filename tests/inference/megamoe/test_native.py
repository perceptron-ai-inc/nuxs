"""Real native lanes. Explicit opt-in turns missing prerequisites into failures.

Run with torchrun on an existing allocation; never replace execution with mocks.
Synthetic 5% layer gates do not supersede the historical A1 strict-1% failure.
"""

import hashlib
import json
import os
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from bench_gates import exact_gate, fp8_gate

from nuxs.contract import GATED_ACTIVATIONS, GatedActivation, LogicalRoutes, NullExpertConfig
from nuxs.inference.megamoe import (
    TP8_35B,
    TP8_397B,
    MegaMoESpec,
    MegaMoETopology,
    NaturalWeights,
    SharedLayout,
)
from nuxs.inference.megamoe.fixtures import natural_weights, shared_weights
from nuxs.inference.megamoe.runtime import MegaMoEExecutor, MegaMoEGraph, MegaMoELayer, MegaMoEWorkspace
from nuxs.reference import gated_activation
from nuxs.tolerance import compare_bf16

pytestmark = [pytest.mark.cuda, pytest.mark.distributed]
SEED = 42


@pytest.fixture(scope="module")
def native_groups():
    if os.environ.get("NULL_EXPERT_MEGAMOE_NATIVE") != "1":
        pytest.skip("native qualification not selected; this is not a native pass")
    assert torch.cuda.is_available(), "BLOCKED: requires SM90 CUDA hardware"
    assert int(os.environ.get("WORLD_SIZE", "0")) in (1, 2, 8), "BLOCKED: launch with torchrun EP1/2/8"
    assert not dist.is_initialized(), "tests own groups; do not inject a serving runtime"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) == (9, 0), "BLOCKED: requires SM90 (9.0)"
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=device)
    group = dist.group.WORLD
    control = dist.new_group(ranks=list(range(dist.get_world_size())), backend="gloo", timeout=timedelta(minutes=10))
    stream = torch.cuda.Stream(device=device)
    yield group, control, stream
    torch.cuda.synchronize()
    dist.destroy_process_group(control)
    dist.destroy_process_group(group)


@pytest.fixture(params=(SEED, 2026, 55555))
def input_seed(request):
    """Predeclared local generators; do not select seeds by qualification outcome."""
    return request.param


def _input(rows, hidden, seed, rank, record_property):
    generator = torch.Generator(device="cuda").manual_seed(seed + rank)
    value = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16, generator=generator)
    digest = hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    record_property("input", json.dumps({"seed": seed + rank, "shape": list(value.shape), "sha256": digest}))
    return value


def _shared_seed(spec, index=0):
    # Reserve one input stream per rank, then one shared stream and one shard stream per rank per layer.
    return SEED + spec.ep_size + index * (spec.ep_size + 1)


def _routed_weights(spec, rank, device, index=0):
    # The executor consumes its source. Regenerate the identical shard for the independent oracle.
    return natural_weights(spec, seed=_shared_seed(spec, index) + 1 + rank, device=device)


def _dequant(weight, scale):
    e, n, k = weight.shape
    return (weight.float().reshape(e, n // 128, 128, k // 128, 128) * scale[:, :, None, :, None]).reshape(e, n, k)


def _component_reference(
    weights: NaturalWeights,
    spec: MegaMoESpec,
    x: torch.Tensor,
    routes: LogicalRoutes,
    group: dist.ProcessGroup,
    *,
    replicated: bool = False,
    activation: GatedActivation = "swiglu",
) -> torch.Tensor:
    """Independent FP32 arithmetic with native FP8/BF16 storage boundaries.

    This is a test oracle, never a runtime backend. Scores multiply the gated output before
    the native per-64 activation quantization, not after the second projection.
    """
    # vLLM loads native CUDA operators; only import it after the fixture selects this rank's device.
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    rank, world = group.rank(), group.size()
    if x.shape[0]:
        xq, scale = per_token_group_quant_fp8(
            x,
            group_size=128,
            eps=1e-4,
            dtype=torch.float8_e4m3fn,
            column_major_scales=False,
            tma_aligned_scales=False,
            use_ue8m0=False,
        )
        dequant_x = (xq.float().reshape(x.shape[0], spec.hidden_size // 128, 128) * scale[:, :, None]).reshape_as(x)
    else:
        dequant_x = x.float()
    if replicated:
        all_x, all_ids, all_scores = dequant_x, routes.expert_ids, routes.weights
        counts = [x.shape[0]]
    else:
        # Independent sources may have unequal row counts, including zero. Gather padding, then strip it.
        count = torch.tensor([x.shape[0]], device=x.device, dtype=torch.int64)
        gathered_counts = [torch.empty_like(count) for _ in range(world)]
        dist.all_gather(gathered_counts, count, group=group)
        counts = [int(item.item()) for item in gathered_counts]
        capacity = max(1, *counts)
        all_values = []
        for value, fill in ((dequant_x, 0), (routes.expert_ids, -1), (routes.weights, 0)):
            padded = value.new_full((capacity, value.shape[1]), fill)
            padded[: value.shape[0]].copy_(value)
            gathered = [torch.empty_like(padded) for _ in range(world)]
            dist.all_gather(gathered, padded, group=group)
            all_values.append(torch.cat([item[:count] for item, count in zip(gathered, counts, strict=True)]))
        all_x, all_ids, all_scores = all_values
    up_pair, down_pair = weights.pairs(spec)
    up, down = _dequant(*up_pair), _dequant(*down_pair)
    contribution = torch.zeros((all_x.shape[0], spec.top_k, spec.hidden_size), device=x.device, dtype=torch.float32)
    for local, global_id in enumerate(spec.expert_ids(rank)):
        for slot in range(spec.top_k):
            selected = all_ids[:, slot] == global_id
            if not bool(selected.any()):
                continue
            gate, value = F.linear(all_x[selected], up[local]).chunk(2, -1)
            weighted = gated_activation(gate, value, activation) * all_scores[selected, slot, None]
            blocks = weighted.reshape(-1, spec.intermediate_size // 64, 64)
            # Match SM90's integer exponent construction, including amax=0:
            # fast_pow2(-127) is the zero bit pattern, not a subnormal 2**-127.
            scaled = blocks.abs().amax(dim=-1) * (1.0 / 448.0)
            bits = scaled.contiguous().view(torch.int32)
            exponent = (bits >> 23) - 127 + ((bits & ((1 << 23) - 1)) != 0).to(torch.int32)
            sf = ((exponent + 127) << 23).view(torch.float32)
            inverse = ((127 - exponent) << 23).view(torch.float32)
            q = (blocks * inverse[:, :, None]).to(torch.float8_e4m3fn).float()
            second = (q * sf[:, :, None]).reshape(-1, spec.intermediate_size)
            contribution[selected, slot] = F.linear(second, down[local]).to(torch.bfloat16).float()
    dist.all_reduce(contribution, group=group)
    output = contribution.to(torch.bfloat16).sum(dim=1).to(torch.bfloat16)
    if replicated:
        return output
    start = sum(counts[:rank])
    return output[start : start + counts[rank]]


def _assert_layer_gate(actual, expected, control):
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    result = fp8_gate(actual, expected).record()
    results = [None] * control.size()
    dist.all_gather_object(results, result, group=control)
    assert all(item["passed"] for item in results), f"synthetic FP8 layer gate failed: {results}"


def _assert_bf16_gate(actual, expected, control):
    error = None
    try:
        result = compare_bf16(actual, expected)
        assert result.passed, result
    except (AssertionError, ValueError) as failure:
        error = str(failure)
    errors = [None] * control.size()
    dist.all_gather_object(errors, error, group=control)
    assert not any(item is not None for item in errors), f"BF16 shared-only gate failed: {errors}"


def _routes(spec, tokens, rank, mode="active"):
    ids = (
        torch.arange(tokens, device="cuda")[:, None] * 7
        + torch.arange(spec.top_k, device="cuda")[None, :]
        + rank * spec.local_experts
    ) % spec.num_experts
    scores = torch.full((tokens, spec.top_k), 1.0 / spec.top_k, device="cuda", dtype=torch.float32)
    if mode == "mixed":
        ids[:, -1] = spec.num_experts
        scores[:, -1] = 0
        scores[:, 0] = 0  # A score-zero real ID must remain present at dispatch.
    elif mode == "all_null":
        ids.fill_(spec.num_experts)
        scores.zero_()
    return LogicalRoutes(scores, ids)


@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
def test_routed_gate_before_fp8_quantization(native_groups, activation, record_property):
    group, control, stream = native_groups
    spec = MegaMoESpec(8 * group.size(), 4, 256, 128, 128, group.size())
    config = NullExpertConfig(spec.num_experts, 8, spec.top_k, activation=activation)
    with torch.cuda.stream(stream), torch.no_grad(), ExitStack() as resources:
        workspace = MegaMoEWorkspace(spec, group, control_group=control)
        resources.callback(workspace.close)
        source = _routed_weights(spec, group.rank(), workspace.device)
        cases = []
        # The pinned generic heuristic selects swap-AB at T*K/local_experts <= 16.
        for tokens in (17, 128):
            x = _input(tokens, spec.hidden_size, SEED, group.rank(), record_property)
            routes = _routes(spec, tokens, group.rank(), "mixed")
            # Even the activation variants with a value offset must leave an all-null row exactly zero.
            routes.expert_ids[0].fill_(spec.num_experts)
            routes.weights[0].zero_()
            expected = _component_reference(source, spec, x, routes, group, activation=activation)
            cases.append((x, routes, expected))
        executor = MegaMoEExecutor(workspace, source, config)
        resources.callback(executor.close)
        executor.require_source_retired()
        for x, routes, expected in cases:
            actual = executor.forward(x, routes)
            _assert_layer_gate(actual, expected, control)
            assert torch.count_nonzero(actual[0]) == 0


@pytest.mark.parametrize("tokens", [0, 17, 128])
def test_generic_native_forward_empty_source_and_poisoned_capacity(native_groups, tokens, input_seed, record_property):
    group, control, stream = native_groups
    spec = MegaMoESpec(8 * group.size(), 4, 256, 128, 128, group.size())
    config = NullExpertConfig(spec.num_experts, 8, spec.top_k)
    with torch.cuda.stream(stream), torch.no_grad(), ExitStack() as resources:
        workspace = MegaMoEWorkspace(spec, group, control_group=control)
        resources.callback(workspace.close)
        # Exercise both an actual empty source and nonempty all-null source rows.
        local_tokens = 0 if group.rank() == 0 and group.size() > 1 and tokens == 128 else tokens
        x = _input(local_tokens, spec.hidden_size, input_seed, group.rank(), record_property)
        source = _routed_weights(spec, group.rank(), x.device)
        modes = ("active", "mixed", "all_null", "source_null", "active")
        cases = [
            _routes(
                spec,
                local_tokens,
                group.rank(),
                "all_null"
                if mode == "source_null" and group.rank() == 0
                else "active"
                if mode == "source_null"
                else mode,
            )
            for mode in modes
        ]
        expected = [_component_reference(source, spec, x, routes, group) for routes in cases]
        executor = MegaMoEExecutor(workspace, source, config)
        resources.callback(executor.close)
        executor.require_source_retired()
        for routes, reference in zip(cases, expected, strict=True):
            # An over-read beyond this rank's live prefix must not look like a valid assignment.
            workspace._buffer.x_sf[local_tokens:].fill_(float("nan"))
            workspace._buffer.topk_idx[local_tokens:].fill_(2**60)
            workspace._buffer.topk_weights[local_tokens:].fill_(float("nan"))
            actual = executor.forward(x, routes)
            _assert_layer_gate(actual, reference, control)
            if not bool((routes.expert_ids < spec.num_experts).any()):
                assert torch.count_nonzero(actual) == 0
            assert torch.equal(
                workspace._buffer.topk_idx[:local_tokens],
                torch.where(routes.expert_ids < spec.num_experts, routes.expert_ids, -1),
            )
        executor.close()
        workspace.close()
        workspace.close()
        # Resources borrow groups: user collectives still work after teardown.
        sentinel = torch.ones((), device="cuda")
        dist.all_reduce(sentinel, group=group)
        assert sentinel.item() == group.size()


def test_generic_ep_two_layer_load_and_real_cuda_graph(native_groups, input_seed, record_property):
    group, control, stream = native_groups
    spec = MegaMoESpec(8 * group.size(), 4, 256, 128, 17, group.size())
    config = NullExpertConfig(spec.num_experts, 8, 4)
    with torch.cuda.stream(stream), torch.no_grad(), ExitStack() as resources:
        workspace = MegaMoEWorkspace(spec, group, control_group=control)
        resources.callback(workspace.close)
        executors = []
        for index in range(2):
            source = _routed_weights(spec, group.rank(), workspace.device, index)
            executor = MegaMoEExecutor(workspace, source, config)
            resources.callback(executor.close)
            executor.require_source_retired()
            executors.append(executor)
        assert executors[0].workspace is executors[1].workspace
        x = _input(17, 256, input_seed, group.rank(), record_property)
        routes = _routes(spec, 17, group.rank())

        def run(hidden, selected):
            return executors[1].forward(executors[0].forward(hidden, selected), selected)

        for _ in range(3):
            run(x, routes)
        stream.synchronize()
        graph = MegaMoEGraph(workspace, run, x, routes)
        resources.callback(graph.close)
        for mode in ("all_null", "active", "mixed", "active"):
            update = _routes(spec, 17, group.rank(), mode)
            routes.expert_ids.copy_(update.expert_ids)
            routes.weights.copy_(update.weights)
            first = executors[0].forward(x, routes).clone()
            eager = executors[1].forward(first, routes).clone()
            expected = x
            for index, actual_input in enumerate((x, first)):
                source = _routed_weights(spec, group.rank(), workspace.device, index)
                # Gate each layer on its actual input; record accumulated error separately below.
                reference = _component_reference(source, spec, actual_input, routes, group)
                _assert_layer_gate((first, eager)[index], reference, control)
                expected = _component_reference(source, spec, expected, routes, group)
                source.retire()
            record_property(f"cascade-{mode}", json.dumps(fp8_gate(eager, expected).record()))
            assert exact_gate(graph.replay(), eager), "graph replay differs from identical-input eager execution"
        del x, routes
        assert exact_gate(graph.replay(), eager), "replay lost the graph's static inputs"
        graph.close()
        executors[0].close()
        with pytest.raises(RuntimeError, match="executor is closed"):
            executors[0].forward(first, update)
        # Layer construction must report even one rank's invalid executor to all peers.
        with pytest.raises(RuntimeError, match="executor is closed"):
            MegaMoELayer(executors[0] if group.rank() == 0 else executors[1])
        assert exact_gate(executors[1].forward(first, update), eager)
        executors[1].close()
        workspace.close()


@pytest.mark.parametrize("layout", list(SharedLayout))
def test_hybrid_tp2_two_layer_load_graph_replay_and_shared_reduce(native_groups, layout, input_seed, record_property):
    group, control, stream = native_groups
    if group.size() != 2:
        pytest.skip("select this dedicated hybrid lane with two ranks")
    spec = MegaMoESpec(16, 4, 256, 128, 32, 2)
    config = NullExpertConfig(16, 8, 4, shared_expert_mode="sigmoid_gated_additive")
    with torch.cuda.stream(stream), torch.no_grad(), ExitStack() as resources:
        workspace = MegaMoEWorkspace(
            spec, group, control_group=control, topology=MegaMoETopology(2, 1, 2), tp_group=group, max_model_rows=33
        )
        resources.callback(workspace.close)
        layers = []
        for index in range(2):
            source = _routed_weights(spec, group.rank(), workspace.device, index)
            executor = MegaMoEExecutor(workspace, source, config)
            resources.callback(executor.close)
            executor.require_source_retired()
            shared = shared_weights(
                256,
                128,
                tp_size=2,
                rank=group.rank(),
                layout=layout,
                gated=True,
                seed=_shared_seed(spec, index),
                device=workspace.device,
            )
            layers.append(MegaMoELayer(executor, shared=shared, shared_intermediate_size=128, shared_layout=layout))
            resources.callback(layers[-1].close)
        x = _input(33, 256, input_seed, group.rank(), record_property)
        # TP partitions one logical batch, not two independent sources. The odd tail requires padding.
        dist.broadcast(x, 0, group=group)
        routes = _routes(spec, 33, 0)

        def run(hidden, selected):
            return layers[1].forward(layers[0].forward(hidden, selected).output, selected)

        for _ in range(3):
            run(x, routes)
        stream.synchronize()
        graph = MegaMoEGraph(workspace, run, x, routes)
        resources.callback(graph.close)
        with pytest.raises(RuntimeError):
            layers[0].close()
        with pytest.raises(RuntimeError):
            workspace.close()
        for mode in ("all_null", "active", "mixed", "all_null", "active"):
            new_routes = _routes(spec, 33, 0, mode)
            routes.expert_ids.copy_(new_routes.expert_ids)
            routes.weights.copy_(new_routes.weights)
            first = layers[0].forward(x, routes).output
            eager = layers[1].forward(first, routes).output
            # Both eager outputs must survive another gather into the same workspace.
            workspace._restored.fill_(float("nan"))
            expected = x
            for index, actual_input in enumerate((x, first)):
                source = _routed_weights(spec, group.rank(), workspace.device, index)

                def reference(value, source=source, layer=layers[index]):
                    routed = _component_reference(source, spec, value, routes, group, replicated=True)
                    shared = layer.shared.forward(value)
                    # Replicated shared output is already complete; summing it would double the contribution.
                    if layout is SharedLayout.TP_SHARDED:
                        dist.all_reduce(shared, group=group)
                    return routed + shared

                _assert_layer_gate((first, eager)[index], reference(actual_input), control)
                expected = reference(expected)
                source.retire()
            record_property(f"cascade-{mode}", json.dumps(fp8_gate(eager, expected).record()))
            actual = graph.replay().output
            assert exact_gate(actual, eager), "graph replay differs from identical-input eager execution"
            if mode == "all_null":
                _assert_bf16_gate(actual, expected, control)
        graph.close()
        layers[1].close()
        # A closed layer must fail before writing into the surviving layer's staging buffer.
        workspace._rows[0].zero_()
        with pytest.raises(RuntimeError, match="executor is closed"):
            layers[1].forward(x, routes)
        assert torch.count_nonzero(workspace._rows[0]) == 0
        assert exact_gate(layers[0].forward(x, routes).output, first)
        layers[0].close()
        workspace.close()


@pytest.mark.parametrize("profile", [TP8_35B, TP8_397B], ids=["35B", "397B"])
@pytest.mark.parametrize("layout", list(SharedLayout))
def test_dedicated_whole_expert_tp8_profile(native_groups, profile, layout, input_seed, record_property):
    group, control, stream = native_groups
    selected = os.environ.get("NULL_EXPERT_MEGAMOE_TP8_PROFILE")
    if selected not in (profile.name, "both"):
        pytest.skip("dedicated TP8 profile not selected; generic EP8 is not TP8 qualification")
    assert group.size() == 8, "BLOCKED: selected whole-expert TP8 profile requires eight ranks"
    with torch.cuda.stream(stream), torch.no_grad(), ExitStack() as resources:
        # An uneven split forces the last TP ranks to participate without owning any real rows.
        max_rows = 17
        spec = profile.spec(max_rows)
        config = NullExpertConfig(
            profile.num_experts, profile.num_experts, profile.top_k, shared_expert_mode="sigmoid_gated_additive"
        )
        workspace = MegaMoEWorkspace(
            spec,
            group,
            control_group=control,
            topology=MegaMoETopology(8, 1, 8, profile),
            tp_group=group,
            max_model_rows=max_rows,
        )
        resources.callback(workspace.close)
        source = _routed_weights(spec, group.rank(), workspace.device)
        x = _input(max_rows, spec.hidden_size, input_seed, group.rank(), record_property) * 0.2
        dist.broadcast(x, 0, group=group)
        routes = _routes(spec, max_rows, 0)
        expected = _component_reference(source, spec, x, routes, group, replicated=True)
        executor = MegaMoEExecutor(workspace, source, config)
        resources.callback(executor.close)
        executor.require_source_retired()
        shared = shared_weights(
            spec.hidden_size,
            profile.shared_intermediate_size,
            tp_size=8,
            rank=group.rank(),
            layout=layout,
            gated=True,
            seed=_shared_seed(spec),
            device=workspace.device,
        )
        layer = MegaMoELayer(
            executor, shared=shared, shared_intermediate_size=profile.shared_intermediate_size, shared_layout=layout
        )
        resources.callback(layer.close)
        shared_expected = shared.forward(x)
        if layout is SharedLayout.TP_SHARDED:
            dist.all_reduce(shared_expected, group=group)
        _assert_layer_gate(layer.forward(x, routes).output, expected + shared_expected, control)
        for _ in range(3):
            layer.forward(x, routes)
        stream.synchronize()
        graph = MegaMoEGraph(workspace, layer.forward, x, routes)
        resources.callback(graph.close)
        for mode in ("all_null", "active", "all_null", "active"):
            update = _routes(spec, max_rows, 0, mode)
            routes.expert_ids.copy_(update.expert_ids)
            routes.weights.copy_(update.weights)
            eager = layer.forward(x, routes).output
            replayed = graph.replay().output
            workspace._restored.fill_(float("nan"))
            assert exact_gate(replayed, eager), "graph replay differs from identical-input eager execution"
            if mode == "all_null":
                # No routed contribution remains, so use the tighter BF16 tolerance, not the FP8 gate.
                _assert_bf16_gate(eager, shared_expected, control)
        graph.close()
        layer.close()
        workspace.close()
