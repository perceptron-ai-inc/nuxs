"""Fused training tests on SM90 with the maintained QuACK build. Missing CUDA blocks this lane, never proves it."""

import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from nuxs.contract import GATED_ACTIVATIONS, ExecutionRoutes, LogicalRoutes, NullExpertConfig
from nuxs.reference import gated_experts, route_reference
from nuxs.routing import LiveRouteMetadata
from nuxs.routing._compact import compact_routes
from nuxs.routing.auxiliary import auxiliary_losses_from_statistics
from nuxs.tolerance import compare_bf16
from nuxs.training import MoE, _projections, _router

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="BLOCKED: native CUDA qualification required"),
]


def assert_bf16_gate(actual, expected, *, gradient=False):
    result = compare_bf16(actual, expected, gradient=gradient)
    assert result.passed, result


def fixture(pattern="mixed", k=4, shared=False, scale=1.0, activation="swiglu"):
    torch.manual_seed(42)
    device = "cuda"
    e, d, f, t = 8, 128, 128, 17
    up = torch.randn(e, 2 * f, d, device=device, dtype=torch.bfloat16) * 0.02
    down = torch.randn(e, d, f, device=device, dtype=torch.bfloat16) * 0.02
    # Pin the first input coordinate to one below so these weights set the exact routing order.
    router = torch.zeros(e + 1, d, device=device, dtype=torch.bfloat16)
    router[:, 0] = torch.arange(e, -1, -1, device=device).to(torch.bfloat16) * 0.25
    if pattern == "all_null":
        router[-1, 0] = 8
    elif pattern == "singleton":
        router[:-1, 0] = -4
        router[0, 0] = 4
        router[-1, 0] = 2
    elif pattern == "mixed":
        router[-1, 0] = 1.625
    elif pattern == "ties":
        router.zero_()
    config = NullExpertConfig(
        e,
        8,
        k,
        route_scale=scale,
        shared_expert_mode="sigmoid_gated_additive" if shared else "absent",
        activation=activation,
    )
    kwargs = {}
    if shared:
        kwargs = {
            "shared_expert": nn.Linear(d, d, bias=False, device=device, dtype=torch.bfloat16),
            "shared_gate": nn.Linear(d, 1, bias=False, device=device, dtype=torch.bfloat16),
        }
    layer = MoE(config, up, down, router, **kwargs)
    ref_kwargs = {key: copy.deepcopy(value) for key, value in kwargs.items()}
    oracle = MoE(config, up.clone(), down.clone(), router.clone(), backend="reference", **ref_kwargs)
    x = torch.randn(t, d, device=device, dtype=torch.bfloat16)
    x[:, 0] = 1
    return layer, oracle, x


def assert_gradients(native, reference, x, ref_x, *, all_null=False):
    assert_bf16_gate(x.grad, ref_x.grad, gradient=True)
    for (name, p), (ref_name, q) in zip(native.named_parameters(), reference.named_parameters(), strict=True):
        assert name == ref_name
        assert p.grad is not None, name
        assert q.grad is not None, name
        assert_bf16_gate(p.grad, q.grad, gradient=True)
        if all_null and name in ("up", "down"):
            assert torch.count_nonzero(p.grad) == 0


def test_strided_topk_indices_match_stable_order_across_ties():
    from nuxs.training._topk import run_strided_topk

    # Padded rows, a partial final tile, and ties on both sides of zero.
    padded = torch.arange(129 * 168, device="cuda").reshape(129, 168).remainder(17).to(torch.bfloat16)
    padded[::2] -= 18
    padded[:, 160:] = 128
    logits = padded[:, :160]
    indices = run_strided_topk(logits, 10)
    expected = torch.argsort(logits, descending=True, stable=True)[:, :10].int()
    torch.testing.assert_close(indices, expected)


def test_deepcopied_prepared_layer_runs_independent_training_step():
    layer, oracle, x = fixture("mixed", scale=0.7)
    # A prepared backend must not capture references to the original layer's parameters.
    copied = copy.deepcopy(layer)
    assert copied.native_backend is not None
    x.requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    got = copied(x).output
    expected = oracle(ref_x).output
    assert_bf16_gate(got, expected)
    upstream = torch.randn_like(got)
    got.backward(upstream)
    expected.backward(upstream)
    assert_gradients(copied, oracle, x, ref_x)
    assert all(parameter.grad is None for parameter in layer.parameters())


@pytest.mark.parametrize("pattern", ["all_real", "mixed", "singleton", "all_null", "ties"])
@pytest.mark.parametrize("scale", [1.0, 0.7])
def test_real_native_layer_forward_backward_and_optimizer(pattern, scale):
    layer, oracle, x = fixture(pattern, shared=True, scale=scale)
    x.requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    got = layer(x, collect_router_statistics=True)
    expected = oracle(ref_x, collect_router_statistics=True)
    assert_bf16_gate(got.output, expected.output)
    # Even when no real expert runs, the auxiliary loss can still train the null row.
    got_balance, got_z = auxiliary_losses_from_statistics(got.router_statistics)
    ref_balance, ref_z = auxiliary_losses_from_statistics(expected.router_statistics)
    torch.testing.assert_close(got_balance, ref_balance, rtol=0.002, atol=0.002)
    torch.testing.assert_close(got_z, ref_z, rtol=0.002, atol=0.002)
    torch.manual_seed(42)
    upstream = torch.randn_like(got.output)
    ((got.output * upstream).sum() + 0.03 * got_balance + 0.02 * got_z).backward()
    ((expected.output * upstream).sum() + 0.03 * ref_balance + 0.02 * ref_z).backward()
    assert_gradients(layer, oracle, x, ref_x, all_null=pattern == "all_null")
    before = layer.router_weight.detach().clone()
    torch.optim.SGD(layer.parameters(), lr=0.01).step()
    assert not torch.equal(before, layer.router_weight)


def test_native_task_only_training_matches_auxiliary_enabled_output_and_gradients():
    layer, _, x = fixture("mixed", scale=0.7)
    x.requires_grad_()
    inputs = (x, layer.router_weight, layer.up, layer.down)
    task_only = layer(x)
    with_statistics = layer(x, collect_router_statistics=True)
    assert task_only.router_statistics is None
    assert with_statistics.router_statistics is not None
    assert_bf16_gate(task_only.output, with_statistics.output)
    # Give both paths the same task gradient without differentiating the extra statistics.
    upstream = torch.randn_like(task_only.output)
    gradients = torch.autograd.grad(task_only.output, inputs, upstream)
    expected = torch.autograd.grad(with_statistics.output, inputs, upstream)
    assert torch.count_nonzero(gradients[1]) > 0
    for actual, wanted in zip(gradients, expected, strict=True):
        assert_bf16_gate(actual, wanted, gradient=True)


@pytest.mark.parametrize(
    ("consumer", "objective"),
    [
        ("dense", "both"),
        ("compact", "both"),
        ("both", "both"),
        ("neither", "both"),
        ("both", "prob"),
        ("both", "z"),
    ],
)
@pytest.mark.parametrize("pattern", ["mixed", "singleton", "all_null"])
def test_dense_compact_score_vjp_and_auxiliary(consumer, objective, pattern):
    layer, _, x = fixture(pattern)
    x.requires_grad_()
    data = _router.route(x, layer.router_weight, 8, 8, 4, True)
    loss = 0
    if objective != "z":
        loss = loss + data.physical_probs.square().sum() * 0.03
    if objective != "prob":
        loss = loss + data.log_z.square().mean() * 0.02
    dense_grad = torch.arange(4, device=x.device, dtype=torch.float32).expand(x.shape[0], 4)
    if consumer in ("dense", "both"):
        loss = loss + (data.top_scores * dense_grad).sum()
    # Only read the compact prefix in the test consumer.
    live = int(data.expert_offsets[-1].item())
    if consumer in ("compact", "both"):
        compact_grad = torch.arange(live, device=x.device, dtype=torch.float32) * 0.07
        loss = loss + (data.compact_scores[:live] * compact_grad).sum()
    grads = torch.autograd.grad(loss, (x, layer.router_weight))
    rx = x.detach().clone().requires_grad_()
    rw = layer.router_weight.detach().clone().requires_grad_()
    # Preserve the native BF16 projection, then merge every score/auxiliary VJP
    # in FP32 before casting once back through that projection.
    logits = torch.nn.functional.linear(rx, torch.nn.functional.pad(rw, (0, 0, 0, 7)))[:, :9].float()
    routes = route_reference(logits, layer.config)
    logical = torch.cat((logits[:, :8], logits[:, 8:].expand(-1, 8)), 1).float()
    ref_loss = 0
    if objective != "z":
        p = logical.softmax(-1)
        ref_loss = ref_loss + torch.cat((p[:, :8], p[:, 8:9]), 1).square().sum() * 0.03
    if objective != "prob":
        ref_loss = ref_loss + logical.logsumexp(-1).square().mean() * 0.02
    if consumer in ("dense", "both"):
        ref_loss = ref_loss + (routes.weights * dense_grad).sum()
    if consumer in ("compact", "both"):
        ref_loss = ref_loss + (routes.weights[(routes.expert_ids >= 0) & (routes.expert_ids < 8)] * compact_grad).sum()
    expected_grads = torch.autograd.grad(ref_loss, (rx, rw))
    for got, expected in zip(grads, expected_grads, strict=True):
        assert_bf16_gate(got, expected, gradient=True)


def test_singleton_does_not_read_poisoned_score_gradients_but_keeps_aux():
    layer, _, x = fixture("singleton")
    data = _router.route(x, layer.router_weight, 8, 8, 4, True)
    # A singleton has constant normalized score 1; reading either incoming score VJP would leak NaNs.
    poisoned_dense = torch.full_like(data.top_scores, float("nan"))
    poisoned_compact = torch.full_like(data.compact_scores, float("nan"))
    zero_probs, zero_z = torch.zeros_like(data.physical_probs), torch.zeros_like(data.log_z)
    real, null = _router._aligned_router_backward(
        poisoned_dense,
        zero_probs,
        zero_z,
        data.top_scores,
        data.selected_experts,
        data.physical_probs,
        x,
        8,
        8,
        4,
        poisoned_compact,
        data.token_offsets,
    )
    assert torch.count_nonzero(real) == torch.count_nonzero(null) == 0
    real, null = _router._aligned_router_backward(
        poisoned_dense,
        torch.ones_like(data.physical_probs),
        torch.ones_like(zero_z),
        data.top_scores,
        data.selected_experts,
        data.physical_probs,
        x,
        8,
        8,
        4,
        poisoned_compact,
        data.token_offsets,
    )
    assert torch.isfinite(real).all()
    assert torch.isfinite(null).all()
    assert torch.count_nonzero(null) > 0


def test_poisoned_suffix_zero_score_validity_and_empty_bank_overwrite():
    layer, _, x = fixture("mixed")
    backend = layer.native_backend
    t = x.shape[0]
    ids = torch.full((t, 4), 8, dtype=torch.int32, device=x.device)
    ids[:, 0] = 0
    ids[::2, 1] = 1
    weights = torch.zeros(t, 4, device=x.device, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        weights[:, 0] = 0.8
        weights[::2, 1] = 0.0  # A real zero-score route is still allocated/executed.
    tensors = compact_routes(weights, ids, 8)
    scores, offsets, gather, scatter, reverse, token_offsets = tensors
    live = t + (t + 1) // 2
    assert offsets[-1].item() == token_offsets[-1].item() == live
    with torch.no_grad():
        scores[live:] = float("nan")
        for mapping in (gather, scatter, reverse):
            mapping[live:] = -2147483648
    x.requires_grad_()
    output = backend._project(x, layer.up, layer.down, LiveRouteMetadata(*tensors), 4)
    rx = x.detach().clone().requires_grad_()
    ru = layer.up.detach().clone().requires_grad_()
    rd = layer.down.detach().clone().requires_grad_()
    rs = weights.detach().clone().requires_grad_()
    expected = gated_experts(rx, ru, rd, LogicalRoutes(rs, ids), 8)
    assert_bf16_gate(output, expected)
    got_grads = torch.autograd.grad(output.float().sum(), (x, layer.up, layer.down, weights))
    ref_grads = torch.autograd.grad(expected.float().sum(), (rx, ru, rd, rs))
    for got, ref in zip(got_grads, ref_grads, strict=True):
        assert_bf16_gate(got, ref, gradient=True)
    assert torch.isfinite(got_grads[3]).all()
    assert torch.count_nonzero(got_grads[3][::2, 1]) > 0
    for grad in got_grads[1:3]:
        assert torch.count_nonzero(grad[2:]) == 0
    # Exercise the actual native overwrite outputs, not Python .grad initialization.
    with torch.no_grad():
        w1, w2 = layer.up.permute(1, 2, 0), layer.down.permute(1, 2, 0)
        a, h = _projections.LiveUpProjection.apply(x, w1, offsets, gather, reverse, token_offsets, 4, False, "swiglu")
        dh = torch.empty_like(h)
        a_prime = torch.empty_like(a)
        ds = torch.empty_like(scores)
        _projections.live_down_backward_act(
            torch.ones_like(x), h, w2, dh, ds, a_prime, scores, offsets, gather, scatter, "swiglu"
        )
        dw1, dw2 = torch.full_like(w1, float("nan")), torch.full_like(w2, float("nan"))
        _projections._expert_weight_grad(x, dh, dw1.permute(2, 1, 0), offsets, gather, concat_layout=True)
        _projections._expert_weight_grad(torch.ones_like(x), a_prime, dw2.permute(2, 0, 1), offsets, gather)
        assert torch.isfinite(dw1).all()
        assert torch.isfinite(dw2).all()
        assert torch.count_nonzero(dw1[..., 2:]) == torch.count_nonzero(dw2[..., 2:]) == 0


@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
def test_route_changing_cuda_graph_replay_forward_backward(activation):
    layer, oracle, x = fixture("mixed", activation=activation)
    x.requires_grad_()

    def run():
        layer.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None
        output = layer(x, collect_router_statistics=True)
        balance, z = auxiliary_losses_from_statistics(output.router_statistics)
        (output.output.float().square().sum() + 0.03 * balance + 0.02 * z).backward()
        return output

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    # Reuse one graph across empty and full batches to expose stale offsets or gradient banks.
    for null_value in (8.0, -8.0, 1.625, 8.0, -8.0):
        with torch.no_grad():
            layer.router_weight[-1, 0] = null_value
            oracle.router_weight.copy_(layer.router_weight)
        graph.replay()
        torch.cuda.synchronize()
        oracle.zero_grad(set_to_none=True)
        rx = x.detach().clone().requires_grad_()
        expected = oracle(rx, collect_router_statistics=True)
        balance, z = auxiliary_losses_from_statistics(expected.router_statistics)
        (expected.output.float().square().sum() + 0.03 * balance + 0.02 * z).backward()
        assert_bf16_gate(captured.output, expected.output)
        assert_gradients(layer, oracle, x, rx, all_null=null_value == 8.0)


def test_non_reentrant_checkpoint_recompute():
    # Recomputed routes must give the same gradients as an ordinary reference forward.
    layer, oracle, x = fixture("mixed")
    x.requires_grad_()
    rx = x.detach().clone().requires_grad_()

    def loss(value):
        result = layer(value, collect_router_statistics=True)
        balance, z = auxiliary_losses_from_statistics(result.router_statistics)
        return result.output.float().square().sum() + 0.03 * balance + 0.02 * z

    checkpoint(loss, x, use_reentrant=False).backward()
    result = oracle(rx, collect_router_statistics=True)
    balance, z = auxiliary_losses_from_statistics(result.router_statistics)
    (result.output.float().square().sum() + 0.03 * balance + 0.02 * z).backward()
    assert_gradients(layer, oracle, x, rx)


def test_globally_empty_native_gemms_overwrite_poisoned_gradient_banks():
    layer, _, x = fixture("all_null")
    capacity = x.shape[0] * 4
    offsets = torch.zeros(9, device=x.device, dtype=torch.int32)
    # With zero offsets, the GEMMs must overwrite every bank without dereferencing the invalid map.
    gather = torch.full((capacity,), -2147483648, device=x.device, dtype=torch.int32)
    dh = torch.full((capacity, 256), float("nan"), device=x.device, dtype=x.dtype)
    a_prime = torch.full((capacity, 128), float("nan"), device=x.device, dtype=x.dtype)
    dw1 = torch.full_like(layer.up.permute(1, 2, 0), float("nan"))
    dw2 = torch.full_like(layer.down.permute(1, 2, 0), float("nan"))
    _projections._expert_weight_grad(x, dh, dw1.permute(2, 1, 0), offsets, gather, concat_layout=True)
    _projections._expert_weight_grad(torch.ones_like(x), a_prime, dw2.permute(2, 0, 1), offsets, gather)
    assert torch.count_nonzero(dw1) == torch.count_nonzero(dw2) == 0


def test_preselected_experts_replay_mixed_empty_and_repopulated_routes():
    layer, oracle, x = fixture()
    x.requires_grad_()
    # At K=4 the 17 tokens span two full metadata tiles and a partial tile.
    token = torch.arange(x.size(0), device=x.device, dtype=torch.int32)[:, None]
    slot = torch.arange(4, device=x.device, dtype=torch.int32)[None, :]
    mixed = torch.where(slot < token % 5, slot, -1)
    empty = torch.full_like(mixed, -1)
    populated = (slot + 4).expand_as(mixed)  # Refill only the previously unused banks.
    ids = mixed.clone()
    scores = (ids >= 0).float().requires_grad_()
    routes = ExecutionRoutes(scores, ids)

    def run():
        output = layer.native_backend.experts(x, layer.up, layer.down, routes)
        grads = torch.autograd.grad(output.float().sum(), (x, layer.up, layer.down, scores))
        return output.detach(), *grads

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()

    for pattern in (mixed, empty, populated):
        with torch.no_grad():
            ids.copy_(pattern)
            scores.copy_(pattern >= 0)
        graph.replay()
        expected = gated_experts(x, oracle.up, oracle.down, routes, 8)
        grads = torch.autograd.grad(expected.float().sum(), (x, oracle.up, oracle.down, scores))
        for index, (actual, reference) in enumerate(zip(captured, (expected, *grads), strict=True)):
            assert_bf16_gate(actual, reference, gradient=index != 0)
            if pattern is empty:
                assert torch.count_nonzero(actual) == 0


def test_supplied_expert_tensors_keep_autograd_edges_for_transport():
    layer, _, x = fixture("mixed")
    x.requires_grad_()
    # Nonleaf banks represent differentiable distributed materialization.
    up, down = layer.up * 1.0, layer.down * 1.0
    ids = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).remainder(9).reshape(-1, 1) - 1
    weights = torch.ones(x.shape[0], 1, device=x.device, requires_grad=True)
    output = layer.native_backend.experts(x, up, down, ExecutionRoutes(weights.masked_fill(ids == -1, 0), ids))
    rx = x.detach().clone().requires_grad_()
    ru = layer.up.detach().clone().requires_grad_()
    rd = layer.down.detach().clone().requires_grad_()
    rs = weights.detach().clone().requires_grad_()
    expected = gated_experts(rx, ru, rd, ExecutionRoutes(rs.masked_fill(ids == -1, 0), ids), 8)
    actual_grads = torch.autograd.grad(output.float().sum(), (x, layer.up, layer.down, weights))
    expected_grads = torch.autograd.grad(expected.float().sum(), (rx, ru, rd, rs))
    assert_bf16_gate(output, expected)
    for actual, ref in zip(actual_grads, expected_grads, strict=True):
        assert_bf16_gate(actual, ref, gradient=True)


@pytest.mark.parametrize("collect_router_statistics", [False, True])
def test_zero_token_layer_returns_connected_exact_zero_gradients(collect_router_statistics):
    layer, _, _ = fixture("mixed")
    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    result = layer(x, collect_router_statistics=collect_router_statistics)
    assert result.output.shape == x.shape
    loss = result.output.sum()
    if collect_router_statistics:
        balance, z = auxiliary_losses_from_statistics(result.router_statistics)
        assert balance.item() == z.item() == 0.0
        loss = loss + balance + z
    else:
        assert result.router_statistics is None
    # Distributed optimizers need zero gradients, not missing parameters, on an idle rank.
    loss.backward()
    assert x.grad.shape == x.shape
    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0
