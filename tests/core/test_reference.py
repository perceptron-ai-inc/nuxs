import json
import math
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from nuxs import (
    BackendUnavailableError,
    ExecutionRoutes,
    LogicalRoutes,
    NullExpertConfig,
    RouterStatistics,
    SharedExpert,
    UnsupportedProfileError,
    auxiliary_losses,
    auxiliary_losses_from_statistics,
    gated_experts,
    route_reference,
    to_execution_routes,
)
from nuxs.routing import make_live_metadata, route


def test_auxiliary_losses_reject_lost_logical_route_identity():
    config = NullExpertConfig(2, 2, 1)
    logits = torch.tensor([[3.0, 1.0, 0.0]])
    routes = route_reference(logits, config)
    # This selects a real expert, so tensor values alone cannot identify the encoding.
    lowered = to_execution_routes(routes, config.num_real_experts)
    assert isinstance(lowered, ExecutionRoutes)
    with pytest.raises(TypeError, match="require logical routes"):
        auxiliary_losses(logits, lowered, config)


def test_consumer_visible_json_snapshot():
    snapshot = json.loads(Path(__file__).with_name("semantic_routes.json").read_text())
    config = NullExpertConfig(**snapshot["config"])
    routes = route_reference(torch.tensor(snapshot["logits"], dtype=torch.float32), config)
    assert routes.expert_ids.tolist() == snapshot["expert_ids"]
    torch.testing.assert_close(routes.weights, torch.tensor(snapshot["weights"]))
    assert to_execution_routes(routes, config.num_real_experts).expert_ids.tolist() == snapshot["lowered_ids"]
    compact, offsets, gather, scatter, reverse, token = make_live_metadata(routes.weights, routes.expert_ids, 2)
    assert offsets.tolist() == snapshot["expert_offsets"]
    assert token.tolist() == snapshot["token_offsets"]
    a = offsets[-1].item()
    for value, field in (
        (gather, "gather_indices_live"),
        (scatter, "scatter_indices_live"),
        (reverse, "reverse_scatter_live"),
    ):
        assert value[:a].tolist() == snapshot[field]
    torch.testing.assert_close(compact[:a], torch.tensor([0.5, 0.5, 1.0]))


@st.composite
def profiles(draw):
    e, m, t = draw(st.integers(1, 8)), draw(st.integers(1, 12)), draw(st.integers(0, 5))
    k = draw(st.integers(1, e + m))
    values = draw(st.lists(st.integers(-6, 6), min_size=t * (e + 1), max_size=t * (e + 1)))
    return e, m, k, t, values


@given(profiles(), st.sampled_from(["softmax", "sigmoid"]))
@settings(max_examples=100, deadline=None)
def test_logical_selection_against_independent_scalar_oracle(profile, score_function):
    e, m, k, t, values = profile
    config = NullExpertConfig(e, m, k, score_function=score_function, route_scale=1.75)
    logits = torch.tensor(values, dtype=torch.float64).reshape(t, e + 1)
    routes = route_reference(logits, config)
    for row in range(t):
        # Expand each tied null explicitly so the oracle doesn't inherit the router's tie-breaking logic.
        physical = logits[row].tolist()
        logical = physical[:e] + [physical[e]] * m
        selected = sorted(range(e + m), key=lambda index: (-logical[index], index))[:k]
        assert routes.expert_ids[row].tolist() == selected
        real = [index for index in selected if index < e]
        scores = {
            index: math.exp(physical[index] - max((physical[j] for j in real), default=0))
            if score_function == "softmax"
            else 1 / (1 + math.exp(-physical[index]))
            for index in real
        }
        mass = sum(scores.values())
        expected = [1.75 * scores[index] / mass if index in real else 0 for index in selected]
        torch.testing.assert_close(routes.weights[row], torch.tensor(expected, dtype=torch.float64))
    compact, offsets, gather, scatter, reverse, token = make_live_metadata(routes.weights, routes.expert_ids, e)
    a = offsets[-1].item()
    assert a == token[-1].item() == (routes.expert_ids < e).sum().item()
    assert offsets.tolist() == sorted(offsets.tolist())
    assert token.tolist() == sorted(token.tolist())
    assert sorted(scatter[:a].tolist()) == list(range(a))
    assert reverse[:a][scatter[:a].long()].tolist() == list(range(a))
    assert (gather[:a] < t).all()
    torch.testing.assert_close(compact[:a], routes.weights[routes.expert_ids < e])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(num_real_experts=0), "num_real_experts must be a positive integer"),
        (dict(num_null_slots=-1), "num_null_slots must be a positive integer"),
        (dict(top_k=9), "top_k exceeds the logical expert count"),
        (dict(top_k=True), "top_k must be a positive integer"),
        (dict(route_scale=float("nan")), "route_scale must be finite"),
        (dict(score_function="other"), "unsupported score_function"),
        (dict(activation="silu"), "unsupported activation"),
        (dict(shared_expert_mode="other"), "unsupported shared_expert_mode"),
    ],
)
def test_configuration_rejects_invalid_profiles(kwargs, message):
    values = dict(num_real_experts=2, num_null_slots=2, top_k=2)
    values.update(kwargs)
    with pytest.raises(ValueError, match=message):
        NullExpertConfig(**values)


def test_explicit_native_backend_never_falls_back_to_reference():
    config = NullExpertConfig(2, 3, 2)
    logits = torch.zeros(1, 3)
    with pytest.raises(BackendUnavailableError):
        route(logits, config)
    with pytest.raises(UnsupportedProfileError):
        route(logits, config, backend="not-a-backend")
    torch.testing.assert_close(
        route(logits, config, backend="reference").weights, route_reference(logits, config).weights
    )


def test_triton_top_k_limit_does_not_restrict_reference_routing():
    logits = torch.arange(66, dtype=torch.float32).unsqueeze(0)
    config = NullExpertConfig(65, 1, 65)
    with pytest.raises(UnsupportedProfileError, match="K<=64"):
        route(logits, config, backend="triton")
    routes = route(logits, config, backend="reference")
    assert routes.expert_ids.tolist() == [list(range(65, 0, -1))]


def test_bias_changes_selection_not_task_weights():
    config = NullExpertConfig(2, 2, 2, uses_expert_bias=True)
    logits = torch.tensor([[3.0, 1.0, 2.0]], requires_grad=True)
    bias = torch.tensor([-1.0, 1.0], requires_grad=True)
    routes = route_reference(logits, config, bias)
    assert routes.expert_ids.tolist() == [[1, 2]]
    torch.testing.assert_close(routes.weights, torch.tensor([[1.0, 0.0]]))
    routes.weights.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
    assert bias.grad is None
    with pytest.raises(ValueError, match="expert_bias presence must match uses_expert_bias"):
        route_reference(logits, config)


def test_ties_and_null_multiplicity_affect_auxiliary_normalizer():
    config = NullExpertConfig(2, 7, 3)
    logits = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    routes = route_reference(logits, config)
    assert routes.expert_ids.tolist() == [[0, 1, 2], [0, 1, 2]]
    balance, z = auxiliary_losses(logits, routes, config)
    torch.testing.assert_close(balance, torch.tensor(3.0, dtype=torch.float64))
    torch.testing.assert_close(z, torch.tensor(math.log(9) ** 2, dtype=torch.float64))
    logical = torch.cat((logits[:, :2], logits[:, 2:].expand(-1, 7)), -1)
    probs = logical.softmax(-1)
    counts = torch.nn.functional.one_hot(routes.expert_ids, 9).sum((0, 1)).double()
    expected = 9 * (counts / 2 * probs.mean(0)).sum()
    g1 = torch.autograd.grad(balance + z, logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(expected + logical.logsumexp(-1).square().mean(), logits, retain_graph=True)[0]
    torch.testing.assert_close(g1, g2)
    assert g1[:, -1].abs().sum() > 0

    # Fused routing emits one null column but must preserve the per-null probability.
    compressed = RouterStatistics(
        torch.cat((counts[:2], counts[2:].sum().view(1))).int(), probs[:, :3], logical.logsumexp(-1), 9
    )
    compressed_balance, compressed_z = auxiliary_losses_from_statistics(compressed)
    torch.testing.assert_close(compressed_balance, balance)
    torch.testing.assert_close(compressed_z, z)
    (compressed_grad,) = torch.autograd.grad(compressed_balance + compressed_z, logits)
    torch.testing.assert_close(compressed_grad, g2)


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
def test_task_gradcheck_and_null_gradient_cancellation(score_function):
    config = NullExpertConfig(3, 3, 3, score_function=score_function, route_scale=2.5)
    logits = torch.tensor([[4.0, 3.0, -4.0, 2.0], [-3.0, -4.0, -5.0, 6.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: route_reference(value, config).weights, (logits,))
    routes = route_reference(logits, config)
    (routes.weights * torch.tensor([[1.0, -2.0, 7.0], [3.0, 4.0, 5.0]], dtype=torch.float64)).sum().backward()
    assert logits.grad[:, -1].eq(0).all()
    assert logits.grad[1].eq(0).all()
    assert logits.grad[0, :2].abs().sum() > 0


@pytest.mark.parametrize("all_null", [False, True])
def test_singleton_and_all_null_task_zero_but_auxiliary_gradients_survive(all_null):
    config = NullExpertConfig(2, 4, 3)
    logits = torch.tensor([[-3.0, -4.0, 4.0]] if all_null else [[5.0, -4.0, 2.0]], requires_grad=True)
    routes = route_reference(logits, config)
    task_grad = torch.autograd.grad(
        (routes.weights * torch.tensor([[7.0, 11.0, 13.0]])).sum(), logits, retain_graph=True
    )[0]
    assert task_grad.eq(0).all()
    balance, z = auxiliary_losses(logits, routes, config)
    aux_grad = torch.autograd.grad(balance + z, logits)[0]
    assert aux_grad[:, -1].abs().sum() > 0


def test_real_id_zero_score_is_live_and_metadata_backward_ignores_poison_suffix():
    ids = torch.tensor([[0, 2, 1], [2, 3, 4]], dtype=torch.int32)
    weights = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], requires_grad=True)
    metadata = make_live_metadata(weights, ids, 2)
    compact, _, gather, scatter, reverse, _ = metadata
    assert metadata.expert_offsets.tolist() == [0, 1, 2]
    assert metadata.token_offsets.tolist() == [0, 2, 2]
    # Only two assignments are live. A backward pass that reads the reserved tail will propagate NaNs.
    compact.data[2:] = float("nan")
    gather[2:] = -123456
    scatter[2:] = -123456
    reverse[2:] = -123456
    grad = torch.full_like(compact, float("nan"))
    grad[:2] = torch.tensor([2.0, 3.0])
    compact.backward(grad)
    torch.testing.assert_close(weights.grad, torch.tensor([[2.0, 0.0, 3.0], [0.0, 0.0, 0.0]]))
    lowered = to_execution_routes(LogicalRoutes(weights, ids), 2)
    assert lowered.expert_ids[0, 0].item() == 0
    assert lowered.weights[0, 0].item() == 0


@pytest.mark.parametrize("activation", ["swiglu", "swiglu_oai"])
def test_tanh_gate_saturates_before_sigmoid_in_fp32(activation):
    # At g=-24 the tanh rounds to -1, while the sigmoid still has a nonzero tail.
    x = torch.ones(1, 1)
    up = torch.tensor([[[-24.0], [1.0]]])
    down = torch.ones(1, 1, 1)
    routes = LogicalRoutes(torch.ones(1, 1), torch.tensor([[0]]))
    assert gated_experts(x, up, down, routes, 1, activation=activation).item() < 0
    assert gated_experts(x, up, down, routes, 1, activation=f"{activation}-tanh").item() == 0


def test_shared_expert_distinguishes_inner_activation_from_outer_gate():
    # ReGLU zeros the negative token. The optional sigmoid scales only the finished expert output.
    up = torch.nn.Parameter(torch.tensor([[1.0], [2.0]]))
    down = torch.nn.Parameter(torch.tensor([[3.0]]))
    gate = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(gate.weight)
    expert = SharedExpert(up, down, activation="reglu", gate=gate)
    output = expert(torch.tensor([[-1.0], [2.0]]))
    torch.testing.assert_close(output, torch.tensor([[0.0], [12.0]]))
    output.sum().backward()
    torch.testing.assert_close(up.grad, torch.tensor([[12.0], [6.0]]))
    torch.testing.assert_close(down.grad, torch.tensor([[4.0]]))
    torch.testing.assert_close(gate.weight.grad, torch.tensor([[12.0]]))


def test_swiglu_bfloat16_staged_reference_and_gradients():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(3, 4, generator=generator).bfloat16().requires_grad_()
    up = torch.randn(2, 6, 4, generator=generator).bfloat16().requires_grad_()
    down = torch.randn(2, 4, 3, generator=generator).bfloat16().requires_grad_()
    routes = LogicalRoutes(
        torch.tensor([[1.0, 0.0], [0.25, 0.75], [0.0, 0.0]], requires_grad=True), torch.tensor([[0, 2], [0, 1], [2, 3]])
    )
    actual = gated_experts(x, up, down, routes, 2)
    # Match each BF16 rounding boundary separately; a single cast after the product can differ.
    expected = torch.zeros(3, 4)
    for token in range(3):
        for slot in range(2):
            expert = routes.expert_ids[token, slot].item()
            if expert < 2:
                gate, value = (x[token] @ up[expert].T).chunk(2)
                act = torch.nn.functional.silu(gate.float()).bfloat16()
                hidden = (act * value).bfloat16()
                expected[token] += (hidden @ down[expert].T).float() * routes.weights[token, slot]
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
    actual.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[2].eq(0).all()
    assert torch.isfinite(up.grad).all()
    assert torch.isfinite(down.grad).all()


def test_empty_batch_and_all_null_expert_gradients_are_defined():
    config = NullExpertConfig(2, 4, 3)
    logits = torch.empty(0, 3, requires_grad=True)
    routes = route_reference(logits, config)
    assert routes.weights.shape == (0, 3)
    balance, z = auxiliary_losses(logits, routes, config)
    assert balance.item() == z.item() == 0
    (grad,) = torch.autograd.grad(balance + z, logits)
    torch.testing.assert_close(grad, torch.zeros_like(logits))
    for tokens in (0, 2):
        x = torch.randn(tokens, 4, requires_grad=True)
        up = torch.randn(2, 6, 4, requires_grad=True)
        down = torch.randn(2, 4, 3, requires_grad=True)
        null_routes = LogicalRoutes(torch.zeros(tokens, 3), torch.full((tokens, 3), 2))
        output = gated_experts(x, up, down, null_routes, 2)
        assert output.eq(0).all()
        output.sum().backward()
        for tensor in (x, up, down):
            assert tensor.grad is not None
            assert tensor.grad.eq(0).all()
