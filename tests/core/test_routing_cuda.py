"""Native lane: skips mean unavailable prerequisites, never native qualification."""

import pytest
import torch

from nuxs import NullExpertConfig, auxiliary_losses, route_reference
from nuxs.routing import make_live_metadata, route

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="blocked native lane: CUDA unavailable"),
]


@pytest.fixture(autouse=True)
def require_triton():
    pytest.importorskip("triton", reason="blocked native lane: Triton unavailable")


@pytest.mark.parametrize(("e", "m", "k"), [(1, 1, 2), (3, 7, 8), (16, 16, 4), (256, 256, 8), (17, 1000000, 5)])
@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_selector_values_gradients_and_auxiliary(e, m, k, score_function, dtype):
    generator = torch.Generator().manual_seed(42)
    # Large M explicitly exercises compressed storage. Compare against a small
    # literal oracle when K cannot distinguish M>=K, but retain exact M for aux.
    config = NullExpertConfig(e, m, k, score_function=score_function, route_scale=1.3)
    logits = torch.randn(9, e + 1, generator=generator).to("cuda", dtype).requires_grad_()
    logits.data[0] = 0
    logits.data[1, -1] = 20
    logits.data[2, -1] = -20
    actual = route(logits, config)
    reference_config = NullExpertConfig(e, min(m, k), k, score_function=score_function, route_scale=1.3)
    reference_logits = logits.detach().clone().requires_grad_()
    expected = route_reference(reference_logits, reference_config)
    assert torch.equal(actual.expert_ids.long(), expected.expert_ids)
    torch.testing.assert_close(actual.weights, expected.weights, rtol=3e-5, atol=3e-6)
    gradient = torch.randn(actual.weights.shape, generator=generator).cuda()
    ga = torch.autograd.grad((actual.weights * gradient).sum(), logits, retain_graph=True)[0]
    ge = torch.autograd.grad((expected.weights * gradient).sum(), reference_logits)[0]
    torch.testing.assert_close(
        ga, ge, rtol=0.02 if dtype == torch.bfloat16 else 5e-4, atol=2e-3 if dtype == torch.bfloat16 else 3e-6
    )
    assert ga[:, -1].eq(0).all()
    # Use the actual logical objective, including large M, without expanding M
    # on this hot path. This independent compressed expression has autograd.
    physical = logits.float()
    adjusted = torch.cat((physical[:, :e], physical[:, -1:] + torch.tensor(float(m), device="cuda").log()), -1)
    log_z = adjusted.logsumexp(-1)
    probs = torch.exp(physical - log_z[:, None])
    ids = actual.expert_ids
    real_counts = torch.zeros(e + 1, device="cuda").scatter_add_(
        0, ids.clamp_max(e).long().flatten(), torch.ones(ids.numel(), device="cuda")
    )
    compact_aux = (e + m) * (real_counts / logits.shape[0] * probs.mean(0)).sum() + log_z.square().mean()
    aux_grad = torch.autograd.grad(compact_aux, logits)[0]
    assert torch.isfinite(aux_grad).all()
    assert aux_grad[:, -1].abs().sum() > 0
    if m <= 16:
        balance, z = auxiliary_losses(logits, actual, config)
        torch.testing.assert_close(balance + z, compact_aux)


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
def test_native_real_bias_selection_and_unbiased_task_vjp(score_function):
    config = NullExpertConfig(4, 5, 4, uses_expert_bias=True, score_function=score_function)
    logits = torch.tensor([[2.0, 1.0, 0.0, -2.0, 0.5], [0.0, 0.0, 0.0, 0.0, 0.0]], device="cuda", requires_grad=True)
    bias = torch.tensor([0.0, 0.3, 0.2, 0.5], device="cuda")
    actual = route(logits, config, bias)
    expected = route_reference(logits, config, bias)
    assert torch.equal(actual.expert_ids.long(), expected.expert_ids)
    torch.testing.assert_close(actual.weights, expected.weights)
    grad = torch.arange(8.0, device="cuda").reshape(2, 4)
    ga = torch.autograd.grad((actual.weights * grad).sum(), logits, retain_graph=True)[0]
    ge = torch.autograd.grad((expected.weights * grad).sum(), logits)[0]
    torch.testing.assert_close(ga, ge, rtol=1e-4, atol=2e-6)


def test_native_metadata_poison_suffix_and_real_zero_scores():
    ids = torch.tensor([[0, 2, 1], [2, 3, 4], [1, 0, 2]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]], device="cuda", requires_grad=True)
    native = make_live_metadata(weights, ids, 2)
    cpu = make_live_metadata(weights.detach().cpu(), ids.cpu(), 2)
    a = cpu[1][-1].item()
    assert a == 4
    for index in (1, 5):
        torch.testing.assert_close(native[index].cpu(), cpu[index])
    for index in (0, 2, 3, 4):
        torch.testing.assert_close(native[index][:a].cpu(), cpu[index][:a])
        native[index].data[a:] = float("nan") if index == 0 else -123456
    grad = torch.full_like(native[0], float("nan"))
    grad[:a] = torch.arange(1.0, a + 1, device="cuda")
    native[0].backward(grad)
    torch.testing.assert_close(
        weights.grad, torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], device="cuda")
    )


def test_native_singleton_vjp_does_not_read_poisoned_task_gradient():
    # Both rows have constant task weights, so even a NaN upstream gradient must contribute zero.
    config = NullExpertConfig(2, 4, 3)
    logits = torch.tensor([[4.0, -4.0, 1.0], [-4.0, -5.0, 4.0]], device="cuda", requires_grad=True)
    actual = route(logits, config)
    actual.weights.backward(torch.full_like(actual.weights, float("nan")))
    assert logits.grad.eq(0).all()
    logits.grad = None
    actual = route(logits, config)
    balance, z = auxiliary_losses(logits, actual, config)
    (balance + z).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, -1].abs().sum() > 0


def test_native_strided_logits_and_route_changing_graph_replay():
    config = NullExpertConfig(3, 5, 4)
    storage = torch.zeros(5, 8, device="cuda")
    logits = storage[:, ::2]
    route(logits, config)
    weights, ids = route(logits, config).weights, route(logits, config).expert_ids
    make_live_metadata(weights, ids, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        routes = route(logits, config)
        metadata = make_live_metadata(routes.weights, routes.expert_ids, 3)
    # Going back to real routes catches stale offsets left by the all-null replay.
    for null_value in (-10.0, 10.0, -10.0):
        logits[:, :3] = torch.tensor([3.0, 2.0, 1.0], device="cuda")
        logits[:, 3] = null_value
        graph.replay()
        expected = route_reference(logits, config)
        assert torch.equal(routes.expert_ids.long(), expected.expert_ids)
        torch.testing.assert_close(routes.weights, expected.weights)
        a = metadata[1][-1].item()
        assert a == (expected.expert_ids < 3).sum().item()
        assert metadata[5][-1].item() == a
        assert metadata[2][:a].min().item() >= 0 if a else True
