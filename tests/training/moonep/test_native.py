"""Run under torchrun, opt in explicitly; requested native failures are errors.

NULL_EXPERT_RUN_MOONEP=1 torchrun --standalone --nproc-per-node=2 \
    -m pytest tests/training/moonep/test_native.py -q
"""

import copy
import os

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from nuxs.contract import GATED_ACTIVATIONS, LogicalRoutes, NullExpertConfig, UnsupportedProfileError
from nuxs.reference import gated_experts, route_reference
from nuxs.routing.auxiliary import auxiliary_losses, auxiliary_losses_from_statistics
from nuxs.tolerance import compare_bf16
from nuxs.training import ParallelExperts
from nuxs.training.moonep import balanced_targets, decode_destinations, route_counts

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.distributed,
    pytest.mark.skipif(
        os.environ.get("NULL_EXPERT_RUN_MOONEP") != "1",
        reason="native qualification lane not requested (not a GPU correctness pass)",
    ),
]


@pytest.fixture(scope="module")
def group():
    assert torch.cuda.is_available(), "requested native lane requires CUDA"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("nccl")
    assert dist.get_world_size() in (2, 8), "run with 2 or 8 actual GPUs"
    yield dist.group.WORLD
    if created:
        dist.destroy_process_group()


def _gather(tensor, group):
    values = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(values, tensor.detach(), group=group)
    return torch.cat(values)


def _assert_matches_oracle(actual, expected, *, gradient=False):
    # Check magnitude and direction separately. A zero oracle must be exact:
    # any residual could be a stale contribution from the preceding plan.
    result = compare_bf16(actual, expected, gradient=gradient)
    assert result.passed, result
    if result.reference_norm == 0:
        assert torch.count_nonzero(actual) == 0
        return
    actual, expected = actual.float(), expected.float()
    cosine = torch.nn.functional.cosine_similarity(actual.reshape(1, -1), expected.reshape(1, -1))
    assert cosine.item() >= 0.999


def _make_route_ids(case, rank, tokens, experts, k, device):
    ids = (torch.arange(tokens * k, device=device).reshape(tokens, k) + rank) % experts
    if case == "skew":
        ids = torch.arange(k, device=device).expand(tokens, k).clone()
    elif case == "nondivisible":
        # Three real routes force a remainder on both supported group sizes.
        ids.reshape(-1)[3:] = experts
        if rank != 0:
            ids.fill_(experts)
    elif (case == "empty-source" and rank == 0) or case == "all-null":
        ids.fill_(experts)
    elif case == "mixed":
        ids[::2, 1:] = experts
    return ids.long()


def _restore_through_parent(layer):
    parent = torch.nn.ModuleList([layer])
    saved = copy.deepcopy(parent.state_dict())
    up, down = layer.up, layer.down
    pointers = up.data_ptr(), down.data_ptr()
    with pytest.raises(UnsupportedProfileError, match="in-place"):
        parent.load_state_dict(saved, assign=True)
    with torch.no_grad():
        up.zero_()
        down.zero_()
    parent.load_state_dict(saved)
    assert layer.up is up
    assert layer.down is down
    assert (up.data_ptr(), down.data_ptr()) == pointers
    torch.testing.assert_close(up, saved["0.up"], rtol=0, atol=0)
    torch.testing.assert_close(down, saved["0.down"], rtol=0, atol=0)


def test_ranks_must_agree_on_null_slots(group):
    config = NullExpertConfig(4 * group.size(), 4 + group.rank(), 4)
    up = torch.empty(4, 512, 1024, dtype=torch.bfloat16, device="cuda")
    down = torch.empty(4, 1024, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(UnsupportedProfileError, match="routing configuration"):
        ParallelExperts(config, up, down, num_tokens=128, group=group)


@pytest.mark.parametrize("recompute", [None, "reentrant", "nonreentrant"])
def test_real_ep_forward_backward_oracle_and_update(group, recompute):
    # Importing moonep loads its CUDA extension; CPU-only collection must not need it.
    from nuxs_kernels.moonep.constants import INACTIVE_ROUTE

    rank, world = dist.get_rank(group), dist.get_world_size(group)
    T, D, F, K, E = 256, 1024, 256, 4, world * 4
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(42)
    full_up = (torch.randn(E, 2 * F, D, device=device, generator=generator) * 0.02).bfloat16()
    full_down = (torch.randn(E, D, F, device=device, generator=generator) * 0.02).bfloat16()
    local_slice = slice(rank * (E // world), (rank + 1) * (E // world))
    layer = ParallelExperts(
        NullExpertConfig(E, K, K),
        full_up[local_slice].contiguous(),
        full_down[local_slice].contiguous(),
        num_tokens=T,
        group=group,
    )
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.001)
    try:
        if recompute is None:
            _restore_through_parent(layer)
        # Changing plans and all-null -> real replay use the same actual native
        # buffer. No all-gather or reduce-scatter replaces the tested transport.
        for case in ("uniform", "skew", "nondivisible", "empty-source", "all-null", "mixed", "uniform"):
            optimizer.zero_grad(set_to_none=True)
            x = (torch.randn(T, D, device=device, generator=generator) * 0.2).bfloat16().requires_grad_()
            gates = torch.randn(T, K, device=device, generator=generator, requires_grad=True)
            ids = _make_route_ids(case, rank, T, E, K, device)
            zero_mask = torch.ones_like(gates)
            zero_mask[:, 0] = 0  # real zero scores must still dispatch/count.
            weights = gates.sigmoid() * zero_mask
            weights.retain_grad()

            def run(tokens, scores, ids=ids):
                return layer.execute(tokens, LogicalRoutes(scores, ids))

            if recompute is None:
                result = run(x, weights)
            else:
                result = checkpoint(run, x, weights, use_reentrant=recompute == "reentrant")
            # Gather only for the independent full mathematical oracle.
            rx = _gather(x, group).requires_grad_()
            rg = _gather(gates, group).requires_grad_()
            ri = _gather(ids, group)
            ru = full_up.detach().clone().requires_grad_()
            rd = full_down.detach().clone().requires_grad_()
            rw = rg.sigmoid() * zero_mask.repeat(world, 1)
            rw.retain_grad()
            expected = gated_experts(rx, ru, rd, LogicalRoutes(rw, ri), E)
            _assert_matches_oracle(result, expected[rank * T : (rank + 1) * T])
            loss = result.float().square().sum() / D
            loss.backward()
            (expected.float().square().sum() / D).backward()
            old_up = layer.up.detach().clone()
            layer.finish()
            optimizer.step()
            # Token and score gradients return to the source; weight gradients
            # sum contributions from every source on the expert's owner.
            _assert_matches_oracle(x.grad, rx.grad[rank * T : (rank + 1) * T], gradient=True)
            _assert_matches_oracle(gates.grad, rg.grad[rank * T : (rank + 1) * T], gradient=True)
            _assert_matches_oracle(weights.grad, rw.grad[rank * T : (rank + 1) * T], gradient=True)
            if case == "uniform":
                assert torch.count_nonzero(weights.grad[:, 0]) > 0
            _assert_matches_oracle(layer.up.grad, ru.grad[local_slice], gradient=True)
            _assert_matches_oracle(layer.down.grad, rd.grad[local_slice], gradient=True)
            plan = layer.last_plan
            active, destinations = decode_destinations(plan.dst, plan.NvS, INACTIVE_ROUTE)
            assert torch.equal(active.view(T, K), ids < E)
            assert torch.all(plan.dst[~active] == INACTIVE_ROUTE)
            counts = route_counts(ids, E)
            gathered_counts = _gather(counts.unsqueeze(0), group)
            actual_targets = torch.bincount(destinations[active], minlength=world)
            dist.all_reduce(actual_targets, group=group)
            torch.testing.assert_close(actual_targets, balanced_targets(gathered_counts), rtol=0, atol=0)
            copied = plan.experts_to_copy
            valid_copies = copied[copied >= 0]
            assert torch.all(valid_copies < E)
            for destination in range(world):
                selected = copied[destination]
                selected = selected[selected >= 0]
                assert torch.unique(selected).numel() == selected.numel()
                assert torch.all(selected.div(E // world, rounding_mode="floor") != destination)
            # All-null after nonzero work must return exact zero bank gradients.
            if case == "all-null":
                assert torch.count_nonzero(result) == 0
                assert torch.count_nonzero(layer.up.grad) == 0
                assert torch.count_nonzero(layer.down.grad) == 0
            torch.testing.assert_close(layer.up, old_up.add(layer.up.grad, alpha=-0.001), rtol=0, atol=0)
            full_up = _gather(layer.up, group)
            full_down = _gather(layer.down, group)
            del result, expected, loss
        if recompute is None:
            # A discarded graph must release its claim on the reusable storage.
            abandoned = layer.execute(x, LogicalRoutes(weights.detach(), ids))
            parent = torch.nn.ModuleList([layer])
            with pytest.raises(RuntimeError, match="live forward graphs"):
                parent.load_state_dict(parent.state_dict())
            del parent
            with pytest.raises(RuntimeError, match="live forward graphs"):
                layer.finish()
            del abandoned
            layer.finish()
    finally:
        del optimizer
        layer.close()


@pytest.mark.parametrize("collect_router_statistics", [False, True])
@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
def test_router_and_auxiliary_gradients(group, collect_router_statistics, activation):
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    E, T, D, F = world * 4, 128, 1024, 256
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(42)
    up = (torch.randn(E, 2 * F, D, device=device) * 0.02).bfloat16()
    down = (torch.randn(E, D, F, device=device) * 0.02).bfloat16()
    own = slice(rank * 4, (rank + 1) * 4)
    layer = ParallelExperts(
        NullExpertConfig(E, 4, 4, activation=activation),
        up[own].contiguous(),
        down[own].contiguous(),
        num_tokens=T,
        group=group,
    )
    try:
        x = torch.randn(T, D, device=device).bfloat16().requires_grad_()
        logits = torch.randn(T, E + 1, device=device, requires_grad=True)
        output = layer(x, logits, collect_router_statistics=collect_router_statistics)
        routes = route_reference(logits, layer.config)
        oracle = gated_experts(x, up, down, routes, E, activation=activation)
        expected_loss = oracle.float().square().mean()
        loss = output.output.float().square().mean()
        if collect_router_statistics:
            # Compare the statistics path with losses computed directly from logical routes.
            actual_balance, actual_z = auxiliary_losses_from_statistics(output.router_statistics)
            balance, z = auxiliary_losses(logits, routes, layer.config)
            expected_loss = expected_loss + 0.01 * balance + 0.001 * z
            loss = loss + 0.01 * actual_balance + 0.001 * actual_z
        else:
            assert output.router_statistics is None
        (expected_grad,) = torch.autograd.grad(expected_loss, logits)
        loss.backward()
        layer.finish()
        _assert_matches_oracle(logits.grad, expected_grad, gradient=True)
        del output
    finally:
        layer.close()
