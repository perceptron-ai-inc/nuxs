import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from examples.training_examples import batch_auxiliary_losses
from nuxs import NullExpertConfig, auxiliary_losses, route_reference
from nuxs.routing.statistics import router_statistics


def _check_batch_losses(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        config = NullExpertConfig(3, 2, 2)
        # Rank zero selects only null slots; rank one selects only real experts.
        # Averaging rank-local balance losses would miss the other rank's routing counts.
        logits = torch.tensor([[0.0, 1, 2, 4], [1, 2, 0, 3], [4, 3, 1, 0], [3, 0, 2, 1]], requires_grad=True)
        expected = auxiliary_losses(logits, route_reference(logits, config), config)
        local = logits.detach().chunk(2)[rank].requires_grad_()
        stats = router_statistics(local, route_reference(local, config), config)
        original_counts = stats.counts.clone()
        balance, z = batch_auxiliary_losses(stats, dist.group.WORLD)
        torch.testing.assert_close(stats.counts, original_counts)
        metrics = torch.stack((balance.detach(), z.detach()))
        dist.all_reduce(metrics)
        torch.testing.assert_close(metrics / 2, torch.stack(expected))
        # A global mean gives each equal-sized local batch half the gradient weight.
        (balance / 2).backward()
        expected.load_balancing_loss.backward()
        torch.testing.assert_close(local.grad, logits.grad.chunk(2)[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_batch_losses_match_concatenated_routes(tmp_path):
    mp.spawn(_check_batch_losses, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
