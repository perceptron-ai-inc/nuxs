import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from nuxs.contract import BackendUnavailableError, LogicalRoutes, NullExpertConfig
from nuxs.training import ParallelExperts
from nuxs.training.moonep import balanced_targets, decode_destinations, route_counts


@given(st.integers(1, 16), st.integers(1, 64), st.integers(0, 100000))
def test_targets_conserve_active_total(ranks, experts, active):
    # Concentrate all work on one source so balancing cannot rely on local counts.
    counts = torch.zeros(ranks, experts, dtype=torch.int32)
    counts[-1, -1] = active
    targets = balanced_targets(counts)
    assert int(targets.sum()) == active
    assert int(targets.max() - targets.min()) <= 1
    expected = [active // ranks + (r < active % ranks) for r in range(ranks)]
    assert targets.tolist() == expected


def test_targets_do_not_assume_dense_capacity():
    counts = torch.tensor([[0, 0, 0, 0], [1, 0, 2, 0]], dtype=torch.int32)
    assert balanced_targets(counts).tolist() == [2, 1]
    assert balanced_targets(torch.zeros_like(counts)).tolist() == [0, 0]


@given(st.lists(st.integers(-1, 8), min_size=0, max_size=100))
def test_route_count_conservation(ids):
    tensor = torch.tensor(ids, dtype=torch.int64).reshape(-1, 1)
    counts = route_counts(tensor, 5)
    assert counts.tolist() == [ids.count(e) for e in range(5)]
    assert int(counts.sum()) == sum(0 <= e < 5 for e in ids)


def test_score_zero_is_still_a_route():
    # Expert 2 contributes no output, but its score can still receive a gradient.
    routes = LogicalRoutes(torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[2, 0, 4]]))
    assert route_counts(routes.expert_ids, 4).tolist() == [1, 0, 1, 0]


def test_inactive_and_duplicate_sentinels_are_disjoint():
    inactive = torch.iinfo(torch.int32).min
    # Straddle a rank boundary and include duplicates of the first and last rows.
    dst = torch.tensor([0, -1, 63, 64, -65, -128, inactive], dtype=torch.int32)
    active, rank = decode_destinations(dst, 64, inactive)
    assert active.tolist() == [True, True, True, True, True, True, False]
    assert rank.tolist() == [0, 0, 0, 1, 1, 1, -1]


def test_native_request_has_no_cpu_fallback():
    config = NullExpertConfig(8, 4, 2)
    with pytest.raises(BackendUnavailableError):
        ParallelExperts(config, torch.zeros(4, 256, 128), torch.zeros(4, 128, 128), num_tokens=8, group=None)
