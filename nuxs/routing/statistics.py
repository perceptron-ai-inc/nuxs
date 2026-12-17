"""Collect objective-independent statistics from logical routes."""

import torch
from torch import Tensor

from ..contract import LogicalRoutes, NullExpertConfig, RouterStatistics
from ..reference import _logical_logits, _work


def router_statistics(logits: Tensor, routes: LogicalRoutes, config: NullExpertConfig) -> RouterStatistics:
    """Collect exact logical counts, probabilities, and log partitions in Torch."""
    if logits.ndim != 2 or logits.shape[1] != config.num_real_experts + 1 or not logits.is_floating_point():
        raise ValueError("logits must be floating [T,E+1]")
    if not isinstance(routes, LogicalRoutes):
        raise TypeError("router statistics require logical routes, not lowered execution slots")
    if routes.weights.shape != (logits.shape[0], config.top_k) or routes.weights.device != logits.device:
        raise ValueError("routes do not match logits/config")
    logical = _logical_logits(_work(logits), config)
    n = config.num_real_experts + config.num_null_slots
    # Scatter rejects lowered/invalid IDs rather than silently changing the counts.
    ids = routes.expert_ids.reshape(-1).long()
    counts = torch.zeros(n, device=logits.device, dtype=logical.dtype).scatter_add(
        0, ids, torch.ones_like(ids, dtype=logical.dtype)
    )
    return RouterStatistics(counts, logical.softmax(-1), logical.logsumexp(-1), n)
