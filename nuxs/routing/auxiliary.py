"""Optional, unweighted objectives for logical null-expert routers."""

from torch import Tensor

from ..contract import LogicalRoutes, NullExpertConfig, RouterAuxiliaryLosses, RouterStatistics
from .statistics import router_statistics


def auxiliary_losses(logits: Tensor, routes: LogicalRoutes, config: NullExpertConfig) -> RouterAuxiliaryLosses:
    """Return the unweighted balancing loss and router z-loss.

    L_bal = (E+M) sum_j (count_j/T) mean_t softmax(logical_logits)[t,j].
    Count each selected logical ID without dividing by K. Counts have no gradient.
    L_z = mean_t logsumexp(logical_logits[t])**2. Both losses use softmax even
    when the router selects experts with sigmoid. An empty batch returns zeros
    that remain connected to autograd.
    """
    return auxiliary_losses_from_statistics(router_statistics(logits, routes, config))


def auxiliary_losses_from_statistics(statistics: RouterStatistics) -> RouterAuxiliaryLosses:
    """Compute unweighted balancing and z losses outside the expert forward."""
    counts, probs, log_z, num_logical_experts = statistics
    tokens = probs.shape[0]
    if tokens == 0:
        return RouterAuxiliaryLosses(probs.sum() * 0, log_z.sum() * 0)
    balance = num_logical_experts * (probs.mean(0) * counts.to(probs.dtype)).sum() / tokens
    return RouterAuxiliaryLosses(balance, log_z.square().mean())
