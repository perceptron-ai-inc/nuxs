"""Run a two-rank MegaMoE layer on supplied FP8 weights and requests."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ...contract import NullExpertConfig
from ...reference import route_reference
from .._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, MANAGED_RANKS, NULL_SLOTS, NUM_EXPERTS, TOP_K, load_rank_bundle
from . import MegaMoESpec, NaturalWeights
from .runtime import MegaMoEExecutor, MegaMoEWorkspace

if TYPE_CHECKING:
    from pathlib import Path

    from ...contract import GatedActivation


def run_megamoe_bundle(
    input_dir: Path, output_dir: Path, *, rank: int, device: torch.device, activation: GatedActivation
) -> dict[str, str | int]:
    """Load this rank's shard and save its outputs after all ranks have finished."""
    bundle = load_rank_bundle(input_dir / f"rank-{rank}.pt", MANAGED_RANKS, fp8=True)
    if bundle.up_scales is None or bundle.down_scales is None:
        raise ValueError("Managed FP8 inference requires both weight scale tensors")
    destination = output_dir / f"rank-{rank}.pt"
    if destination.exists():
        raise FileExistsError(destination)
    timeout = timedelta(minutes=5)
    dist.init_process_group("nccl", timeout=timeout, device_id=device)
    control = dist.new_group(backend="gloo", timeout=timeout)
    world = dist.group.WORLD
    assert world is not None
    assert isinstance(control, dist.ProcessGroup)
    schedule = tuple(bundle.x.shape[:2])
    schedules = [None] * MANAGED_RANKS
    dist.all_gather_object(schedules, schedule, group=control)
    if any(item != schedule for item in schedules):
        raise ValueError("Every rank must supply the same number of requests and rows per request")

    spec = MegaMoESpec(NUM_EXPERTS, TOP_K, HIDDEN_SIZE, INTERMEDIATE_SIZE, schedule[1], MANAGED_RANKS)
    config = NullExpertConfig(NUM_EXPERTS, NULL_SLOTS, TOP_K, activation=activation)
    workspace = MegaMoEWorkspace(spec, world, control_group=control)
    executor = MegaMoEExecutor(
        workspace,
        NaturalWeights(
            bundle.up.to(device), bundle.up_scales.to(device), bundle.down.to(device), bundle.down_scales.to(device)
        ),
        config,
    )
    executor.require_source_retired()
    outputs = []
    for host_hidden, host_logits in zip(bundle.x, bundle.logits, strict=True):
        hidden, logits = host_hidden.to(device), host_logits.to(device)
        output = executor.forward(hidden, route_reference(logits, config)).cpu()
        if not torch.isfinite(output).all():
            raise RuntimeError("Nonfinite routed output")
        outputs.append(output)

    # Collective cleanup is safe only on the success path. Otherwise torchrun aborts the ranks.
    executor.close()
    workspace.close()
    dist.destroy_process_group(control)
    dist.destroy_process_group()
    with destination.open("xb") as stream:
        torch.save({"output": torch.stack(outputs)}, stream)
    return {
        "backend": "deepgemm_sm90_megamoe",
        "activation": activation,
        "rank": rank,
        "requests": len(outputs),
        "status": "execution-complete",
    }
