"""Deterministic MegaMoE weights for examples and tests."""

import torch

from . import MegaMoESpec, NaturalWeights, SharedExpertWeights, SharedLayout
from ._weights import quantize_block128


def natural_weights(spec: MegaMoESpec, *, seed: int, device: torch.device) -> NaturalWeights:
    """Generate one rank's FP8 expert banks with a private random generator."""
    generator = torch.Generator(device=device).manual_seed(seed)
    gate_up, gs = quantize_block128(
        torch.randn(
            (spec.local_experts, 2 * spec.intermediate_size, spec.hidden_size),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.03
    )
    down, ds = quantize_block128(
        torch.randn(
            (spec.local_experts, spec.hidden_size, spec.intermediate_size),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.03
    )
    return NaturalWeights(gate_up, gs, down, ds)


def shared_weights(
    hidden_size: int,
    intermediate_size: int,
    *,
    tp_size: int,
    rank: int,
    layout: SharedLayout,
    gated: bool,
    seed: int,
    device: torch.device,
) -> SharedExpertWeights:
    """All ranks derive the same BF16 bank and take matching gate/up/down shards."""
    generator = torch.Generator(device=device).manual_seed(seed)
    gate_up = (
        torch.randn((2 * intermediate_size, hidden_size), generator=generator, device=device, dtype=torch.bfloat16)
        * 0.03
    )
    down = (
        torch.randn((hidden_size, intermediate_size), generator=generator, device=device, dtype=torch.bfloat16) * 0.03
    )
    gate = (
        torch.randn((1, hidden_size), generator=generator, device=device, dtype=torch.bfloat16) * 0.03
        if gated
        else None
    )
    if layout is SharedLayout.TP_SHARDED:
        if intermediate_size % tp_size or not 0 <= rank < tp_size:
            raise ValueError("shared shard requires TP-divisible intermediate width and a valid rank")
        width = intermediate_size // tp_size
        start, stop = rank * width, (rank + 1) * width
        gate_up = torch.cat((gate_up[start:stop], gate_up[intermediate_size + start : intermediate_size + stop]))
        down = down[:, start:stop].contiguous()
    return SharedExpertWeights(gate_up, down, gate)
