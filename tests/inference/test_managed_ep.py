"""Opt-in end-to-end proof for the public two-Hopper supplied-bundle command."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from bench_gates import fp8_gate
from torch.nn import functional as F

from nuxs.inference._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, MANAGED_RANKS, NUM_EXPERTS
from nuxs.weights import ExpertBankShape

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.distributed,
    pytest.mark.skipif(os.environ.get("NULL_EXPERT_RUN_MANAGED_EP") != "1", reason="managed EP lane not requested"),
]


def _run_managed(backend, input_dir, output_root):
    root = Path(__file__).resolve().parents[2]
    # Use torchrun from the same interpreter as pytest, with the FP8 mode set before vLLM loads.
    env = {**os.environ, "VLLM_USE_DEEP_GEMM": "1", "VLLM_USE_DEEP_GEMM_E8M0": "0"} if backend == "deepep" else None
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={MANAGED_RANKS}",
            str(root / "examples/inference_examples.py"),
            "managed",
            "--backend",
            backend,
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_root),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )


def test_same_fp8_bundles_run_both_native_ep_backends(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    # Only the first expert on each peer is nonzero. Its diagonal projections make the
    # expected output computable without using either backend's weight packing or routing.
    experts = NUM_EXPERTS // MANAGED_RANKS
    up_shape, down_shape = ExpertBankShape(experts, HIDDEN_SIZE, INTERMEDIATE_SIZE).block128_scale_shapes()
    gate_up = torch.zeros((2 * INTERMEDIATE_SIZE, HIDDEN_SIZE), dtype=torch.bfloat16)
    gate_up[:INTERMEDIATE_SIZE].diagonal().fill_(1)
    gate_up[INTERMEDIATE_SIZE:].diagonal().fill_(1)
    down_weight = torch.zeros((HIDDEN_SIZE, INTERMEDIATE_SIZE), dtype=torch.bfloat16)
    down_weight.diagonal().fill_(1)
    dtype = torch.float8_e4m3fn
    up = torch.zeros((experts, *gate_up.shape), dtype=dtype)
    down = torch.zeros((experts, *down_weight.shape), dtype=dtype)
    up[0].copy_(gate_up.to(dtype))
    down[0].copy_(down_weight.to(dtype))
    up_scales = torch.ones(up_shape)
    gate_scale, value_scale = 0.5, 2
    gate_blocks, value_blocks = up_scales[0].chunk(2)
    gate_blocks.fill_(gate_scale)
    value_blocks.fill_(value_scale)
    x = torch.ones((3, 4, HIDDEN_SIZE), dtype=torch.bfloat16)
    # Different down scales expose accidental local execution, even on identical inputs.
    down_factors = (0.5, 0.25)
    for rank in range(MANAGED_RANKS):
        logits = torch.full((*x.shape[:2], NUM_EXPERTS + 1), -16.0)
        logits[:, :, -1] = 0
        # Sandwich an all-null request between two singleton routes to catch stale outputs.
        logits[::2, :, experts * (1 - rank)] = 8
        down_scales = torch.ones(down_shape)
        down_scales[0].fill_(down_factors[rank])
        torch.save(
            dict(up=up, down=down, up_scales=up_scales, down_scales=down_scales, x=x, logits=logits),
            input_dir / f"rank-{rank}.pt",
        )
    del up, down
    output_root = tmp_path / "results"

    for backend, identity in (("deepep", "deepep_v1_native_real_row"), ("megamoe", "deepgemm_sm90_megamoe")):
        result = _run_managed(backend, input_dir, output_root)
        assert result.returncode == 0, result.stdout + result.stderr
        completed = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"backend"')]
        assert {row["rank"] for row in completed} == {0, 1}
        assert all(row["backend"] == identity and row["status"] == "execution-complete" for row in completed)
        # Uniform input groups survive both linear input quantizers exactly. For
        # DeepEP the ordinary scale preserves the constant BF16 activation; MegaMoE
        # rounds the weighted FP32 activation to a power-of-two-scaled E4M3 value.
        silu = F.silu(torch.tensor(gate_scale))
        if backend == "deepep":
            activation = silu.to(torch.bfloat16).float() * value_scale
        else:
            activation = silu * value_scale
            scale = 2 ** math.ceil(math.log2(activation.item() / torch.finfo(dtype).max))
            activation = (activation / scale).to(dtype).float() * scale
        for rank in range(MANAGED_RANKS):
            actual = torch.load(output_root / backend / f"rank-{rank}.pt", weights_only=True)["output"]
            expected = torch.zeros_like(x)
            expected[::2, :, :INTERMEDIATE_SIZE] = activation * down_factors[1 - rank]
            assert actual.dtype == torch.bfloat16
            assert fp8_gate(actual, expected).passed
            assert torch.count_nonzero(actual[1]) == 0

        # An existing directory is reserved even if a previous run produced no files.
        reserved = tmp_path / "reserved" / backend
        reserved.mkdir(parents=True)
        retry = _run_managed(backend, input_dir, reserved.parent)
        assert retry.returncode != 0
        assert "output directory already exists" in retry.stderr
        assert not any(reserved.iterdir())
