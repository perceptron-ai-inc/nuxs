"""Numerical regression for the patched QuACK gathered-load kernels on SM90."""

import os

import pytest
import torch

# Probe both sides of the quarter- and full-tile boundaries to catch off-by-one gather masks.
FILLS = (0, 1, 63, 64, 65, 128, 255, 256, 257)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        os.environ.get("NULL_EXPERT_RUN_NATIVE") != "1",
        reason="Explicit existing-CUDA native lane opt-in required; not a pass",
    ),
]


@pytest.fixture(scope="module")
def quack_inputs():
    # Load the CUDA DSL only after pytest selects this lane; the CPU environment doesn't install QuACK.
    from nuxs_kernels import quack

    assert getattr(quack, "NULL_EXPERT_GATHER_ABI", None) == 1, "requires the maintained QuACK gather kernels"
    from nuxs_kernels.quack.gemm_interface import gemm, gemm_ref

    generator = torch.Generator().manual_seed(42)
    cases = {}
    for fill in FILLS:
        rows, k, n = 8 * max(fill, 1) + 8, 4096, 256
        # Two equally filled groups surround an empty group and a single-row group.
        cases[fill] = (
            torch.randn((rows, k), generator=generator, dtype=torch.bfloat16),
            torch.randn((4, k, n), generator=generator, dtype=torch.bfloat16) / k**0.5,
            torch.tensor([0, fill, fill, fill + 1, 2 * fill + 1], dtype=torch.int32),
            torch.randperm(rows, generator=generator, dtype=torch.int32)[: 2 * fill + 1],
            torch.randn((2 * fill + 1, n), generator=generator, dtype=torch.bfloat16),
        )
    return cases, gemm, gemm_ref


@pytest.mark.parametrize("fill", FILLS)
@pytest.mark.parametrize("address_mod_8192", [0, 4096])
def test_gather_fill_address_and_replay(quack_inputs, fill, address_mod_8192):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("QuACK regression blocked: existing SM90 CUDA device required")
    cases, gemm, gemm_ref = quack_inputs
    a_cpu, weights, offsets, indices, right = cases[fill]
    # Use identical values at both 4 KiB offsets within an 8 KiB row to isolate address-dependent failures.
    raw = torch.empty(a_cpu.numel() + 4096, device="cuda", dtype=torch.bfloat16)
    offset_bytes = (address_mod_8192 - raw.data_ptr()) % 8192
    assert offset_bytes % raw.element_size() == 0
    a = raw[offset_bytes // raw.element_size() :][: a_cpu.numel()].view(a_cpu.shape)
    a.copy_(a_cpu)
    assert a.data_ptr() % 8192 == address_mod_8192
    weights, offsets_cuda, indices = weights.cuda(), offsets.cuda(), indices.cuda()
    out = torch.full((indices.numel(), weights.shape[-1]), float("nan"), device="cuda", dtype=torch.bfloat16)

    def run():
        gemm(a, weights, out=out, cu_seqlens_m=offsets_cuda, A_idx=indices, tuned=False)

    run()
    torch.cuda.synchronize()
    eager = out.clone()
    expected = gemm_ref(a, weights, cu_seqlens_m=offsets_cuda, A_idx=indices)
    torch.testing.assert_close(eager, expected, atol=0.0625, rtol=0.01)
    grad = torch.full_like(weights, float("nan"))
    # Varlen-K contracts the transposed gather; don't make that view contiguous.
    gemm(a[indices.long()].T, right.cuda(), out=grad, cu_seqlens_k=offsets_cuda, tuned=False)
    empty_ids = [i for i in range(4) if offsets[i] == offsets[i + 1]]
    assert all((grad[i] == 0).all() for i in empty_ids)
    assert torch.isfinite(grad).all()

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # A missed replay write would otherwise leave a correct value from warmup.
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.equal(out, eager)
