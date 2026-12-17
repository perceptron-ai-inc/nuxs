"""Real subprocess-isolated native lanes; no spies or mocked collective results."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nuxs.inference.deepep import require_native_dependencies

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.distributed,
    pytest.mark.skipif(
        os.environ.get("NULL_EXPERT_DEEPEP_DISTRIBUTED") != "1", reason="distributed native lane not selected"
    ),
]


def _worker(root, options, *, oracle):
    if oracle:
        return [str(Path(__file__).with_name("test_synthetic.py")), json.dumps(options)]
    args = [str(root / "examples/inference_examples.py"), "deepep"]
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is not False:
            args.append(f"{flag}={value}")
    return args


@pytest.mark.parametrize(
    ("layer", "ep", "options", "oracle"),
    [
        pytest.param(layer, ep, options, oracle, id=f"{backend}-{profile}-{mode}")
        for layer, backend in ((False, "native-modular"), (True, "vllm-load-lifecycle"))
        for ep, profile, options in (
            (2, "ep2-bf16", {}),
            (2, "ep2-fp8-graph-shared", {"fp8": True, "graph": True, "shared": True}),
            (2, "ep2-fp8-swiglu-oai", {"fp8": True, "activation": "swiglu_oai"}),
            (8, "ep8-bf16-graph-shared", {"graph": True, "shared": True}),
            (8, "ep8-fp8", {"fp8": True}),
        )
        for oracle, mode in ((False, "cli"), (True, "numerics"))
        if (backend, profile, mode) != ("native-modular", "ep8-fp8", "cli")
    ],
)
def test_real_dispatch_graph_route_changes_loading_and_shutdown(ep, options, layer, oracle):
    require_native_dependencies()
    assert torch.cuda.device_count() >= ep, f"requested native EP{ep} lane needs {ep} visible GPUs"
    root = Path(__file__).resolve().parents[3]
    # Recreate the process group in each worker to expose stale rendezvous state after teardown.
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ep}",
        *_worker(root, {**options, "vllm_layer": layer, "repeat": 2}, oracle=oracle),
    ]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    records = []
    for line in result.stdout.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("backend") == "deepep_v1_native_real_row":
            records.append(record)
    # Check the workers' receipts for both runs, not just torchrun's exit code.
    assert len(records) == 2 * ep, result.stdout
    assert all(record["status"] == "passed" for record in records)
    assert {record["rank"] for record in records} == set(range(ep))
    if layer:
        assert all(record["lifecycle"] == "upstream_vllm_layer" for record in records)


@pytest.mark.parametrize("oracle", [False, True], ids=["cli", "numerics"])
@pytest.mark.parametrize("fp8", [False, True], ids=["rdma-bf16", "rdma-fp8-graph-shared"])
def test_forced_rdma_ll_dispatch_combine_quiet_and_teardown(fp8, oracle):
    """CPU-assisted IBGDA publishes all queue frontiers before quiet and NVSHMEM teardown."""
    require_native_dependencies()
    assert torch.cuda.device_count() >= 2, "requested forced-RDMA EP2 lane needs 2 visible GPUs"
    root = Path(__file__).resolve().parents[3]
    # On a single node the default NVLink path can otherwise bypass the RDMA fix entirely.
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        *_worker(root, dict(fp8=fp8, graph=fp8, shared=fp8, rdma_only=True, repeat=2), oracle=oracle),
    ]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    records = [record for record in records if record.get("backend") == "deepep_v1_native_real_row"]
    assert len(records) == 4, result.stdout
    assert all(record["status"] == "passed" and record["rdma_only"] for record in records)
