# Benchmarking NuXS

## Choose a comparison

| Question | What to run | What to compare |
|---|---|---|
| How much does skipping expert work save? | [`fused-train`](#reproduce-the-h100-results) | NuXS with eight real routes per token vs four at the same token count |
| What does dropping null routes save in local inference? | `bf16-decode`, `bf16-prefill`, `bf16-long-prefill`, `fp8-decode` or `fp8-prefill` | NuXS vs literal vLLM execution at the same precision |
| Does the fused shared-expert combine help? | `gated-combine` | Preallocated fused kernel vs CUDA BF16 multiply then add |

Use the Torch reference to check numerical results, not as a speed baseline. The
[`layer` command](../benchmarks/runner.py) checks a single fixture; `paired` measures time.
Run the commands below from a repository checkout. The benchmark scripts are not part of the wheel.

## Paper results

The figures in this section come from
[*NuXS: Efficient Execution of Adaptive-Compute MoEs*](https://papers.perceptron.inc/nuxs_adaptive.pdf).
The paper used its own training and serving stack. The commands below benchmark individual
layers in this checkout; they do not reproduce the paper’s training runs.

### Continued training

The paper compares three routing policies during 1,000 steps of continued training on
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0).
Compare policies **within** each group: the second group changes both expert parallelism
and compilation. Each number comes from one run per policy and group.

| Execution | Policy | Next-token training loss | Real experts/token | Packed positions/s |
|---|---|---:|---:|---:|
| Eager, no EP | Fixed top-8 | 0.457164 | 8 | 21,499.8 |
| | Fixed top-4 | 0.474197 | 4 | 22,790.8 |
| | Adaptive | 0.456108 | 4.0949 | 22,330.8 |
| Compiled, MoonEP | Fixed top-8 | 0.472773 | 8 | 23,381.6 |
| | Fixed top-4 | 0.492343 | 4 | 23,329.0 |
| | Adaptive | 0.472618 | 4.1497 | 24,313.3 |

Loss and route counts average steps 901–1,000. Across **all** 1,000 steps the eager
adaptive run averaged 4.6285 real assignments per token, so it used 42.1% fewer than
top-8 but more than fixed top-4. Throughput counts global packed positions including
padding over steps 6–999, with data loading included. The plot below instead shows
100-step means and throughput **per GPU**. The eager adaptive run processed 3.87% more
positions/s than top-8 but fewer than top-4. These are not kernel speedups.

![Training loss, real experts per token and throughput per GPU over 1,000 steps](figures/training-dynamics.png)

### Inference across layer shapes

The paper first timed a single layer on one H100 80 GB with 256 real experts, 256
logical nulls, hidden width 2,048, expert width 512, top-8 routing and a gated shared
expert. At 16, 256, 4,096 and 16,384 tokens, dropping four routes per token saved
34.1–39.6% of FP8 forward time and 39.3–43.6% of BF16 forward time. CUDA graph replay
included routing, any input quantization, both expert branches and their combination.
The standalone training benchmark below uses **32**, not 256, real experts.

At 4,096 and 16,384 tokens, the paper’s serving layers realized a median **87–90% of
the ideal time saving in FP8** and **91–95% in BF16**. The sweep covers 73 shapes
with top-k ≥ 2, including dimensions from 11 public models, not full model deployments.
Each layer has a gated shared expert. Unsupported shapes are omitted, not imputed.

![Fraction of ideal savings realized with half of assignments null, by shape and token count](figures/sweep-share-grid.png)

Each point compares **50% null assignments against all-real routing on the same optimized
layer**. Divide the measured fraction of time saved by the fraction of FLOPs removed,
including the router and shared expert in the denominator. For example, saving 39.2% of
time against a 43.6% FLOP reduction realizes 90% of the ideal, not a 90% latency reduction.

## Reproduce the H100 results

We ran the [BF16 training benchmark](../README.md#layer-time-on-one-h100) on one H100 80 GB HBM3
with Torch 2.13.0, CUDA 13.0, Triton 3.7.1 and the pinned QuACK build. The synthetic layer has
hidden width 2,048, expert width 512, 32 real experts, 32 logical nulls and top-8 routing.
`all_real` sends each token to eight real experts. `half_real` sends **each token** to four real
experts and four nulls. The default `hot` placement uses the same leading experts for every token.

Both workloads include a shared expert and use CUDA graph replay.

| Tokens per GPU | 8 real, training | 4 real, training | Training time saved | Forward-only time saved |
|---:|---:|---:|---:|---:|
| 1,024 | 0.615 ms | 0.502 ms | 18.3% | 24.6% |
| 4,096 | 1.765 ms | 1.267 ms | 28.2% | 33.8% |
| 16,384 | 6.508 ms | 4.419 ms | 32.1% | 37.3% |

We timed `all_real` and `half_real` in separate runs for each token count, once for
forward only and once for forward plus backward. We used the [median NuXS time](#read-the-result)
from each run to calculate the savings. The `fused-train` command below now measures both
workloads in one plan.

Start with the [Hopper prerequisites](../README.md#native-setup-on-hopper) and install the training profile:

```sh
make setup-training
```

On an idle GPU, run the following in Bash. Each invocation saves the exact plan and a separate
JSON report. Use a fresh output directory for each campaign.

```bash
set -e
mkdir results
runner() { .venv-native/bin/python benchmarks/runner.py "$@"; }
measure() {
  local tokens=$1 stage=$2
  local name="results/fused-train-$tokens-$stage"
  shift 2
  runner preset fused-train --tokens "$tokens" --route half_real --placement hot \
    --timing cuda-graph "$@" --output "$name-plan.json"
  runner paired --plan "$name-plan.json" --output "$name-result.json"
}
for tokens in 1024 4096 16384; do
  measure "$tokens" train
  measure "$tokens" fwd --forward-only
done
```

`fused-train` defaults to 4,096 tokens per GPU and forward + backward. `--forward-only`
runs under no-grad and omits the losses as well as backward. Subtracting those two times does
not isolate the backward kernels.

### Read the result

`fused-train` times NuXS twice in the same plan. The baseline always runs `all_real`.
`--route` selects the candidate workload and defaults to `half_real`. The weights and seeds
match; the fixture changes the input coordinates that control routing.

`comparison.saving_pct` is `100 × (1 − candidate / baseline)`. Positive means the candidate
took less time. The `arm_median` estimator takes the median over rounds for each process and
seed, then the median of those six values per arm. `comparison.arm_timings.<arm>.warm_median_gpu_ms`
is the median across all timing windows for that arm. The two medians can differ.

### Vary the workload

Use `--placement spread` to rotate the active experts. At 4,096 tokens the same training comparison
saved 26.6% with spread placement. To include eager dispatch, use `--timing execution-only`:
the 4,096-token all-real and half-real NuXS runs then both took about 4.24 ms. Give modified plans
new filenames. For other routing patterns try `all_null` or `mixed` (repeating 0, 1, 2 and 8 real
experts at top-8).

Local inference needs the [full native profile](../README.md#distributed-training-and-serving).
Set the [FP8 mode](inference.md#local-vllm) before importing vLLM:

```sh
uv run --frozen --group cpu python benchmarks/runner.py presets
export VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1
.venv-native/bin/python benchmarks/runner.py preset fp8-prefill --route half_real --placement spread \
  --fresh-jit --output fp8-prefill-plan.json
.venv-native/bin/python benchmarks/runner.py paired --plan fp8-prefill-plan.json --output fp8-prefill-result.json
```

## Timing and numerical checks

Each preset runs two fresh processes with seeds 42, 2026 and 55555. After checking outputs and
any gradients, each worker warms up for 20 iterations and times 24 rounds of five executions per
arm, alternating which arm runs first. GPU events measure device time; the report also records
host time through completion. A pass requires native execution, complete samples, at most 20%
spread between start ratios and no more than 5% regression. **Passing does not imply a speedup.**

Choose the timing boundary when creating the plan. `gated-combine` has a fixed kernel boundary.

| `--timing` | Included in every warm replay |
|---|---|
| `cuda-graph` (training default) | Replay of one captured layer call. Includes routing, experts, any shared branch and, in training, loss and backward. No Python dispatch of individual operations or diagnostic snapshots. |
| `execution-only` | The same layer computation in eager mode, including gradient reset for training. No diagnostic snapshots or gradient layout conversion. |
| `end-to-end` (local default) | Eager execution plus owned output, objective and gradient snapshots in the common comparison layout. |

The training workloads intentionally produce different results. Before timing, each must
match its own PyTorch reference for outputs, auxiliary losses and any gradients. CUDA graph
replays must also match the same workload in eager mode. Capture, checks and warmup are
outside the measured windows. No timing includes an optimizer step.

The report separates setup time from the first call. Use `--fresh-jit` to give
each worker its own caches. The report measures PyTorch allocations and total
device memory separately. Subtracting one from the other does not give a peak
for either arm.

Workers reject changes to the package, benchmark helpers, installer, lockfile,
project metadata, native overlays or execution settings recorded in the plan.
Controls check installed `.py`, `.json` and `.so` files against SHA-256 hashes
from the pinned upstream artifacts. They do not trust the installation's own
`RECORD`. The local control also records the hash of each vLLM binary it loads.
These checks cannot control GPU clocks or contention and do not cover JIT output.

### Numerical requirements

`compare_observations` requires matching fields, shapes, devices and dtypes. Nonfinite values
fail. Compare the same quantization, scales, rounding, accumulation and storage conventions:

- **BF16:** compute L2 norms in FP64. Each gradient must satisfy
  `error_norm <= 0.01 * reference_norm`. A zero reference therefore requires a zero gradient.
  Outputs and loss values allow an additional `1e-6` of absolute error. Applying that allowance
  to gradients could hide a missing backward result when the loss is averaged over many tokens.
- **FP8 components:** relative L2 must be at most 5%, and each absolute error at most
  `0.02 + 0.05 * abs(reference)`. A zero reference requires exact zeros. Comparing FP8 to BF16
  measures a change in numerical method, not whether the FP8 implementation matches its specification.
- **Exact checks:** IDs, counts, same-producer bytes and scales, and required empty-bank overwrites
  must match, including signed zeros for byte comparisons. Select `producer_gate`'s `power_of_two`
  argument for the producer: local FP8 uses power-of-two FP32 scales; ordinary DeepEP uses `/448`.
- **DeepEP:** selected tokens must match in token-equivalence checks. Selected log-probability
  differences are reported separately.

To check a single native layer without timing it:

```sh
.venv-native/bin/python benchmarks/runner.py layer --backend fused --device cuda \
  --D 2048 --F 512 --E 32 --M 32 --K 8 --T 16 --training
```

Read `check` alongside `status`. A `numerical` check compares the layer with PyTorch.
If `reference_only` is true, both runs use PyTorch. For `local-fp8`, `execution` checks
the output shape, BF16 dtype, device and finite values. An all-null batch without a
shared expert must return exact zeros. Passing this check says nothing about FP8 accuracy.

For a same-precision FP8 comparison with vLLM, run `fp8-decode` or `fp8-prefill`.
Paired reports label `comparison.check` as `performance` and include the numerical
checks for each start.

### Patched QuACK numerical regression

On Hopper with the [shared native environment](../README.md#native-setup-on-hopper):

```sh
NULL_EXPERT_RUN_NATIVE=1 .venv-native/bin/python \
  -m pytest tests/training/test_quack_gather_native.py -q
```

The 18 cases cover tile fills, source-address alignment, gathered forward results, finite
gradients, zero overwrite for empty banks and CUDA graph replay with poisoned output buffers.

### Run performance comparisons under pytest

Run the six training and inference layer presets on an idle GPU:

```sh
VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1 NULL_EXPERT_RUN_PERFORMANCE=1 \
  .venv-native/bin/python -m pytest -m performance tests/benchmarks
```

Use `-k fp8-prefill` to select one preset and `--basetemp` to keep the plans and reports.
For `gated-combine` or a custom plan, run `benchmarks/runner.py paired` directly.

To check active → all-null → active transitions, set `NULL_EXPERT_RUN_NATIVE=1`
and run `tests/benchmarks/test_layer.py`. Use `-m cuda -k 'neighbor and fused'`
for training or `-m cuda -k 'neighbor and local'` for inference with the FP8
settings above.

Run the 4,096-token out-of-memory diagnostic only on an exclusive GPU. Set
`NULL_EXPERT_TEST_HISTORICAL_OOM=1` and select `-m 'cuda and historical'`.

## Known limits

### BF16 training gradients

In the BF16 sweep at `D=2048`, `F=512`, only checks that changed routes between CUDA graph
replays exceeded the tolerance. The [recorded gradient errors](bf16-gradient-errors.csv)
were finite but exceeded `0.01 * reference_norm + 1e-6`. The table shows the range of
`error_norm / reference_norm` for those checks, not the percentage of tokens or runs that failed.

| Real experts | Top-k | Gradient | Relative L2 error |
|---:|---:|---|---:|
| 32 | 10 | Router weights | 1.017–1.023% |
| 32 | 16 | Layer input | 1.382–1.386% |
| 64 | 16 | Router weights | 1.109–1.200% |
| 128 | 16 | Router weights | 1.063–1.135% |
| 160 | 16 | Router weights | 1.141–1.260% |

The sweep excluded each entire geometry, including cases without a recorded overage.
These records do not show forward errors or establish a cause. BF16 rounding and
accumulation order are hypotheses, not diagnoses.

### Memory and inference

- The historical backward out-of-memory cases are separate. Retrying them with synthetic
  inputs does not recreate the original paired graph schedule.
- **Memory.** An earlier paired D7168/F2048/E384/K8 comparison required about 94.93 GiB before
  activations and workspaces. That estimate includes both arms, not NuXS alone.
- **Inference.** Check [local FP8 alignment requirements](inference.md#local-vllm) before running
  a new shape. A trained-weight MegaMoE comparison failed its original 1% threshold. A separate
  397B model comparison produced different tokens.

## Local inference controls

[`bf16_control` and `fp8_control`](../benchmarks/bench_local_control.py) use the same input, real
weights, scales and optional shared branch as the NuXS inference layer. They expand the tied
null router row into `M` physical rows and allocate `M` separate zero banks. All selected IDs,
including zero-weight real IDs and null IDs `E` through `E+M-1`, reach vLLM's public
`fused_experts` with `global_num_experts=E+M`, `expert_map=None`, SiLU and output-side weighting.
The physical bank count can change the native tile choice.

FP8 preparation recovers the real E4M3FN bytes from the fixture's BF16 reconstruction and
power-of-two scales, rejecting any lossy round trip. Zero banks use FP32 block scales of one.
BF16 zero banks use ordinary BF16 zeros. Both controls run the shared expert and gate even
when every routed slot is null.

Use the pinned vLLM 0.27.1 stack on SM90 with positive `T`, BF16 inputs, `D,F` divisible by
128 and `K<=32`. FP8 requires power-of-two group128 activation scales. Keep weights and tuning
fixed. Preparation excludes bank expansion, byte recovery and dependency setup from timing.
Each call includes routing, native expert execution, vLLM's usual workspace allocation and
any shared branch. Only `end-to-end` includes the output clone.

Run the local integration tests with the full profile:

```sh
NULL_EXPERT_RUN_LOCAL_CONTROL_CUDA=1 VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1 \
  .venv-native/bin/python -m pytest -q -m 'cuda and integration' tests/inference/local/test_control_native.py
```

The tests check real bank values, scales, IDs, task weights and exact all-null behavior.
BF16 also has a pointwise guard. FP8 graph replay must match the same FP8 eager execution
bit for bit, including transitions between empty, mixed and populated routes. Keep the arm
and its tensors alive until graph destruction. These replay checks are separate from local
inference timings, which use eager execution. An all-null batch still has `T>0`.

## Custom plans

Start with a generated plan. `baseline` and `candidate` are `module:callable` factories that
accept `(profile_dict, device)`. Each arm implements `run() -> dict[str, Tensor]` and
`execution_receipt() -> dict`. For eager execution-only timing, `run()` must snapshot the same
`execute()` used for warmup and timing. CUDA graph timing is limited to the `fused-train` pair.
Set the source pins, runtime, timing boundary, schedule, budgets and `max_resident_bytes` before
running. A distributed factory owns process groups and graph lifetimes.

## Development setup

The [Hopper installer](../README.md#native-setup-on-hopper) runs with Python 3.12 and uv 0.9.0
from its inline script metadata. `--no-config` lets a different host uv version start the
script. The inner `uv sync` still uses the root `pyproject.toml` and `uv.lock`.
It applies the checked-in overlays to pinned upstream sources without modifying the upstream checkouts.
These build inputs are not bundled in the library wheel. `make setup-training` installs a
local `+training` build of `nuxs-kernels` with only the QuACK overlay. The full profile
installs Torch first and builds the native extensions against its ABI. It adds CCCL headers and link-only aliases without changing
system packages or putting CUDA stubs on the runtime library search path. Set `CUDA_HOME` only
to select another CUDA 13.0.88 toolkit. DeepEP builds against pinned NVSHMEM; DeepGEMM uses CUTLASS and fmt
from its pinned Git revision.

Run `.venv-native/bin/python -P setup_native.py preflight --profile training` for a training-only environment,
or omit `--profile training` to check the full native environment.
Preflight checks runtime compatibility, not GPU correctness.

### Local pip install

On the build host, use the [full Hopper setup prerequisites](../README.md#distributed-training-and-serving).
If the host exposes CUDA 12 by default but provides NVIDIA’s CUDA 13 forward-compatibility
libraries, select them before building or running NuXS. For example, on a Hopper host with
`cuda-compat-13-0` installed:

```sh
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

From the repository root, export to a **new** directory:

```sh
uv --no-config run setup_native.py install --profile all --wheel-dir dist/wheels
```

The directory contains two wheels: the portable `nuxs` package and a CPython 3.12
`nuxs-kernels` build for Linux x86-64 (glibc 2.34+). The latter contains the patched
QuACK, MoonEP, DeepEP and DeepGEMM implementations under `nuxs_kernels`. It doesn't
replace vLLM's `quack-kernels` dependency or register operators in its Torch namespace.

`auditwheel` checks the Linux ABI. Torch, CUDA and NVSHMEM shared libraries come from
the installed dependencies and the host driver. The export checks the licenses, payload
and DeepEP's exported symbols. These checks do not grant permission to redistribute
the [NVIDIA portions](../THIRD_PARTY_NOTICES.md#nvshmem-in-the-deepep-extension).

Copy both wheels to a compatible Hopper host. In a fresh Python 3.12 environment:

```sh
PIP_FIND_LINKS=/path/to/wheels python -m pip install 'NuXS[all]'
python -m pip check
```

Keep PyPI enabled for public dependencies. In a source checkout, `'.[all]'` selects the
local project instead of the NuXS wheel, but still needs `--find-links` for `nuxs-kernels`.
Pip does not read `[tool.uv.sources]`. Once both wheels are published, the same install
command works without `PIP_FIND_LINKS`.
