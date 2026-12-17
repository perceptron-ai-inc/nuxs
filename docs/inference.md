# Inference

All three adapters require Hopper (SM90). Install the [native dependencies](../README.md#distributed-training-and-serving)
before you prepare a layer. If the adapter cannot run your configuration, it raises
an error rather than switching to the PyTorch reference.

| Adapter | GPUs | Routed expert weights | Integration |
|---|---|---|---|
| [Local vLLM](#local-vllm) | 1 | BF16 or FP8 | Prepare fixed-capacity tensors or wrap a loaded vLLM layer |
| [DeepEP V1](#deepep-v1) | 2 or 8 | BF16 or FP8 | Install the adapter on the vLLM layer before loading weights |
| [MegaMoE](#megamoe) | 1, 2 or 8 | FP8 | Load local experts into a shared workspace |

## Common tensor and execution contract

`E` counts real experts, `T` counts tokens and `K` counts selected slots per token.
`D` is the hidden width and `F` is the intermediate width. Pass BF16 hidden rows
`[T,D]` and `E+1` logits per token. The last logit represents every logical null slot.

Store weights only for real experts. On each rank, pass `up[local_E,2F,D]` with
gate rows first and `down[local_E,D,F]`. For block128 FP8, use contiguous FP32
scales `[local_E,2F/128,D/128]` and `[local_E,D/128,F/128]`, respectively.
A real ID with zero weight stays live. See the [tensor contract](tensor-contract.md)
for the mapping from logical IDs to execution IDs.

Choose the [routed activation](tensor-contract.md#routed-activations) in `NullExpertConfig`, or pass
`--activation geglu` to any inference example. All seven gates use the same bank shapes.
Use the same activation on every rank. The published measurements use the default `swiglu`.

EP ranks own contiguous, whole experts in rank order. Even an all-null or empty source rank may have expert work from other ranks and must enter the collectives. Warm up on the intended stream before capture. Keep borrowed weights, workspaces, and groups alive until all graphs that use them are destroyed.

FP8 activation scaling differs by adapter. Select vLLM's mode **before importing it** and keep it
fixed for the life of the process. Compare each adapter with a reference that uses the same
quantization method. See [numerical requirements](benchmarks.md#numerical-requirements) for
the distinction between implementation checks and cross-precision accuracy.

## Run the same FP8 requests on either EP backend

`managed` runs a single routed layer on two Hopper GPUs on one Linux x86-64 host. Use the
native environment's `torchrun` to start both ranks and supply the rendezvous and rank variables.
The example does not start workers or change your environment. DeepEP needs DeepGEMM enabled
with ordinary FP32 activation scales, not the local adapter's power-of-two scales. Set both
variables before launch; MegaMoE selects its input scaling explicitly.

```sh
VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=0 \
  .venv-native/bin/torchrun --standalone --nproc-per-node=2 examples/inference_examples.py \
  managed --backend deepep --input-dir inputs --output-dir results
.venv-native/bin/torchrun --standalone --nproc-per-node=2 examples/inference_examples.py \
  managed --backend megamoe --input-dir inputs --output-dir results
```

Save `inputs/rank-0.pt` and `inputs/rank-1.pt` with `torch.save`. Each is a dictionary of
contiguous CPU tensors for **E256/D2048/F512/K8**, with 16 logical nulls. Both ranks must
supply the same number of requests `R` (1–16) and rows per request `T` (1–128).

| Key | Dtype | Shape |
|---|---|---|
| `up` | E4M3fn | `[128,1024,2048]` |
| `down` | E4M3fn | `[128,2048,512]` |
| `up_scales` | FP32 | `[128,8,16]` |
| `down_scales` | FP32 | `[128,16,4]` |
| `x` | BF16 | `[R,T,2048]` |
| `logits` | FP32 | `[R,T,257]` |

Inputs and logits must be finite; scales must be positive and finite. Each command creates
`results/<backend>/` and refuses to reuse it, even if empty. Each `rank-<rank>.pt` there
contains `{"output": ...}` with BF16 shape `[R,T,2048]`. For a complete input generator
and independent expected values, see the [two-rank test](../tests/inference/test_managed_ep.py).

## Local vLLM

```python
from nuxs import NullExpertConfig
from nuxs.inference.local import prepare_local

config = NullExpertConfig(E, M, K)
executor = prepare_local(config, up, down, num_tokens=T, up_scales=up_scales, down_scales=down_scales)
y = executor(x, logits)
```

Both BF16 and FP8 support `E <= 1024`, `K <= 32` and `E + M <= 2**31 - 1`, where `M` counts null slots.
`x` and the expert banks must be contiguous CUDA tensors. Pass BF16 or FP32 `logits[T,E+1]`.
Optional `expert_bias` affects selection only. BF16 weights have no scales. For FP8, both `D` and `F`
must be divisible by 128. The kernels reject 2880 rather than rounding it up.

The default configuration has no shared branch. To add one, set the mode **before**
calling `prepare_local`. Pass the branch's BF16 output `[T,D]` on every call. Unlike
training, local inference takes gate **values**, not a module. For a gated branch,
apply sigmoid to one logit per token (`gate_logits[T,1]`) on the same GPU:

```python
config = NullExpertConfig(E, M, K, shared_expert_mode="sigmoid_gated_additive")
executor = prepare_local(config, up, down, num_tokens=T, up_scales=up_scales, down_scales=down_scales)
gate = gate_logits.float().sigmoid().to(shared_output.dtype)
y = executor(x, logits, shared_output=shared_output, shared_gate=gate)
```

For an unconditional sum, set `shared_expert_mode="ungated_additive"` and pass only
`shared_output` alongside `x` and `logits`. Clone the output before the next call
if you need to keep it. Use a separate executor for each stream or concurrent caller.

`prepare_local` allocates the scratch buffers and records its kernel choices in
`executor.receipt`. It uses the dimensions below without reading a live route count from the GPU.

| Path | Static guard |
|---|---|
| Decode16 real-only sort | `T<=8`, `K=8`, alignment block 16 |
| Parallel real-only alignment | `T*K>=32768`; fall back to native alignment below this unless Decode16 applies |
| Fused BF16 GEMM1 + gate | `T<=32` or `T>=4096`; the decode/prefill tile (16/128) divides the native alignment block |
| Decode FP32 atomic GEMM2 | Fused BF16 decode, `K=8`, alignment block 16, `F*K>=D` |
| Token-grid FP8 producer | `T*K>=32768`; otherwise route-grid |
| Persistent native FP8 GEMM | `T*K>=32768`, inner width `<=896`, native grid larger than `2*SM_count` |

Local kernels round the gate to BF16 before multiplying by the value, then round the
product again. For each group of 128, the FP8 kernel rounds `max(absmax/448, 1e-10)`
up to a power of two and saturates the E4M3fn conversion. The standalone kernel writes
bytes and scales for null slots. The executor skips those writes because its second GEMM
never reads null slots. For a gated shared branch, the kernel rounds `gate*shared` to
BF16 before adding the routed result.

`prepare_local` accepts explicit weights for all seven gates. To reuse a loaded vLLM
`TritonExperts` layer, call `nuxs.inference.local.vllm.prepare_vllm_layer(native_layer, config, router_weight, num_tokens=T)`
after vLLM processes the weights but before warmup or capture. The wrapper borrows
the weights and scales. Use `SILU` for `swiglu` or `swiglu-tanh` and `GELU_TANH`
for `geglu`. Leave gates unclamped, apply route weights to outputs and keep expert
IDs in their original order. For FP8, set `VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=1`
before launch.

`RouterProjection` uses zero-row padding only for `T>=129` with an unaligned physical row count, no bias, and batch invariance off.

## DeepEP V1

The [full native environment](../README.md#distributed-training-and-serving) includes the patched DeepEP V1 Buffer. The adapter keeps vLLM's native low-latency dispatch/combine, workspace, and Triton GEMMs. The profile is **E256/D2048/F512/K8**, with native `deepep_low_latency`, MP or uni workers, and graph mode `NONE` or `FULL_DECODE_ONLY`.

In each worker, select the rank's CUDA device and call `nuxs.inference.deepep.require_native_dependencies()` before loading vLLM's DeepEP transport. This makes `nuxs_kernels.deep_ep` available under the `deep_ep` name vLLM imports. Use a fresh worker if another DeepEP implementation is already loaded.

Pass `make_deepep_routing_function(config)` to vLLM's `FusedMoEFactory` and configure `nuxs.inference.deepep.worker.NativeEPOptimizedWorker` for engine workers. The hook is instance-local; it must run after factory construction but **before** native post-load processing:

```python
from nuxs.inference.deepep import DeepEPProfile, install_before_load

install_before_load(
    native_layer.routed_experts.quant_method,
    profile=DeepEPProfile(ep_size=2, graph_mode="FULL_DECODE_ONLY", activation=config.activation),
    runner=native_layer if native_layer.shared_experts is not None else None,
    compilation=vllm_config.compilation_config,
)
```

The loaded kernel must use TP1 and DP=EP, with the EP size you requested (2 or 8).
If the sizes differ, the hook rejects the layer before replacing its transport, experts or shared runner.

If the layer has a gated shared expert, pass the whole module. Use vLLM's
unquantized method for `bf16` and its FP8 method for `e4m3_block128`. vLLM
loads the weights as usual. The adapter changes how the kernel sends tokens
and processes the live rows it receives.

Graph replay and deferred results bypass the layer's Python hooks. The NuXS worker
checks the workspace before both operations. If you run the layer yourself, call
`require_current_workspace_healthy()` from `nuxs.inference.deepep.transport`
before each call, replay or deferred result retrieval. If execution or retrieval
fails, call `mark_current_workspace_unhealthy(reason)` and re-raise the exception.

DeepEP sends each token once per distinct real expert. Combine still uses the
original IDs and weights, so duplicate selections each contribute. Null slots
have ID `-1` and zero weight.

Keep vLLM's `SILU` setting for the split gate/value layout. The adapter applies
`DeepEPProfile.activation` to live rows before quantization. For each group of
128 values it computes the FP32 scale `max(absmax, 1e-10) / 448` and divides
the activations by that scale. Set `VLLM_USE_DEEP_GEMM_E8M0=0` to avoid rounding
scales to powers of two.

```sh
VLLM_USE_DEEP_GEMM_E8M0=0 .venv-native/bin/torchrun --standalone --nproc-per-node=2 \
  examples/inference_examples.py deepep --vllm-layer --graph --shared --repeat=2
```

The example checks for finite outputs as routes change. The [distributed tests](../tests/inference/deepep/test_distributed.py) also compare outputs with a reference, count dispatched routes and check that an unhealthy workspace blocks replay.

The SDK selects NVLink in its supported single-node configuration. To exercise the CPU-assisted IBGDA fix with compatible RDMA hardware, use `--rdma-only` on the low-level example instead of `--vllm-layer`. The [DeepEP overlay](../nuxs/patches/deepep/) includes [PR 677](https://github.com/deepseek-ai/DeepEP/pull/677)'s ready-head/proxy ordering plus the GPU producer update required for NVSHMEM's quiet/barrier completion.

## MegaMoE

MegaMoE takes BF16 inputs and returns BF16 outputs. The optional shared expert uses BF16 weights.
Routed experts require block128 FP8 (E4M3fn) weights.

`nuxs-kernels` includes the pinned [DeepGEMM SM90 MegaMoE](https://github.com/deepseek-ai/DeepGEMM/tree/572557e7ae9ad5331b81a1c250f141fba2c57962) with a first projection specialized for each gate. The input quantizer uses vLLM group128 with linear FP32 scales and `eps=1e-4`. The kernel uses per64 power-of-two scaling after applying the gate and route weight.

| Profile | Topology | Admission |
|---|---|---|
| Generic complete experts | TP1, DP=EP in {1,2,8} | `E % EP == 0`, `K<=32`, `D % 256 == 0`, `F % 128 == 0` |
| Hybrid row ownership | TP2/DP1/EP2 | Generic geometry; identical ordered TP/EP groups |
| `TP8_35B` | TP8/DP1/EP8 | E256/K8/D2048/F512/shared512 |
| `TP8_397B` | TP8/DP1/EP8 | E512/K10/D4096/F1024/shared1024 |

TP8 entries require an explicit `WholeExpertTP8Profile`; these describe tensor geometries, not pretrained models. The TP8 default row limit is 16384; 32768 requires `RowLimit.BENCHMARK_32K`. Use distinct SM90 devices with full peer access, matching ordered NCCL/Gloo memberships, and the same TP input rows/routes on every TP peer.

Create one `MegaMoEWorkspace` per compatible geometry/groups. Give each `MegaMoEExecutor(workspace, source, config)` a `NaturalWeights(up_fp8, up_scales, down_fp8, down_scales)` source on that GPU. The transform consumes the source holder and packs gate/up without requantizing scales. Release external aliases and call `require_source_retired()` before loading the next layer. The executor expects logical or execution routes with FP32 scores, distinct real IDs per token, and zero null scores. Value assertions run asynchronously on device, including replay.

Each TP source rank stages `max(1, ceil(T/TP))` contiguous rows. `stage_owned_rows` pads
hidden rows and scores with zeros. It uses the first null ID, `E`, for `LogicalRoutes`
and `-1` for `ExecutionRoutes`. A real ID with zero weight stays live. Gather outputs in
rank order and trim to `T` rows.

If you pass `out` to `stage_owned_rows`, use contiguous buffers that do not overlap
each other or the inputs. For a strided input, the overlap check includes gaps
between elements. Add a replicated shared expert's output to each rank's rows
before the gather. For a sharded shared expert, sum only the shared contribution
across ranks and add it to the gathered output. Summing the routed output again
would count it once per rank.

For graph capture, create the workspace on a non-default CUDA stream. Use that
stream to load layers, warm up `run(hidden, routes)`, capture and replay.
Call `graph = MegaMoEGraph(workspace, run, hidden, routes)` after warmup.
Update inputs in place before `graph.replay()`. Replacing a tensor leaves the
graph pointing at its old address. Clone any results you need to keep before
the next replay overwrites them.

The workspace retains the graph, hidden states, route IDs and weights until
`graph.close()` synchronizes and resets the graph. Keep any other tensors that
`run` reads alive yourself. On every rank, close graphs first, then layers.
Close the workspace collectively before you destroy the groups you created.
After a native failure that leaves device state unknown, do not reuse the
resources. They stay allocated until the process exits.

```sh
.venv-native/bin/torchrun --standalone --nproc-per-node=2 \
  examples/inference_examples.py megamoe --layers 1
.venv-native/bin/torchrun --standalone --nproc-per-node=2 \
  examples/inference_examples.py megamoe --profile tp2 --shared-layout tp_sharded --graph
.venv-native/bin/torchrun --standalone --nproc-per-node=8 \
  examples/inference_examples.py megamoe --profile tp8-397b --rows 32768 --row-policy benchmark32k --graph
```
