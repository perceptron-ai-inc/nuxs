# Tensor contract and semantic core

NuXS provides a PyTorch reference and an optional Triton CUDA router. Select the backend
explicitly. Importing `nuxs` does not load Triton, initialize a process group
or patch another package. A request for a native backend never falls back to PyTorch.

## Configuration and IDs

`NullExpertConfig` is immutable. Pass `E` real experts, `M` logical null slots
and `K` selections per token. All three must be positive integers and `K <= E+M`.

```python
config = NullExpertConfig(
    E,
    M,
    K,
    score_function="softmax",
    route_scale=1.0,
    shared_expert_mode="absent",
    uses_expert_bias=False,
    activation="swiglu",
)
```

`route_scale` can be any finite number, including zero or a negative value.
The ID determines whether a route runs. Choose `absent`, `ungated_additive`
or `sigmoid_gated_additive` for the shared branch. The [activation](#routed-activations)
applies only to routed experts.

* Physical logits: floating `[T,E+1]`, with the last column the shared null logit.
* Logical choices: real IDs `0,...,E-1` and tied null IDs `E,...,E+M-1`.
* `LogicalRoutes(weights, expert_ids)` retains selected logical IDs, including distinct null slots.
* `ExecutionRoutes(weights, expert_ids)` uses `-1` and zero weight for inactive slots. Both types require matching
  `[T,K]` tensors, floating weights, int32/int64 IDs and one device; construction does not inspect device values.
* `to_execution_routes(routes,E)` explicitly changes every non-real ID to `-1` and its weight to zero. A real ID with an exactly zero weight is retained. Lowered routes must not be supplied to the logical auxiliary objective.
* `MoEOutput(output, router_statistics=None)` carries the expert output. With `collect_router_statistics=True`,
  training backends also return `RouterStatistics` with counts, probabilities, log partitions, and the logical
  expert count. Counts are nondifferentiable; probabilities and log partitions retain their autograd edges.
  Reference and MoonEP use one column per logical slot; fused training uses real columns plus one collapsed null
  column as described below. Compute losses separately with `auxiliary_losses_from_statistics`.

Check logits and bias for finite values before you start routing. Reading values
back from CUDA on every call would synchronize the GPU, so the router checks
shapes, dtypes and configuration only. Offline initializers also check values.

## Selection and task weights

Write real logits as `r[t,i]` and the physical null logit as `n[t]`. The literal reference expands

`ell[t] = [r[t,0], ..., r[t,E-1], n[t], ..., n[t]]`

with exactly `M` null entries. Softmax probabilities have normalizer

`Z[t] = sum_i exp(r[t,i]) + M exp(n[t])`.

For sigmoid, rank `sigmoid(ell[t,j])` from highest to lowest. For unbiased softmax, rank logits directly.
Softmax preserves their order, but tiny probabilities can round to the same value.
Break exact ties by lower logical ID, so real experts precede nulls. For softmax, compute the real
weights from the selected real logits with stable exponentiation. This avoids normalizing
probabilities that may have rounded to zero.

If `uses_expert_bias=True`, the required supplied bias is floating `[E]` on the logits device. Add it to **real selection scores only**, never task weights or null scores. The null choices still share exactly one score; independent per-null biases are outside this contract. Bias-only selection has no task derivative. The native selector implements this score-aware path rather than treating biased selection as logit selection.

For one token, let `S` be the selected real IDs and `a_i` the unbiased softmax or sigmoid
score for expert `i`. If `A = sum_{j in S} a_j` is positive, normalize before scaling:

`q_i = a_i / A` and `w_i = route_scale * q_i` for `i in S`.

Softmax cancels `Z` and subtracts the largest selected real logit before exponentiation.
Sigmoid uses FP32, or FP64 for double-precision reference inputs. A single selected
real route with a positive score gets exactly `route_scale`. Selected nulls always have
zero weight.

If `S` is empty or all selected sigmoid scores underflow to zero, return zero weights
without dividing by `A`. Real IDs remain live even when their weights are zero.

The reference keeps FP64 inputs in double precision and promotes FP16 and BF16 to FP32.
The native router accepts FP16, BF16 or FP32 logits and returns FP32 weights and int32 IDs.
Small differences in floating-point math can change the ranking near a tie. Test with
the shapes and runtime you plan to use.

### Task VJP

Let `g_i = ∂L/∂w_i` be the gradient with respect to the returned weight. For `A > 0`,
away from selection boundaries, the softmax derivative for `i in S` is

`∂L/∂r_i = route_scale * q_i * (g_i - sum_{j in S} q_j g_j)`.

For sigmoid, multiply this expression by `1 - sigmoid(r_i)`. A zero `route_scale` makes
the derivative zero. With one selected real route of positive mass, `q_i = 1`, so the
weighted mean equals `g_i` and the derivative cancels. When `A = 0`, the task gradient
is zero without evaluating `q`.

The task gradient does not pass through selection or the null logit. With zero or one
selected real route, the native VJP skips gradient loads, so invalid values in null slots
or unused storage cannot enter the reduction. Auxiliary gradients are independent of
this shortcut. Native autograd supports first-order derivatives only. Use the reference
for higher-order derivatives.

## Exact auxiliary objectives

Both losses use softmax over all `N=E+M` logical slots, even if you use sigmoid
to select experts. Let `p[t,j]=exp(ell[t,j])/Z[t]` and let `c_j` count how often
the batch selects logical ID `j`. Gradients do not flow through the counts.
The helper returns the unweighted balancing loss:

`L_balance = N * sum_j (c_j/T) * mean_t p[t,j]`.

There is **no division by K**. For uniform probabilities this loss equals `K`, not one. External training code supplies its chosen balancing coefficient. Since each null copy has the same probability `p_null[t]`, the compressed equivalent is

`N * (sum_real_i (c_i/T) mean_t p_real[t,i] + (c_null_total/T) mean_t p_null[t])`.

`p_null` here is the probability of **one logical null**, not the aggregate null mass. Replacing it with `M*p_null` would multiply the null contribution incorrectly. The router z objective is

`L_z = mean_t (log Z[t])^2`.

For an empty batch, both losses are zero and stay connected to autograd.
`auxiliary_losses(logits, routes, config)` expands all logical slots in PyTorch.
For large `M`, use `auxiliary_losses_from_statistics` with the compressed statistics
from fused training. It also accepts full logical statistics and never reruns routing.

For the collapsed physical null logit, if `h_i` are derivatives to real probabilities and `h_n` is the derivative to one stored per-null probability, the compressed probability VJP is

`dot = sum_i p_i h_i + p_null h_n`,

`dL/dr_i = p_i (h_i-dot)`,

`dL/dn = p_null h_n - M*p_null*dot`.

The z-loss adds `2 log(Z)/T * p_i` to each real logit gradient and
`2 log(Z)/T * M*p_null` to the physical null logit gradient. The factor `M`
comes from summing the derivatives of the tied slots. Even when every route
is null, auxiliary losses and weight decay can still update the router.

## Natural expert banks

Training and inference accept gate/up `[local_E,2F,D]` in `[gate;value]` order and down `[local_E,D,F]`.
`local_E` is the number of experts stored on this rank, not necessarily the router's global `E`.
`expert_bank_shape(up, down)` in `nuxs.weights` validates that layout and returns the local geometry
without reading tensor values or taking ownership. Native FP8 scale tensors are contiguous FP32 on the bank device,
with shapes `[local_E,2F/128,D/128]` and `[local_E,D/128,F/128]`; dimensions must divide exactly.
Each adapter still owns its device and profile limits, quantization policy, packing, and parameter lifetime.

## Routed activations

The first projection produces gate `g` and value `v`. Choose one name from `GATED_ACTIVATIONS` when preparing the layer. This does not affect route selection or the shared branch.

| `activation` | Input to the down projection |
|---|---|
| `swiglu` (default), `swiglu-tanh` | `g * sigmoid(g) * v` |
| `swiglu_oai`, `swiglu_oai-tanh` | `g * sigmoid(1.702 * g) * (v + 1)`, without clamping |
| `reglu` | `relu(g) * v` |
| `geglu` | `gelu(g, approximate="tanh") * v` |
| `glu` | `sigmoid(g) * v` |

The `-tanh` variants evaluate `sigmoid(z)` as `(1 + tanh(z / 2)) / 2`. They can round differently from the sigmoid forms. The interface accepts names, not Python callables.

## Explicit expert reference and BF16 rounding

`gated_experts(x, up, down, routes, E, activation=config.activation)` expects `x[T,D]`, `up[E,2F,D]` storing `[gate;value]`, and `down[E,D,F]`. Inputs and expert tensors share a floating dtype/device. It loops over real IDs (including zero-weight routes), applies each expert and combines the original selected slots. Negative and logical-null IDs do not execute experts. No shared branch or residual is implicit.

The reference's observable rounding order is:

1. Up GEMM returns activation dtype.
2. Evaluate the gate in FP32 (FP64 for a double oracle) and cast to activation dtype.
3. Multiply by `v` (`v + 1` for the OAI variants) and round to activation dtype again.
4. Down GEMM returns activation dtype.
5. Multiply by FP32 route weights and sum slots in FP32 (FP64 for a double oracle), then cast output once to activation dtype.

The BF16 reference rounds the gate and product separately. Fused native kernels need not be bitwise identical. All-null outputs are exactly zero and unused expert banks receive defined zero reference gradients.

## Native compressed selector and metadata

Call `nuxs.routing.route(logits, config, expert_bias=None, backend="triton")` with finite inputs of a
supported dtype. The native selector requires CUDA, Triton, `E <= 1024`, `K <= 64` and `E + M <= 2^31 - 1`.
Use `backend="reference"` to select the reference implementation. Unsupported backends raise an error.

Warm up routing and metadata before CUDA graph capture so imports and JIT compilation finish first.
The native path keeps route counts on the GPU. It allocates neither a tensor with one entry per logical
null nor buffers whose size depends on the number of live routes.

`make_live_metadata(weights, expert_ids, E)` returns a `LiveRouteMetadata` named tuple:

1. `compact_scores`: length `T*K`, live scores in original token/slot order.
2. `expert_offsets`: int32 `[E+1]`, exclusive expert-grouped offsets.
3. `gather_indices`: expert-grouped row -> source token.
4. `scatter_indices`: expert-grouped row -> token/slot-compact row.
5. `reverse_scatter`: token/slot-compact row -> expert-grouped row.
6. `token_offsets`: int32 `[T+1]`, exclusive compact offsets per source token.

The buffers have room for `T*K` routes. Only the first
`A=expert_offsets[E]=token_offsets[T]` entries of the route arrays are live.
Read only `[0,A)` on each replay. The rest may contain uninitialized data or
routes from a previous batch. Backward masks nulls and ignores the unused tail,
even if its gradients contain NaNs. Empty batches have zero offsets.

A real ID stays live even when its weight is zero. The GPU histogram counts real
IDs, so the null count is `T*K` minus the sum of the real counts. Prefix scans
and a deterministic sort within each tile preserve duplicates and group order.
Counts and offsets are int32 tensors on the GPU.

The native selector accepts strided logits. Metadata construction uses contiguous
copies of CUDA scores and IDs when needed. It requires `E <= 1024`, `K <= 64`
and `T*K <= 2^31 - 1`. Tests check score arithmetic separately from metadata
layout. Use the CPU implementation to check small examples; the GPU path never
switches to it automatically.

## Initializers and calibration

Supply real router weights as tensors. For calibration, use separate fitting and held-out activations.

* `mean_null_row(W)` returns FP32 `[1,D]` on `W.device` using the mean over real rows.
* `quantile_null_row(W, quantile=0.5)` returns the coordinatewise median in FP32. Use
  `quantile=0` for the minimum. The function interpolates linearly between adjacent
  values for quantile levels in `[0,1]`.
* `scaled_min_null_row(W,scale)` is exactly `scale*quantile_null_row(W,0)`, with one finite scalar for the entire row. Negative scale reverses coordinate signs; zero returns a zero row.

With mixed-sign activations, increasing the weight quantile can raise one token's
null logit and lower another's. Scaling the minimum row has the same limitation.
Neither method fixes how many real experts a token selects.

`fit_calibrated_null_row(W, fit_X, config, target_real_routes, check_activations=check_X)`
returns `CalibrationResult(null_row, report)`. Run it outside CPU autocast.

1. Supply nonempty, finite floating-point weights `[E,D]` and fitting activations
   `[N,D]` with `N >= D`. Choose a feasible integer target `R` and disable expert bias.
2. The fitter moves the inputs to CPU FP32, computes `fit_X @ W.T` and rejects overflow.
3. It sorts each token's real logits in descending order and sets
   `y_t=(r_sorted[t,R-1]+r_sorted[t,R])/2`.
4. It solves `min_w ||float64(fit_X) w - float64(y)||_2` without regularization.
   It uses the CPU SVD solver (`gelsd`). NuXS requires full column rank `D`
   and rejects a rank-deficient fit rather than accepting a minimum-norm solution.
5. It returns a finite FP32 row `[1,D]` on CPU. Convert it to your router's dtype and device.

For midpoint fitting, choose an integer `R` with `max(1, K-M) <= R < min(K, E)`.
The midpoint needs real logits at ranks `R` and `R+1` (counting from 1). The remaining
`K-R` slots must fit at least one null and at most `M`. For `E=8`, `K=4` and `M=2`,
the valid targets are 2 and 3.

Least squares does not guarantee exactly `R` real routes per token. Ties favor real
experts, and changes to earlier layers can shift the input distribution.

The report records tensor shapes, dtypes, conversions and hashes. Each hash covers the original dtype,
shape and contiguous bytes. It also includes the solver, rank and singular values.

The `fit` and optional `check` entries are `CalibrationStatistics` dictionaries.
They record midpoint residuals, margins, the real-route histogram and the fraction of tokens
that hit the target. Use `route_statistics` to evaluate a row independently
on held-out data. Run calibration and reporting outside CPU autocast to keep
the matrix products in FP32.
Check the native BF16 router separately.

### Runnable synthetic and supplied-tensor example

From an installed checkout:

```sh
python examples/training_examples.py initialize --output demo-null-row.pt
python examples/training_examples.py initialize --weights real.pt --fit fit.pt --check check.pt --output null-row.pt
```

Each command saves the fitted row to `--output` and prints the report it writes to
`<output>.json`. Both paths must be unused. For example, the second command needs
`null-row.pt` and `null-row.pt.json` to be absent.

Each input file must contain one tensor, not a checkpoint dictionary. The loader uses
`weights_only=True`. The synthetic example uses seed `42`, eight real experts, width four,
`K=4`, `M=8` and target two. It fits on rows `[0,128)` and checks on rows `[128,192)`.
