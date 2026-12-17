<!-- BEGIN PERCEPTRON ADDITION: explain gathered-row changes and verification. -->
# Gathered-row loading downstream

Based on upstream QuACK v0.6.1, commit `02c7f69881737731173a6a009aeb6f032e449b61`. The SM90 changes were ported from the original v0.4.1 implementation. QuACK remains Apache-2.0, with upstream notices retained and Perceptron modifications marked in the three changed package files.

Unused gathered slots read an expert-local source row rather than globally shared source row zero. A scheduled tile belongs to an expert with at least one row; `gsAIdx[min(limit_m, 1) - 1]` selects its first tile row, or its last row for a tile beyond the live extent. Tiles at most one quarter full use valid-row-only copies; denser tiles preserve the unconditional upstream copy strategy. Selection wraps the whole original K loop because CuTe closures cannot be called within dynamic control flow.

The kernel wheel isolates the fork in `nuxs_kernels.quack` and registers its Torch operators under `nuxs_quack`. vLLM still gets the public `quack-kernels==0.6.1` distribution. `nuxs_kernels.quack.NULL_EXPERT_GATHER_ABI == 1` identifies the source feature, not a GPU qualification claim. The source fingerprint changes with the modified loader, loop and feature marker. The SM100 and SM120 callers retain upstream gather behavior.

## Verification

The maintained standalone test is `tests/training/test_quack_gather_native.py`. It covers SM90 zero/quarter/just-over-quarter/full tile fills, 8 KiB source-address classes, empty weight-gradient overwrite and graph replay. Re-run on the installed source and runtime before claiming native results.

Address placement was an observed confound in gathered-load measurements; this change does not establish a hardware L2 address hash or promise a speedup for every shape. Timing comparisons must report allocation policy, tile occupancy, runtime/source IDs and adverse cases.
<!-- END PERCEPTRON ADDITION -->
