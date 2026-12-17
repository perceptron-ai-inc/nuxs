# Maintained QuACK source

NuXS uses QuACK v0.6.1 at Git revision `02c7f69881737731173a6a009aeb6f032e449b61`.
[The installer](../../../setup_native.py) checks the archive’s SHA-256, applies the files in
[`overlay/`](overlay/) and writes the result to the ignored `source/` directory.

- The kernel wheel installs the fork as `nuxs_kernels.quack` with gathered-load ABI 1.
- The SM90 overlays retain the gathered-load changes originally developed on v0.4.1.
- License: Apache-2.0, retained in [`LICENSE`](LICENSE) and `source/LICENSE`. The repository's BSD-3-Clause license does not replace upstream terms.

Preflight checks the gathered-load ABI marker. QuACK's source-derived JIT cache identity remains in use.

On an H100, we compared the patched and upstream kernels in 18 cases covering tile fill and source alignment.
