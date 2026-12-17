# Derived from the pinned Moonshot AI source where applicable; see LICENSE.
# Downstream regions are marked below.


# ============================================================
# Bit widths for the packed int32 dedup encodings (single source of
# truth for planning / dispatch kernels and tests).
# ============================================================
# 2^7 = 128, which is enough for current mainstream EP settings
RANK_BITS = 7
# Topk up to 32 uses a single b32 kmask; KIDX_BITS is wider so the packed
# kidx field keeps room for future non-bitmask encodings.
KIDX_BITS = 7

# Number of dedup-builder warps per dispatch CTA. The builder's chunk scans
# are latency-bound with a single warp (one dependent-load chain per SM);
# splitting each CTA chunk over several warps divides that wall time so the
# structure generation hides under the dispatch NVLink transfer. The exposed
# tail flattens out beyond a few warps, so 4 is the sweet spot.
DEDUP_BUILDER_WARPS = 4
# =====================================================================
# BEGIN PERCEPTRON CHANGE
# Reserve a null-route sentinel distinct from the negative duplicate
# encoding.

# Logical null routes need a value that cannot collide with MoonEP's negative
# duplicate encoding (-raw_dst - 1).
INACTIVE_ROUTE = -(1 << 31)
# END PERCEPTRON CHANGE
# =====================================================================
