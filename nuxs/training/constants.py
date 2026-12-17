"""Native training limits, kernel geometry and known numerical issues."""

PROJECTION_ALIGNMENT = 128  # Hidden and intermediate widths tile the native GEMMs.
QUACK_GATHER_ABI = 1
FUSED_MAX_EXPERTS = 4096  # Width of the CuTe top-k selector.
FUSED_MAX_TOP_K = 128
TOPK_VECTOR_BITS = 128
ROUTER_ALIGNMENT = TOPK_VECTOR_BITS // 16  # One vector of BF16 logits per aligned row segment.
ROUTER_WARPS = 8
SCORE_BLOCK_SIZE = 256  # Scores per Triton program for gather, scatter and scaling.
UNQUALIFIED_NUMERICAL_PROFILES = frozenset(
    (e, 2048, 512, k) for e, k in ((32, 10), (32, 16), (64, 16), (128, 16), (160, 16))
)
MOONEP_EP_SIZES = (2, 8)  # Supported single-node NVSwitch configurations, not distributed world sizes in general.
MOONEP_MAX_TOP_K = 32  # The planner encodes a token's routes in a 32-bit deduplication mask.
