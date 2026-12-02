# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX autotune key bucketing for variable projection row counts."""

import os

from flag_gems.utils.libentry import LibTuner

ALIGN32_GEOMETRIC_THRESHOLD = 128
ALIGN32_GEOMETRIC_CAP = int(
    os.environ.get("FLAG_GEMS_METAX_ALIGN32_GEOMETRIC_CAP", "8192")
)


@LibTuner.register_strategy("metax_align32_geometric")
def align32_geometric(key: int) -> int:
    """Round small rows to powers of two or multiples of 32; cap large rows."""
    if key <= 0:
        return key
    if 32 <= key <= ALIGN32_GEOMETRIC_THRESHOLD:
        bucket = (key + 31) // 32 * 32
    else:
        bucket = 1 << (key - 1).bit_length()
    if ALIGN32_GEOMETRIC_CAP > 0:
        return min(bucket, ALIGN32_GEOMETRIC_CAP)
    return bucket


def aligned_gemm_m(key: int) -> int:
    # Keep exact keys for masked rows. Sharing only full 256-row panels
    # preserves divisibility for every default GEMM row tile.
    return -align32_geometric(key) if key % 256 == 0 else key
