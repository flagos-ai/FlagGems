"""Coalesced boolean reductions with a data-dependent early exit."""

import triton
import triton.language as tl

from flag_gems.utils.libentry import libentry


@libentry()
@triton.jit
def boolean_outer_reduce(
    inp,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    ALL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles = tl.cdiv(K, BLOCK_K)
    outer = pid // tiles
    cols = pid % tiles * BLOCK_K + tl.arange(0, BLOCK_K)
    ns = tl.arange(0, BLOCK_N)
    value = tl.full((BLOCK_K,), 1 if ALL else 0, tl.int32)
    start = tl.full((), 0, tl.int32)
    unfinished = tl.full((), True, tl.int1)
    while (start < N) & unfinished:
        n = start + ns
        mask = (n[:, None] < N) & (cols[None, :] < K)
        x = tl.load(
            inp + (outer * N + n[:, None]) * K + cols[None, :],
            mask,
            other=1 if ALL else 0,
        )
        truth = (x != 0).to(tl.int32)
        if ALL:
            value &= tl.min(truth, axis=0)
            decided = value == 0
        else:
            value |= tl.max(truth, axis=0)
            decided = value != 0
        decided |= cols >= K
        unfinished = tl.sum((~decided).to(tl.int32), axis=0) > 0
        start += BLOCK_N
    tl.store(out + outer * K + cols, value, cols < K)
