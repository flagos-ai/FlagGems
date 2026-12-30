import logging
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_ as _gems_copy_

from ..utils.tle_copy import tle_dma_available

try:  # tle.dsa is the DMA engine; absent on plain triton builds
    import triton.experimental.tle.language as tle

    _HAS_DSA = hasattr(tle, "dsa") and all(
        hasattr(tle.dsa, a) for a in ("UNI_SRAM", "alloc", "copy")
    )
except ImportError:  # pragma: no cover - depends on the triton build
    tle = None
    _HAS_DSA = False

logger = logging.getLogger(__name__)

_DTYPE_SIZE = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.int8: 1,
    torch.uint8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.bool: 1,
}

# Sequences handled per kernel launch.  The sequence addresses are passed as
# direct int64 scalar kernel arguments and selected with a ``tl.where`` chain:
# an address reloaded from a device-side metadata buffer cannot be block-DMA
# lowered on this backend, while a scalar ``tl.where`` over scalar addresses
# stays compile-time analysable once cast back to a pointer.  Longer batches
# are split into several launches.
_MAX_DIRECT = 16

_BLOCK = 16384
_FILL_BLOCK = 8192
# Below this many elements per sequence the flat scatter kernel is used.
_FLAT_SCATTER_MAX = 65536

# Word types used to fill 16-bit dtypes at 32-bit width: the backend's 16-bit
# scalar-store path is roughly four times slower than the 32-bit one.
_WORD_VIEW = {
    torch.float16: (torch.int32, 2),
    torch.bfloat16: (torch.int32, 2),
    torch.float32: (torch.int32, 1),
}

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.uint8: tl.uint8,
    torch.bool: tl.int1,
}


@triton.jit
def _select_item(
    t,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
):
    """Return the ``t``-th entry of the direct-argument table."""
    return tl.where(
        t == 0,
        p0,
        tl.where(
            t == 1,
            p1,
            tl.where(
                t == 2,
                p2,
                tl.where(
                    t == 3,
                    p3,
                    tl.where(
                        t == 4,
                        p4,
                        tl.where(
                            t == 5,
                            p5,
                            tl.where(
                                t == 6,
                                p6,
                                tl.where(
                                    t == 7,
                                    p7,
                                    tl.where(
                                        t == 8,
                                        p8,
                                        tl.where(
                                            t == 9,
                                            p9,
                                            tl.where(
                                                t == 10,
                                                p10,
                                                tl.where(
                                                    t == 11,
                                                    p11,
                                                    tl.where(
                                                        t == 12,
                                                        p12,
                                                        tl.where(
                                                            t == 13,
                                                            p13,
                                                            tl.where(t == 14, p14, p15),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


@triton.jit
def _fill_kernel(ptr, n, value, BLOCK: tl.constexpr):
    """Write ``value`` into every element of the contiguous buffer."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        ptr + offs,
        tl.full((BLOCK,), value, dtype=ptr.dtype.element_ty),
        mask=offs < n,
    )


@triton.jit
def _pad_batch_first_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    dst_off,
    n,
    feature: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    """Copy the valid region of each sequence into its batch_first slot."""
    pid = tl.program_id(0)
    b = pid // NB
    j = pid - b * NB
    offs = j * BLOCK + tl.arange(0, BLOCK)
    src = _select_item(
        b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    length = _select_item(
        b, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    ld = offs < (length * feature).to(tl.int32)
    tl.store(
        out + dst_off + b * n + offs,
        tl.load(src + offs, mask=ld),
        mask=ld,
    )


@triton.jit
def _pad_time_first_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    batch,
    max_len: tl.constexpr,
    feature: tl.constexpr,
    b_off,
    DT: tl.constexpr,
    BF: tl.constexpr,
    ROWS: tl.constexpr,
    NG: tl.constexpr,
):
    """Copy ``ROWS`` time steps of one sequence into its strided column.

    The destination of one time step is only ``feature`` contiguous elements,
    so a single row per program is far too small a tile for this backend.  A
    2-D tile of ``ROWS x BF`` keeps the per-program transfer large; ``max_len``
    is always a multiple of ``ROWS`` so the tile never runs past the output.
    """
    pid = tl.program_id(0)
    b = pid // NG
    tb = pid - b * NG
    t = tb * ROWS + tl.arange(0, ROWS)
    f = tl.arange(0, BF)
    src = _select_item(
        b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    length = _select_item(
        b, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    lm = (t[:, None] < length) & (f[None, :] < feature)
    tl.store(
        out + t[:, None] * (batch * feature) + (b_off + b) * feature + f[None, :],
        tl.load(src + t[:, None] * feature + f[None, :], mask=lm),
        mask=lm,
    )


@triton.jit
def _pad_time_first_flat_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    batch,
    max_len: tl.constexpr,
    feature: tl.constexpr,
    b_off,
    n,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    """Flat copy for small outputs: one dense tile per sequence.

    The strided tile kernel needs a large ``ROWS x BF`` tile to be efficient;
    for short sequences the tile itself is too small, so the sequence is
    traversed as one flat block and the row/column indices are derived from the
    element index instead.
    """
    pid = tl.program_id(0)
    b = pid // NB
    j = pid - b * NB
    offs = j * BLOCK + tl.arange(0, BLOCK)
    src = _select_item(
        b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    length = _select_item(
        b, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    ld = offs < (length * feature).to(tl.int32)
    t = offs // feature
    f = offs - t * feature
    tl.store(
        out + t * (batch * feature) + (b_off + b) * feature + f,
        tl.load(src + offs, mask=ld),
        mask=ld,
    )


@triton.jit(
    do_not_specialize=[
        "out",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "p8",
        "p9",
        "p10",
        "p11",
        "p12",
        "p13",
        "p14",
        "p15",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "l8",
        "l9",
        "l10",
        "l11",
        "l12",
        "l13",
        "l14",
        "l15",
        "dst_off",
        "n",
        "feature",
    ]
)
def _pad_bf_full_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    dst_off,
    n,
    feature,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy full ``BLOCK`` tiles of every sequence, one grid program per tile.

    The grid is packed over the active tiles only (no idle CTAs for shorter
    sequences); the sequence is recovered from the cumulative full-tile counts
    of the length table.  No mask anywhere, so the backend can vectorize.
    """
    pid = tl.program_id(0)
    c0 = (l0 * feature) // BLOCK
    c1 = c0 + ((l1 * feature) // BLOCK)
    c2 = c1 + ((l2 * feature) // BLOCK)
    c3 = c2 + ((l3 * feature) // BLOCK)
    c4 = c3 + ((l4 * feature) // BLOCK)
    c5 = c4 + ((l5 * feature) // BLOCK)
    c6 = c5 + ((l6 * feature) // BLOCK)
    c7 = c6 + ((l7 * feature) // BLOCK)
    c8 = c7 + ((l8 * feature) // BLOCK)
    c9 = c8 + ((l9 * feature) // BLOCK)
    c10 = c9 + ((l10 * feature) // BLOCK)
    c11 = c10 + ((l11 * feature) // BLOCK)
    c12 = c11 + ((l12 * feature) // BLOCK)
    c13 = c12 + ((l13 * feature) // BLOCK)
    c14 = c13 + ((l14 * feature) // BLOCK)
    b = (
        (pid >= c0).to(tl.int32)
        + (pid >= c1).to(tl.int32)
        + (pid >= c2).to(tl.int32)
        + (pid >= c3).to(tl.int32)
        + (pid >= c4).to(tl.int32)
        + (pid >= c5).to(tl.int32)
        + (pid >= c6).to(tl.int32)
        + (pid >= c7).to(tl.int32)
        + (pid >= c8).to(tl.int32)
        + (pid >= c9).to(tl.int32)
        + (pid >= c10).to(tl.int32)
        + (pid >= c11).to(tl.int32)
        + (pid >= c12).to(tl.int32)
        + (pid >= c13).to(tl.int32)
        + (pid >= c14).to(tl.int32)
    )
    prev = _select_item(
        b, 0, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14
    )
    rb = pid - prev
    offs = rb * BLOCK + tl.arange(0, BLOCK)
    src = _select_item(
        b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    tl.store(out + dst_off + b * n + offs, tl.load(src + offs))


@triton.jit(
    do_not_specialize=[
        "out",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "p8",
        "p9",
        "p10",
        "p11",
        "p12",
        "p13",
        "p14",
        "p15",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "l8",
        "l9",
        "l10",
        "l11",
        "l12",
        "l13",
        "l14",
        "l15",
        "dst_off",
        "n",
        "feature",
    ]
)
def _pad_bf_tail_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    dst_off,
    n,
    feature,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One masked tile per sequence with a partial remainder."""
    pid = tl.program_id(0)
    r0 = (l0 * feature) % BLOCK
    r1 = (l1 * feature) % BLOCK
    r2 = (l2 * feature) % BLOCK
    r3 = (l3 * feature) % BLOCK
    r4 = (l4 * feature) % BLOCK
    r5 = (l5 * feature) % BLOCK
    r6 = (l6 * feature) % BLOCK
    r7 = (l7 * feature) % BLOCK
    r8 = (l8 * feature) % BLOCK
    r9 = (l9 * feature) % BLOCK
    r10 = (l10 * feature) % BLOCK
    r11 = (l11 * feature) % BLOCK
    r12 = (l12 * feature) % BLOCK
    r13 = (l13 * feature) % BLOCK
    r14 = (l14 * feature) % BLOCK
    c0 = (r0 > 0).to(tl.int32)
    c1 = c0 + (r1 > 0).to(tl.int32)
    c2 = c1 + (r2 > 0).to(tl.int32)
    c3 = c2 + (r3 > 0).to(tl.int32)
    c4 = c3 + (r4 > 0).to(tl.int32)
    c5 = c4 + (r5 > 0).to(tl.int32)
    c6 = c5 + (r6 > 0).to(tl.int32)
    c7 = c6 + (r7 > 0).to(tl.int32)
    c8 = c7 + (r8 > 0).to(tl.int32)
    c9 = c8 + (r9 > 0).to(tl.int32)
    c10 = c9 + (r10 > 0).to(tl.int32)
    c11 = c10 + (r11 > 0).to(tl.int32)
    c12 = c11 + (r12 > 0).to(tl.int32)
    c13 = c12 + (r13 > 0).to(tl.int32)
    c14 = c13 + (r14 > 0).to(tl.int32)
    idx = (
        (pid >= c0).to(tl.int32)
        + (pid >= c1).to(tl.int32)
        + (pid >= c2).to(tl.int32)
        + (pid >= c3).to(tl.int32)
        + (pid >= c4).to(tl.int32)
        + (pid >= c5).to(tl.int32)
        + (pid >= c6).to(tl.int32)
        + (pid >= c7).to(tl.int32)
        + (pid >= c8).to(tl.int32)
        + (pid >= c9).to(tl.int32)
        + (pid >= c10).to(tl.int32)
        + (pid >= c11).to(tl.int32)
        + (pid >= c12).to(tl.int32)
        + (pid >= c13).to(tl.int32)
        + (pid >= c14).to(tl.int32)
    )
    src = _select_item(
        idx, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    leng = _select_item(
        idx, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    base = (leng * feature // BLOCK) * BLOCK
    rem = leng * feature - base
    offs = base + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < rem
    tl.store(out + dst_off + idx * n + offs, tl.load(src + offs, mask=mask), mask=mask)


@triton.jit(
    do_not_specialize=[
        "out",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "l8",
        "l9",
        "l10",
        "l11",
        "l12",
        "l13",
        "l14",
        "l15",
        "dst_off",
        "n",
        "max_len",
        "feature",
        "pad",
    ]
)
def _pad_bf_fill_kernel(
    out,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    dst_off,
    n,
    max_len,
    feature,
    pad,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fill the padded tail of every sequence with ``pad``."""
    pid = tl.program_id(0)
    p0 = (max_len - l0) * feature
    p1 = (max_len - l1) * feature
    p2 = (max_len - l2) * feature
    p3 = (max_len - l3) * feature
    p4 = (max_len - l4) * feature
    p5 = (max_len - l5) * feature
    p6 = (max_len - l6) * feature
    p7 = (max_len - l7) * feature
    p8 = (max_len - l8) * feature
    p9 = (max_len - l9) * feature
    p10 = (max_len - l10) * feature
    p11 = (max_len - l11) * feature
    p12 = (max_len - l12) * feature
    p13 = (max_len - l13) * feature
    p14 = (max_len - l14) * feature
    p15 = (max_len - l15) * feature
    c0 = (p0 + BLOCK - 1) // BLOCK
    c1 = c0 + (p1 + BLOCK - 1) // BLOCK
    c2 = c1 + (p2 + BLOCK - 1) // BLOCK
    c3 = c2 + (p3 + BLOCK - 1) // BLOCK
    c4 = c3 + (p4 + BLOCK - 1) // BLOCK
    c5 = c4 + (p5 + BLOCK - 1) // BLOCK
    c6 = c5 + (p6 + BLOCK - 1) // BLOCK
    c7 = c6 + (p7 + BLOCK - 1) // BLOCK
    c8 = c7 + (p8 + BLOCK - 1) // BLOCK
    c9 = c8 + (p9 + BLOCK - 1) // BLOCK
    c10 = c9 + (p10 + BLOCK - 1) // BLOCK
    c11 = c10 + (p11 + BLOCK - 1) // BLOCK
    c12 = c11 + (p12 + BLOCK - 1) // BLOCK
    c13 = c12 + (p13 + BLOCK - 1) // BLOCK
    c14 = c13 + (p14 + BLOCK - 1) // BLOCK
    idx = (
        (pid >= c0).to(tl.int32)
        + (pid >= c1).to(tl.int32)
        + (pid >= c2).to(tl.int32)
        + (pid >= c3).to(tl.int32)
        + (pid >= c4).to(tl.int32)
        + (pid >= c5).to(tl.int32)
        + (pid >= c6).to(tl.int32)
        + (pid >= c7).to(tl.int32)
        + (pid >= c8).to(tl.int32)
        + (pid >= c9).to(tl.int32)
        + (pid >= c10).to(tl.int32)
        + (pid >= c11).to(tl.int32)
        + (pid >= c12).to(tl.int32)
        + (pid >= c13).to(tl.int32)
        + (pid >= c14).to(tl.int32)
    )
    prev = _select_item(
        idx, 0, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14
    )
    plen = _select_item(
        idx, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    )
    leng = _select_item(
        idx, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    chunk = pid - prev
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    start = idx * n + leng * feature
    tl.store(
        out + dst_off + start + offs, tl.full((BLOCK,), pad, dtype=DT), mask=offs < plen
    )


@triton.jit(
    do_not_specialize=[
        "out",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "p8",
        "p9",
        "p10",
        "p11",
        "p12",
        "p13",
        "p14",
        "p15",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "l8",
        "l9",
        "l10",
        "l11",
        "l12",
        "l13",
        "l14",
        "l15",
        "batch",
        "feature",
        "g",
    ]
)
def _pad_tf_dsa_kernel(
    out,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    batch,
    feature,
    g,
    DT: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    COL_BLOCKS: tl.constexpr,
):
    """Time-first valid-region copy through the DMA engine.

    Programs are packed over the active (sequence, row-tile, col-tile) tasks,
    so shorter sequences never spend CTAs.  Each task moves a ROWS x COLS
    tile with two 2-D DMA copies through a uni_sram buffer.
    """
    pid = tl.program_id(0)
    cb = pid % COL_BLOCKS
    rtask = pid // COL_BLOCKS
    c0 = (l0 + ROWS - 1) // ROWS
    c1 = c0 + ((l1 + ROWS - 1) // ROWS)
    c2 = c1 + ((l2 + ROWS - 1) // ROWS)
    c3 = c2 + ((l3 + ROWS - 1) // ROWS)
    c4 = c3 + ((l4 + ROWS - 1) // ROWS)
    c5 = c4 + ((l5 + ROWS - 1) // ROWS)
    c6 = c5 + ((l6 + ROWS - 1) // ROWS)
    c7 = c6 + ((l7 + ROWS - 1) // ROWS)
    c8 = c7 + ((l8 + ROWS - 1) // ROWS)
    c9 = c8 + ((l9 + ROWS - 1) // ROWS)
    c10 = c9 + ((l10 + ROWS - 1) // ROWS)
    c11 = c10 + ((l11 + ROWS - 1) // ROWS)
    c12 = c11 + ((l12 + ROWS - 1) // ROWS)
    c13 = c12 + ((l13 + ROWS - 1) // ROWS)
    c14 = c13 + ((l14 + ROWS - 1) // ROWS)
    b = (
        (rtask >= c0).to(tl.int32)
        + (rtask >= c1).to(tl.int32)
        + (rtask >= c2).to(tl.int32)
        + (rtask >= c3).to(tl.int32)
        + (rtask >= c4).to(tl.int32)
        + (rtask >= c5).to(tl.int32)
        + (rtask >= c6).to(tl.int32)
        + (rtask >= c7).to(tl.int32)
        + (rtask >= c8).to(tl.int32)
        + (rtask >= c9).to(tl.int32)
        + (rtask >= c10).to(tl.int32)
        + (rtask >= c11).to(tl.int32)
        + (rtask >= c12).to(tl.int32)
        + (rtask >= c13).to(tl.int32)
        + (rtask >= c14).to(tl.int32)
    )
    prev = _select_item(
        b, 0, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14
    )
    rb = rtask - prev
    src = _select_item(
        b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    length = _select_item(
        b, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    row0 = rb * ROWS
    col0 = cb * COLS
    r = row0 + tl.arange(0, ROWS)
    c = col0 + tl.arange(0, COLS)
    row_tail = tl.minimum(length - row0, ROWS)
    col_tail = tl.minimum(feature - col0, COLS)
    buf = tle.dsa.alloc([ROWS, COLS], DT, tle.dsa.UNI_SRAM)
    src_ptr = src + r[:, None] * feature + c[None, :]
    tle.dsa.copy(src_ptr, buf, sizes=[row_tail, col_tail])
    dst = out + r[:, None] * (batch * feature) + (g + b) * feature + c[None, :]
    tle.dsa.copy(buf, dst, sizes=[row_tail, col_tail])


@triton.jit(
    do_not_specialize=[
        "out",
        "pad_src",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "l8",
        "l9",
        "l10",
        "l11",
        "l12",
        "l13",
        "l14",
        "l15",
        "batch",
        "feature",
        "g",
        "max_len",
    ]
)
def _pad_tf_dsa_pad_kernel(
    out,
    pad_src,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    l8,
    l9,
    l10,
    l11,
    l12,
    l13,
    l14,
    l15,
    batch,
    feature,
    g,
    max_len,
    DT: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    COL_BLOCKS: tl.constexpr,
):
    """Fill time-first padding rows through the DMA engine.

    ``pad_src`` holds a filled ROWS x COLS tile; each task DMAs it into the
    padded row block of its sequence.
    """
    pid = tl.program_id(0)
    cb = pid % COL_BLOCKS
    rtask = pid // COL_BLOCKS
    c0 = (max_len - l0 + ROWS - 1) // ROWS
    c1 = c0 + ((max_len - l1 + ROWS - 1) // ROWS)
    c2 = c1 + ((max_len - l2 + ROWS - 1) // ROWS)
    c3 = c2 + ((max_len - l3 + ROWS - 1) // ROWS)
    c4 = c3 + ((max_len - l4 + ROWS - 1) // ROWS)
    c5 = c4 + ((max_len - l5 + ROWS - 1) // ROWS)
    c6 = c5 + ((max_len - l6 + ROWS - 1) // ROWS)
    c7 = c6 + ((max_len - l7 + ROWS - 1) // ROWS)
    c8 = c7 + ((max_len - l8 + ROWS - 1) // ROWS)
    c9 = c8 + ((max_len - l9 + ROWS - 1) // ROWS)
    c10 = c9 + ((max_len - l10 + ROWS - 1) // ROWS)
    c11 = c10 + ((max_len - l11 + ROWS - 1) // ROWS)
    c12 = c11 + ((max_len - l12 + ROWS - 1) // ROWS)
    c13 = c12 + ((max_len - l13 + ROWS - 1) // ROWS)
    c14 = c13 + ((max_len - l14 + ROWS - 1) // ROWS)
    b = (
        (rtask >= c0).to(tl.int32)
        + (rtask >= c1).to(tl.int32)
        + (rtask >= c2).to(tl.int32)
        + (rtask >= c3).to(tl.int32)
        + (rtask >= c4).to(tl.int32)
        + (rtask >= c5).to(tl.int32)
        + (rtask >= c6).to(tl.int32)
        + (rtask >= c7).to(tl.int32)
        + (rtask >= c8).to(tl.int32)
        + (rtask >= c9).to(tl.int32)
        + (rtask >= c10).to(tl.int32)
        + (rtask >= c11).to(tl.int32)
        + (rtask >= c12).to(tl.int32)
        + (rtask >= c13).to(tl.int32)
        + (rtask >= c14).to(tl.int32)
    )
    prev = _select_item(
        b, 0, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14
    )
    rb = rtask - prev
    length = _select_item(
        b, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15
    )
    pad_rows = max_len - length
    row0 = rb * ROWS
    col0 = cb * COLS
    t0 = length + row0
    r = t0 + tl.arange(0, ROWS)
    rloc = tl.arange(0, ROWS)
    cloc = tl.arange(0, COLS)
    c = col0 + cloc
    row_tail = tl.minimum(pad_rows - row0, ROWS)
    col_tail = tl.minimum(feature - col0, COLS)
    buf = tle.dsa.alloc([ROWS, COLS], DT, tle.dsa.UNI_SRAM)
    src_ptr = pad_src + rloc[:, None] * COLS + cloc[None, :]
    tle.dsa.copy(src_ptr, buf, sizes=[row_tail, col_tail])
    dst = out + r[:, None] * (batch * feature) + (g + b) * feature + c[None, :]
    tle.dsa.copy(buf, dst, sizes=[row_tail, col_tail])


def _fill(out: torch.Tensor, value) -> None:
    """Fill the whole output buffer with ``padding_value``.

    16-bit dtypes are filled through a 32-bit view: the backend's 16-bit
    scalar-store path is ~4x slower than the 32-bit one.
    """
    n = out.numel()
    dtype = out.dtype
    if dtype in _WORD_VIEW:
        word_dtype, pack = _WORD_VIEW[dtype]
        if n % pack == 0:
            word = _word_bits(dtype, value) & 0xFFFFFFFF
            view = out.view(-1).view(word_dtype)
            m = view.numel()
            _fill_kernel[(triton.cdiv(m, _FILL_BLOCK),)](
                view, m, word, BLOCK=_FILL_BLOCK, num_warps=8
            )
            return
    _fill_kernel[(triton.cdiv(n, _FILL_BLOCK),)](
        out, n, float(value), BLOCK=_FILL_BLOCK, num_warps=8
    )


def _gems_copy(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy ``src`` into ``dst`` via the generic gems Triton copy."""
    if dst.numel() == 0:
        return dst
    _gems_copy_(dst, src)
    return dst


def _materialize(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return a contiguous, ``dtype``-typed tensor holding ``t``'s values."""
    if t.dtype == dtype and t.is_contiguous():
        return t
    if dtype == torch.bfloat16 and t.dtype == torch.float16:
        # The generic copy kernel mis-converts fp16 -> bf16 on this backend;
        # route through fp32 (exact for fp16) then the verified fp32 -> bf16
        # conversion.
        mid = _gems_copy(torch.empty(t.shape, dtype=torch.float32, device=t.device), t)
        return _gems_copy(torch.empty(t.shape, dtype=dtype, device=t.device), mid)
    return _gems_copy(torch.empty(t.shape, dtype=dtype, device=t.device), t)


def _tile_rows(max_len: int, bf: int) -> int:
    """Rows per program for the strided copy: power-of-two divisor of max_len."""
    rows = 4 if bf <= 64 else 8
    while rows > 1 and max_len % rows:
        rows //= 2
    return rows


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _move_word_dtype(dtype):
    """Return the same-width word dtype the DMA path moves (or ``None``)."""
    esize = _DTYPE_SIZE.get(dtype)
    if esize == 1:
        return torch.int8, tl.int8
    if esize == 2:
        return torch.int16, tl.int16
    if esize == 4:
        return torch.float32, tl.float32
    return None


def _word_bits(dtype, value):
    """32-bit word bit pattern for ``value`` stored in ``dtype``."""
    f = float(value)
    if dtype == torch.float32:
        return struct.unpack("<i", struct.pack("<f", f))[0]
    if dtype == torch.float16:
        half = struct.unpack("<H", struct.pack("<e", f))[0]
    else:  # bfloat16
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF):
            half = ((bits >> 16) & 0x7FFF) | 0x0040
        else:
            half = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    word = half | (half << 16)
    return word - (1 << 32) if word >= (1 << 31) else word


def _bf_block_for(total_words: int) -> int:
    target = max(1, total_words // 128)
    block = 16384
    while block < target and block < 131072:
        block *= 2
    return block


def _bf_fill_block_for(total_words: int) -> int:
    target = max(1, total_words // 64)
    block = 16384
    while block < target and block < 131072:
        block *= 2
    return block


def _pad_batch_first_fast(seqs, out, batch, max_len, feature, padding_value):
    """Packed direct-pointer copy for the contiguous ``batch_first`` layout.

    Returns False when the dtype/layout is outside this path.
    """
    dtype = out.dtype
    if dtype == torch.float32:
        tl_dtype = tl.float32
        feature_w = feature
        pad_arg = float(padding_value)
    elif dtype in (torch.float16, torch.bfloat16) and feature % 2 == 0:
        tl_dtype = tl.int32
        feature_w = feature // 2
        pad_arg = _word_bits(dtype, padding_value)
    else:
        return False
    n = max_len * feature_w
    lens_all = [s.shape[0] for s in seqs]
    total_words = sum(ln * feature_w for ln in lens_all)
    if dtype == torch.float32:
        out_w = out
    else:
        try:
            out_w = out.view(-1).view(torch.int32)
        except RuntimeError:
            return False

    if any(ln < max_len for ln in lens_all):
        pad_words = sum((max_len - ln) * feature_w for ln in lens_all)
        if pad_words:
            fb = _bf_fill_block_for(pad_words)
            for g in range(0, batch, _MAX_DIRECT):
                grp_lens = lens_all[g : g + _MAX_DIRECT]
                lens = grp_lens + [grp_lens[-1]] * (_MAX_DIRECT - len(grp_lens))
                fc = sum(((max_len - ln) * feature_w + fb - 1) // fb for ln in grp_lens)
                if fc:
                    _pad_bf_fill_kernel[(fc,)](
                        out_w,
                        *lens,
                        g * n,
                        n,
                        max_len,
                        feature_w,
                        pad_arg,
                        DT=tl_dtype,
                        BLOCK=fb,
                        num_warps=32,
                    )

    block = _bf_block_for(total_words)
    for g in range(0, batch, _MAX_DIRECT):
        grp = seqs[g : g + _MAX_DIRECT]
        grp_lens = lens_all[g : g + _MAX_DIRECT]
        ng = len(grp)
        addrs = [w.data_ptr() for w in grp]
        addrs += [addrs[-1]] * (_MAX_DIRECT - ng)
        lens = grp_lens + [grp_lens[-1]] * (_MAX_DIRECT - ng)
        full = sum((ln * feature_w) // block for ln in grp_lens)
        tail = sum(1 for ln in grp_lens if (ln * feature_w) % block)
        if full:
            _pad_bf_full_kernel[(full,)](
                out_w,
                *addrs,
                *lens,
                g * n,
                n,
                feature_w,
                DT=tl_dtype,
                BLOCK=block,
                num_warps=16,
            )
        if tail:
            _pad_bf_tail_kernel[(tail,)](
                out_w,
                *addrs,
                *lens,
                g * n,
                n,
                feature_w,
                DT=tl_dtype,
                BLOCK=block,
                num_warps=16,
            )
    return True


def _pad_time_first_fast(seqs, out, batch, max_len, feature, padding_value, padded):
    """Time-first copy via the DMA engine (``tle.dsa``).

    Returns False when the dtype/shape is outside this path.
    """
    if not (_HAS_DSA and tle_dma_available()):
        return False
    if feature < 4 or max_len < 8:
        return False
    word = _move_word_dtype(out.dtype)
    if word is None:
        return False
    word_dtype, tl_dtype = word
    esize = _DTYPE_SIZE.get(out.dtype, 1)
    cols = max(16, min(_next_pow2(feature), 4096))
    row_budget = max(1, 131072 // (cols * esize))
    rows = max(1, min(_next_pow2(max_len), row_budget))
    col_blocks = triton.cdiv(feature, cols)
    lens_all = [s.shape[0] for s in seqs]
    safe_status = next((s for s in seqs if s.shape[0] > 0), None)
    safe_ptr = safe_status.data_ptr() if safe_status is not None else seqs[0].data_ptr()
    out_w = out if out.dtype == word_dtype else out.view(word_dtype)

    out_bytes = out.numel() * esize
    use_pad_dma = padded and out_bytes >= 1_000_000
    if padded and not use_pad_dma:
        _fill(out, padding_value)

    for g in range(0, batch, _MAX_DIRECT):
        grp = seqs[g : g + _MAX_DIRECT]
        grp_lens = lens_all[g : g + _MAX_DIRECT]
        ng = len(grp)
        addrs = [w.data_ptr() if ln > 0 else safe_ptr for w, ln in zip(grp, grp_lens)]
        addrs += [addrs[-1]] * (_MAX_DIRECT - ng)
        lens = grp_lens + [grp_lens[-1]] * (_MAX_DIRECT - ng)
        tasks = sum((ln + rows - 1) // rows for ln in grp_lens)
        if tasks:
            _pad_tf_dsa_kernel[(tasks * col_blocks,)](
                out_w,
                *addrs,
                *lens,
                batch,
                feature,
                g,
                DT=tl_dtype,
                ROWS=rows,
                COLS=cols,
                COL_BLOCKS=col_blocks,
                is_sdnn=True,
                num_stages=2,
            )

    if use_pad_dma:
        pad_orig = torch.empty((rows * cols,), dtype=out.dtype, device=out.device)
        _fill(pad_orig, padding_value)
        pad_src = (
            pad_orig if pad_orig.dtype == word_dtype else pad_orig.view(word_dtype)
        )
        for g in range(0, batch, _MAX_DIRECT):
            grp_lens = lens_all[g : g + _MAX_DIRECT]
            lens = grp_lens + [grp_lens[-1]] * (_MAX_DIRECT - len(grp_lens))
            tasks = sum((max_len - ln + rows - 1) // rows for ln in grp_lens)
            if tasks:
                _pad_tf_dsa_pad_kernel[(tasks * col_blocks,)](
                    out_w,
                    pad_src,
                    *lens,
                    batch,
                    feature,
                    g,
                    max_len,
                    DT=tl_dtype,
                    ROWS=rows,
                    COLS=cols,
                    COL_BLOCKS=col_blocks,
                    is_sdnn=True,
                    num_stages=2,
                )
    return True


def pad_sequence(sequences, batch_first=False, padding_value=0.0):
    """Pad variable length tensors into a single batch tensor.

    XPU rewrite of the generic implementation.  The vendor Triton kernels leave
    the padding region uninitialised (the masked-load ``other=`` fallback is not
    honoured on this backend), so padding is written explicitly: either inline
    in the copy kernel or by a dedicated fill.  The time-first layout uses the
    2-D DMA engine (``tle.dsa``) with direct-pointer, packed grids; the
    batch-first layout copies packed 32-bit words with packed full/tail tiles.
    """
    logger.debug("GEMS_KUNLUNXIN PAD_SEQUENCE")

    batch = len(sequences)
    if batch == 0:
        raise RuntimeError("pad_sequence empty input")

    first = sequences[0]
    first_shape = first.shape
    if len(first_shape) == 0:
        raise RuntimeError("pad_sequence requires at least one dimension")
    device = first.device
    dtype = first.dtype
    trailing_shape = first_shape[1:]
    max_len = first_shape[0]
    seqs = [_materialize(first, dtype)]

    for sequence in sequences[1:]:
        shape = sequence.shape
        if len(shape) == 0:
            raise RuntimeError("pad_sequence requires at least one dimension")
        if shape[1:] != trailing_shape:
            raise RuntimeError("pad_sequence expects matching trailing dimensions")
        if sequence.device != device:
            raise RuntimeError(
                "pad_sequence expects all input tensors to be on the same device"
            )
        seqs.append(_materialize(sequence, dtype))
        max_len = max(max_len, shape[0])

    feature = 1
    for d in trailing_shape:
        feature *= d

    if batch_first:
        out_shape = (batch, max_len, *trailing_shape)
    else:
        out_shape = (max_len, batch, *trailing_shape)

    out = torch.empty(out_shape, dtype=dtype, device=device)
    if out.numel() == 0:
        return out

    lengths = [s.shape[0] for s in seqs]
    padded = any(length < max_len for length in lengths)

    if batch_first:
        if out.numel() > 2_000_000 and dtype in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            if _pad_batch_first_fast(seqs, out, batch, max_len, feature, padding_value):
                return out
    else:
        if _pad_time_first_fast(
            seqs, out, batch, max_len, feature, padding_value, padded
        ):
            return out

    if padded:
        _fill(out, padding_value)

    if dtype not in _TL_DTYPE:
        # Exotic dtype: fall back to the generic gems copy per sequence.
        for i, seq in enumerate(seqs):
            length = seq.shape[0]
            if length == 0:
                continue
            dst = out[i, :length] if batch_first else out[:length, i]
            _gems_copy(dst, seq)
        return out

    dt = _TL_DTYPE[dtype]
    safe = next((s for s in seqs if s.shape[0] > 0), None)

    def _args(g):
        """Direct-address argument table for the ``g``-th launch group."""
        grp = seqs[g : g + _MAX_DIRECT]
        ng = len(grp)
        addrs = [s.data_ptr() if s.shape[0] > 0 else safe.data_ptr() for s in grp]
        addrs += [addrs[-1]] * (_MAX_DIRECT - ng)
        lens = [s.shape[0] for s in grp]
        lens += [lens[-1]] * (_MAX_DIRECT - ng)
        return ng, addrs, lens

    if batch_first:
        n = max_len * feature
        block = min(_BLOCK, _next_pow2(n))
        nb = triton.cdiv(n, block)
        num_warps = 8 if block >= 8192 else 4
        for g in range(0, batch, _MAX_DIRECT):
            ng, addrs, lens = _args(g)
            _pad_batch_first_kernel[(ng * nb,)](
                out,
                *addrs,
                *lens,
                g * n,
                n,
                feature,
                dt,
                BLOCK=block,
                NB=nb,
                num_warps=num_warps,
            )
    else:
        bf = min(4096, _next_pow2(feature))
        n_flat = max_len * feature
        if n_flat <= _FLAT_SCATTER_MAX or feature > bf:
            block = min(4096, _next_pow2(n_flat))
            nb = triton.cdiv(n_flat, block)
            for g in range(0, batch, _MAX_DIRECT):
                ng, addrs, lens = _args(g)
                _pad_time_first_flat_kernel[(ng * nb,)](
                    out,
                    *addrs,
                    *lens,
                    batch,
                    max_len,
                    feature,
                    g,
                    n_flat,
                    dt,
                    BLOCK=block,
                    NB=nb,
                    num_warps=4,
                )
        else:
            rows = _tile_rows(max_len, bf)
            ng_rows = max_len // rows
            for g in range(0, batch, _MAX_DIRECT):
                ng, addrs, lens = _args(g)
                _pad_time_first_kernel[(ng * ng_rows,)](
                    out,
                    *addrs,
                    *lens,
                    batch,
                    max_len,
                    feature,
                    g,
                    dt,
                    BF=bf,
                    ROWS=rows,
                    NG=ng_rows,
                    num_warps=4,
                )

    return out
