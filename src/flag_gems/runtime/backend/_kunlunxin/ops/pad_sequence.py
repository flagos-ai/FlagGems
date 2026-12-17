import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_ as _gems_copy_

logger = logging.getLogger(__name__)

# Sequences handled per kernel launch.  The sequence addresses are passed as
# direct int64 scalar kernel arguments and selected with a ``tl.where`` chain
# (the same scheme as ``_foreach_direct``): an address reloaded from a
# device-side metadata buffer cannot be block-DMA lowered on this backend and
# runs at a fraction of the bandwidth, while a scalar ``tl.where`` over scalar
# addresses stays compile-time analysable once cast back to a pointer.  Longer
# batches are split into several launches.
_MAX_DIRECT = 16

# Element block for the flat copy.  The XPU backend only reaches copy
# bandwidth with large flat tiles; smaller tiles are limited by per-program
# overhead (1024 elements ~ 40 GB/s vs 16384 elements ~ 1 TB/s on P800).
_BLOCK = 16384
_FILL_BLOCK = 8192
# Below this many elements per sequence the strided tile kernel's tile is too
# small to amortize the per-program cost; a flat block copy is used instead.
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
            cpu = torch.tensor(float(value), dtype=dtype)
            if dtype == torch.float32:
                word = cpu.view(torch.int32).item() & 0xFFFFFFFF
            else:
                half = cpu.view(torch.int16).item() & 0xFFFF
                word = half | (half << 16)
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
    return _gems_copy(torch.empty(t.shape, dtype=dtype, device=t.device), t)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _tile_rows(max_len: int, bf: int) -> int:
    """Rows per program for the strided copy: power-of-two divisor of max_len."""
    rows = 4 if bf <= 64 else 8
    while rows > 1 and max_len % rows:
        rows //= 2
    return rows


def pad_sequence(sequences, batch_first=False, padding_value=0.0):
    """Pad variable length tensors into a single batch tensor.

    XPU rewrite of the generic implementation.  The vendor Triton kernels leave
    the padding region uninitialised (the masked-load ``other=`` fallback is not
    honoured on this backend), so the output is pre-filled with
    ``padding_value`` and only the valid region of each sequence is copied on
    top.  All sequences of a launch group are copied by a single launch with
    their addresses passed as direct scalar arguments; a pointer reloaded from
    a device metadata buffer loses block-DMA lowering on this backend.  Each
    program moves one large flat tile, which the backend needs to reach copy
    bandwidth.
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
    # With every sequence at full length the output has no padding region and
    # the copy kernels cover all of it.
    padded = any(length < max_len for length in lengths)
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
    # Length-0 sequences have no readable storage; any masked lane that would
    # read from them gets a safe address instead (the mask still drops it).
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
        if n_flat <= _FLAT_SCATTER_MAX:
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
