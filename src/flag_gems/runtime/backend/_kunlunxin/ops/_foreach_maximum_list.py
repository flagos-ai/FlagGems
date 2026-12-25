"""Triton implementation of aten::_foreach_maximum.List (elementwise max of tensor lists)."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
# Tile size of the per-pair (large payload) kernel. The XPU backend ignores
# num_warps (KernelMetadata reports num_warps=-1 and does its own core tiling), so
# the Triton tile width is the only scheduling knob available.
_PAIR_BLOCK = 32768
_NUM_WARPS = 4
_FUSED_SLOTS = 16
# Fuse only while the per-pair kernel time is comparable to the ~11 us host cost of
# one Triton launch; above this payload the per-pair loop is used instead so the
# fused kernel's extra per-program pointer setup cannot erode bandwidth-bound time.
_FUSE_MAX_ELEM = 1 << 17

_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)

# ATen resolves a mixed-dtype ``.List`` pair through TensorIterator's common
# dtype; the flat/strided kernels therefore cast both loaded operands to the
# output dtype before combining, exactly like the generic foreach executor does.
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


def _promote(a, b):
    """ATen result dtype for one pair (zero-dimensional operands are weak)."""
    if a.dtype is b.dtype:
        return a.dtype
    probe_a = (
        torch.empty((), dtype=a.dtype, device="meta")
        if a.dim() == 0
        else torch.empty(0, dtype=a.dtype, device="meta")
    )
    probe_b = (
        torch.empty((), dtype=b.dtype, device="meta")
        if b.dim() == 0
        else torch.empty(0, dtype=b.dtype, device="meta")
    )
    return torch.result_type(probe_a, probe_b)


@triton.jit
def _combine(a, b, IS_FLOAT: tl.constexpr, IS_BOOL: tl.constexpr):
    if IS_BOOL:
        return a | b
    elif IS_FLOAT:
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    else:
        return tl.maximum(a, b)


@triton.jit
def _maximum_flat(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elem,
    BLOCK: tl.constexpr,
    OUT_DT: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(a_ptr + offs).to(OUT_DT)
        b = tl.load(b_ptr + offs).to(OUT_DT)
        tl.store(o_ptr + offs, _combine(a, b, IS_FLOAT, IS_BOOL))
    else:
        mask = offs < n_elem
        a = tl.load(a_ptr + offs, mask=mask, other=0).to(OUT_DT)
        b = tl.load(b_ptr + offs, mask=mask, other=0).to(OUT_DT)
        tl.store(o_ptr + offs, _combine(a, b, IS_FLOAT, IS_BOOL), mask=mask)


@triton.jit
def _maximum_fused16(
    a0,
    b0,
    a1,
    b1,
    a2,
    b2,
    a3,
    b3,
    a4,
    b4,
    a5,
    b5,
    a6,
    b6,
    a7,
    b7,
    a8,
    b8,
    a9,
    b9,
    a10,
    b10,
    a11,
    b11,
    a12,
    b12,
    a13,
    b13,
    a14,
    b14,
    a15,
    b15,
    o_base,
    n_elem,
    BLOCK: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    EVEN: tl.constexpr,
):
    a_ptr = a0
    b_ptr = b0
    j = tl.program_id(1)
    if j == 1:
        a_ptr = a1
        b_ptr = b1
    elif j == 2:
        a_ptr = a2
        b_ptr = b2
    elif j == 3:
        a_ptr = a3
        b_ptr = b3
    elif j == 4:
        a_ptr = a4
        b_ptr = b4
    elif j == 5:
        a_ptr = a5
        b_ptr = b5
    elif j == 6:
        a_ptr = a6
        b_ptr = b6
    elif j == 7:
        a_ptr = a7
        b_ptr = b7
    elif j == 8:
        a_ptr = a8
        b_ptr = b8
    elif j == 9:
        a_ptr = a9
        b_ptr = b9
    elif j == 10:
        a_ptr = a10
        b_ptr = b10
    elif j == 11:
        a_ptr = a11
        b_ptr = b11
    elif j == 12:
        a_ptr = a12
        b_ptr = b12
    elif j == 13:
        a_ptr = a13
        b_ptr = b13
    elif j == 14:
        a_ptr = a14
        b_ptr = b14
    elif j == 15:
        a_ptr = a15
        b_ptr = b15

    # All outputs of the chunk live in one contiguous buffer, so the slot's output
    # pointer is plain base + slot * n_elem arithmetic instead of a 16th argument.
    o_ptr = o_base + j * n_elem
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        tl.store(o_ptr + offs, _combine(a, b, IS_FLOAT, IS_BOOL))
    else:
        mask = offs < n_elem
        a = tl.load(a_ptr + offs, mask=mask, other=0)
        b = tl.load(b_ptr + offs, mask=mask, other=0)
        tl.store(o_ptr + offs, _combine(a, b, IS_FLOAT, IS_BOOL), mask=mask)


@triton.jit
def _maximum_strided(
    a_ptr,
    b_ptr,
    o_ptr,
    n_elem,
    s0a,
    s1a,
    s2a,
    s3a,
    s0b,
    s1b,
    s2b,
    s3b,
    d0,
    d1,
    d2,
    d3,
    BLOCK: tl.constexpr,
    OUT_DT: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    rem = offs
    i3 = rem % d3
    rem = rem // d3
    i2 = rem % d2
    rem = rem // d2
    i1 = rem % d1
    i0 = rem // d1
    off_a = i0 * s0a + i1 * s1a + i2 * s2a + i3 * s3a
    off_b = i0 * s0b + i1 * s1b + i2 * s2b + i3 * s3b
    a = tl.load(a_ptr + off_a, mask=mask, other=0).to(OUT_DT)
    b = tl.load(b_ptr + off_b, mask=mask, other=0).to(OUT_DT)
    tl.store(o_ptr + offs, _combine(a, b, IS_FLOAT, IS_BOOL), mask=mask)


def _launch_flat(a, b, out, n_elem, out_dtype):
    block = _PAIR_BLOCK
    grid = ((n_elem + block - 1) // block,)
    _maximum_flat[grid](
        a,
        b,
        out,
        n_elem,
        BLOCK=block,
        OUT_DT=_TL_DTYPE[out_dtype],
        IS_FLOAT=out_dtype in _FLOAT_DTYPES,
        IS_BOOL=out_dtype == torch.bool,
        EVEN=(n_elem % block) == 0,
        num_warps=_NUM_WARPS,
    )


def _pad4(values):
    return list(values) + [1] * (4 - len(values))


def _pad_stride4(values):
    return list(values) + [0] * (4 - len(values))


def _launch_strided(a, b, out, n_elem, shape, out_dtype):
    block = _BLOCK
    grid = ((n_elem + block - 1) // block,)
    dims = _pad4(shape)
    sa = _pad_stride4(a.stride())
    sb = _pad_stride4(b.stride())
    _maximum_strided[grid](
        a,
        b,
        out,
        n_elem,
        sa[0],
        sa[1],
        sa[2],
        sa[3],
        sb[0],
        sb[1],
        sb[2],
        sb[3],
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        BLOCK=block,
        OUT_DT=_TL_DTYPE[out_dtype],
        IS_FLOAT=out_dtype in _FLOAT_DTYPES,
        IS_BOOL=out_dtype == torch.bool,
        num_warps=_NUM_WARPS,
    )


def _pair_maximum(a, b):
    out_dtype = _promote(a, b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    # ATen returns a dense, contiguous result even when an operand is a
    # non-contiguous view. Allocating with ``empty_like(a)`` used to preserve a
    # transposed operand's strides while the kernels store by flat offset, which
    # wrote the wrong elements.
    out = torch.empty(shape, dtype=out_dtype, device=a.device)
    n_elem = out.numel()
    if n_elem == 0:
        return out
    ea = a.expand(shape)
    eb = b.expand(shape)
    if ea.is_contiguous() and eb.is_contiguous():
        _launch_flat(ea, eb, out, n_elem, out_dtype)
        return out
    if ea.dim() <= 4:
        _launch_strided(ea, eb, out, n_elem, shape, out_dtype)
        return out
    # The strided kernel addresses at most four dimensions; for a higher-rank
    # broadcast, materialise the expanded operands (which also resolves the
    # zero-stride broadcast dims) and use the flat kernel. Previously the
    # rank>4 shape was truncated to its last four dims while ``n_elem`` still
    # covered every element, so the tail of the output was wrong.
    ea = ea.contiguous()
    eb = eb.contiguous()
    _launch_flat(ea, eb, out, n_elem, out_dtype)
    return out


def _fused_uniform(self, other, out, start, count):
    """Launch one fused kernel over slots [start, start+count) when they are uniform."""
    a0 = self[start]
    dtype = a0.dtype
    shape = tuple(a0.shape)
    if not a0.is_contiguous():
        return False
    b0 = other[start]
    if b0.dtype is not dtype or b0.shape != a0.shape or not b0.is_contiguous():
        return False
    for k in range(start + 1, start + count):
        a = self[k]
        b = other[k]
        if a.dtype is not dtype or a.shape != a0.shape or not a.is_contiguous():
            return False
        if b.dtype is not dtype or b.shape != a0.shape or not b.is_contiguous():
            return False

    n_elem = a0.numel()
    if n_elem > _FUSE_MAX_ELEM:
        return False

    # One allocation for the whole chunk, handed out as zero-copy views: a single
    # allocator call instead of one per output.
    chunk = torch.empty((count,) + shape, dtype=dtype, device=a0.device)
    outs = chunk.unbind(0)
    for k in range(count):
        out[start + k] = outs[k]
    if n_elem == 0:
        return True

    is_float = dtype in _FLOAT_DTYPES
    is_bool = dtype == torch.bool

    block = _BLOCK
    grid = ((n_elem + block - 1) // block, count)
    args = []
    for k in range(start, start + count):
        args.append(self[k])
        args.append(other[k])
    tail = start + count - 1
    for _ in range(_FUSED_SLOTS - count):
        args.append(self[tail])
        args.append(other[tail])
    _maximum_fused16[grid](
        *args,
        chunk,
        n_elem,
        BLOCK=block,
        IS_FLOAT=is_float,
        IS_BOOL=is_bool,
        EVEN=(n_elem % block) == 0,
        num_warps=_NUM_WARPS,
    )
    return True


def run(self, other):
    if len(self) == 0:
        # Same precondition and wording as ATen / the generic executor.
        raise RuntimeError("Tensor list must have at least one tensor.")
    if len(self) != len(other):
        # Match ATen's ``.List`` contract instead of failing with an
        # IndexError from the pairing loop.
        raise RuntimeError(
            "Tensor lists must have the same number of tensors, "
            f"got {len(self)} and {len(other)}"
        )
    n_pairs = len(self)
    out = [None] * n_pairs
    i = 0
    while i < n_pairs:
        count = n_pairs - i
        if count > _FUSED_SLOTS:
            count = _FUSED_SLOTS
        if count > 1 and _fused_uniform(self, other, out, i, count):
            i += count
            continue
        out[i] = _pair_maximum(self[i], other[i])
        i += 1
    return out


# ---------------------------------------------------------------------------
# Formal Kunlunxin backend registration wrapper for aten::_foreach_maximum.List.
# The generated candidate (frozen SHA 45274b61...) supplies the kernel; the
# repair pass fixed its output-layout, rank>4, mixed-dtype and list-length
# contracts to match ATen, and this wrapper supplies the registered entry point
# and its debug record.
# ---------------------------------------------------------------------------
def _foreach_maximum_List(self, other):
    """Registered out-of-place ``aten::_foreach_maximum.List`` entry point."""
    logger.debug("GEMS _FOREACH_MAXIMUM")
    return run(self, other)
