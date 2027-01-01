import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.indexing import contiguous_strides

_generic_scatter_reduce = importlib.import_module("flag_gems.ops.scatter_reduce")
_reduce_stats = _generic_scatter_reduce.reduce_stats
_reduce_src = _generic_scatter_reduce.reduce_src

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# tle.raw hand-written XTDK (xpu3) payload: O(N) 2D last-dim scatter_reduce.
# Each thread owns disjoint output rows and writes them completely (no atomics,
# no fold); per row the output is tiled in LM and the (index,src) streamed and
# reduced -> replaces the O(numel*dim) pull kernel.  fp32 + 2D + dim=-1 +
# index.shape==inp.shape==src.shape only; anything else or any failure falls
# back to the existing Triton kernels (functional safety net).
#
# The payload is loaded via tle.raw object= loader, which only exists on newer
# tle builds; on older environments the decorator raises at import time (e.g.
# "RawJITFunction.__init__() got an unexpected keyword argument object").  The
# whole declaration is guarded so an unsupported tle leaves _HAS_RAW False and
# the pure-Triton kernels run instead -- a failure here must never crash the
# vendor-lib import (same pattern as ops/amin.py and ops/reflection_pad1d.py).
# ---------------------------------------------------------------------------
_SR_NCLU = 12  # P800: 12 clusters x 64 cores
_SR_RC = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}

try:
    import triton.experimental.tle.language as _tle

    _HAS_TLE = True
except Exception:  # pragma: no cover
    _HAS_TLE = False

_HAS_RAW = False
if _HAS_TLE:
    try:
        import os as _os

        import triton.experimental.tle as _tle_ext

        _RAW_DIR = _os.path.dirname(_os.path.abspath(__file__))
        _SR_OBJ = _os.path.join(
            _os.path.dirname(_RAW_DIR), "payload", "obj", "scatter_reduce.o"
        )

        @_tle_ext.raw.dialect("xpu3", object=_SR_OBJ, arch=3)
        def sr_reduce_f32(inp, index, src, out, rows, cols, reduce, include_self): ...

        @triton.jit(do_not_specialize=["rows", "cols", "reduce", "include_self"])
        def _raw_sr_reduce(Inp, Index, Src, Out, rows, cols, reduce, include_self):
            _tle.raw.call(
                sr_reduce_f32, (Inp, Index, Src, Out, rows, cols, reduce, include_self)
            )

        _HAS_RAW = True
    except Exception:  # pragma: no cover
        _HAS_RAW = False


@triton.jit(do_not_specialize=["length"])
def _scalar_forward_kernel(
    length, X, INDEX, S, Y, REDUCE: tl.constexpr, INCLUDE: tl.constexpr
):
    lane = tl.arange(0, 64)
    live = lane < length
    index = tl.load(INDEX + lane, live, other=0)
    # One update cannot collide.  Avoid the atomic product CAS used by the
    # generic multi-element kernels; do not carry ``tl.device_assert`` (the
    # XPU3 linker has no ``__assert_fail`` symbol).
    T: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    x = tl.load(X + lane, live, other=0).to(T)
    src = tl.load(S + lane, live, other=0).to(T)
    if not INCLUDE:
        value = src
    elif REDUCE == "sum":
        value = x + src
    elif REDUCE == "prod":
        value = x * src
    elif REDUCE == "mean":
        value = (x + src) / 2.0
    elif REDUCE == "amax":
        value = tl.where((x != x) | (src != src), float("nan"), tl.maximum(x, src))
    else:
        value = tl.where((x != x) | (src != src), float("nan"), tl.minimum(x, src))
    # Invalid indices must not overwrite the original destination.
    tl.store(
        Y + lane,
        tl.where(index == 0, value, x).to(Y.dtype.element_ty),
        live,
    )


def _scalar_scatter_layout(*tensors):
    """Match ``flag_gems.ops.scatter_reduce.scalar_scatter_layout``."""
    return any((t.ndim == 0 for t in tensors)) and all(
        (t.ndim <= 1 and t.numel() == 1 for t in tensors)
    )


def _scalar_scatter_forward(inp, dim, index, src, reduce, include_self):
    if reduce not in _REDUCTIONS:
        raise RuntimeError(
            f"reduce argument must be either sum, prod, mean, amax or amin, got {reduce}"
        )
    if dim not in (-1, 0):
        raise IndexError("dimension out of range for scalar scatter")
    if src.dtype != inp.dtype or index.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            "scalar scatter requires matching value dtypes and integer indices"
        )
    if src.device != inp.device or index.device != inp.device:
        raise RuntimeError("scalar scatter tensors must be on the same device")
    out = torch.empty((1,), dtype=inp.dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        _scalar_forward_kernel[1,](
            inp.numel(),
            torch.as_strided(inp, (1,), (1,)),
            torch.as_strided(index, (1,), (1,)),
            torch.as_strided(src, (1,), (1,)),
            out,
            reduce,
            include_self,
            enable_fp_fusion=False,
        )
    if inp.ndim == 0:
        return torch.as_strided(out, (), ())
    return out


@libentry()
@triton.jit
def _scatter_reduce_kernel(
    inp,
    index,
    src,
    out,
    input_size0,
    input_size1,
    input_size2,
    index_size0,
    index_size1,
    index_size2,
    src_size1,
    src_size2,
    DIM: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    output_offset = tl.program_id(0)
    z = output_offset % input_size2
    y = (output_offset // input_size2) % input_size1
    x = output_offset // (input_size1 * input_size2)
    source_dim_offsets = tl.arange(0, BLOCK)

    if DIM == 0:
        valid_base = (y < index_size1) & (z < index_size2)
        dim_size = index_size0
        index_base = y * index_size2 + z
        src_base = y * src_size2 + z
        index_stride = index_size1 * index_size2
        src_stride = src_size1 * src_size2
        destination = x
    elif DIM == 1:
        valid_base = (x < index_size0) & (z < index_size2)
        dim_size = index_size1
        index_base = x * index_size1 * index_size2 + z
        src_base = x * src_size1 * src_size2 + z
        index_stride = index_size2
        src_stride = src_size2
        destination = y
    else:
        valid_base = (x < index_size0) & (y < index_size1)
        dim_size = index_size2
        index_base = x * index_size1 * index_size2 + y * index_size2
        src_base = x * src_size1 * src_size2 + y * src_size2
        index_stride = 1
        src_stride = 1
        destination = z

    valid = valid_base & (source_dim_offsets < dim_size)
    index_offsets = index_base + source_dim_offsets * index_stride
    src_offsets = src_base + source_dim_offsets * src_stride
    indices = tl.load(index + index_offsets, mask=valid, other=-1)
    selected = valid & (indices == destination)
    values = tl.load(src + src_offsets, mask=selected, other=0.0).to(tl.float32)
    self_value = tl.load(inp + output_offset).to(tl.float32)
    selected_count = tl.sum(selected.to(tl.int32), axis=0)

    if REDUCE == 0:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        if INCLUDE_SELF:
            reduced += self_value
    elif REDUCE == 1:
        reduced = 1.0
        for offset in tl.static_range(BLOCK):
            valid_offset = valid_base & (offset < dim_size)
            index_value = tl.load(
                index + index_base + offset * index_stride,
                mask=valid_offset,
                other=-1,
            )
            value = tl.load(
                src + src_base + offset * src_stride,
                mask=valid_offset,
                other=1.0,
            ).to(tl.float32)
            reduced *= tl.where(index_value == destination, value, 1.0)
        if INCLUDE_SELF:
            reduced *= self_value
    elif REDUCE == 2:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        count = selected_count
        if INCLUDE_SELF:
            reduced += self_value
            count += 1
        reduced /= count
    elif REDUCE == 3:
        reduced = tl.max(tl.where(selected, values, -float("inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.maximum(reduced, self_value)
    else:
        reduced = tl.min(tl.where(selected, values, float("inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.minimum(reduced, self_value)

    if not INCLUDE_SELF:
        reduced = tl.where(selected_count == 0, self_value, reduced)
    tl.store(out + output_offset, reduced)


@libentry()
@triton.jit(do_not_specialize=["input_dim_size", "source_dim_size", "inner_size"])
def _scatter_reduce_prod_kernel(
    inp,
    index,
    src,
    out,
    input_dim_size,
    source_dim_size,
    inner_size,
    INCLUDE_SELF: tl.constexpr,
):
    output_offset = tl.program_id(0)
    inner_offset = output_offset % inner_size
    output_dim_offset = (output_offset // inner_size) % input_dim_size
    outer_offset = output_offset // (input_dim_size * inner_size)
    self_value = tl.load(inp + output_offset).to(tl.float32)
    product = self_value if INCLUDE_SELF else 1.0
    selected_count = 0

    source_dim_offset = 0
    while source_dim_offset < source_dim_size:
        source_offset = (
            outer_offset * source_dim_size + source_dim_offset
        ) * inner_size + inner_offset
        selected = tl.load(index + source_offset) == output_dim_offset
        value = tl.load(src + source_offset).to(tl.float32)
        product = tl.where(selected, product * value, product)
        selected_count += selected.to(tl.int32)
        source_dim_offset += 1

    if not INCLUDE_SELF:
        product = tl.where(selected_count == 0, self_value, product)
    tl.store(out + output_offset, product)


@libentry()
@triton.jit
def _scatter_reduce_prod_3d_kernel(
    inp,
    index,
    src,
    out,
    input_size0,
    input_size1,
    input_size2,
    index_size0,
    index_size1,
    index_size2,
    src_size1,
    src_size2,
    DIM: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
):
    output_offset = tl.program_id(0)
    z = output_offset % input_size2
    y = (output_offset // input_size2) % input_size1
    x = output_offset // (input_size1 * input_size2)
    self_value = tl.load(inp + output_offset).to(tl.float32)

    if DIM == 0:
        valid_base = (y < index_size1) & (z < index_size2)
        dim_size = index_size0
        index_base = y * index_size2 + z
        src_base = y * src_size2 + z
        index_stride = index_size1 * index_size2
        src_stride = src_size1 * src_size2
        destination = x
    elif DIM == 1:
        valid_base = (x < index_size0) & (z < index_size2)
        dim_size = index_size1
        index_base = x * index_size1 * index_size2 + z
        src_base = x * src_size1 * src_size2 + z
        index_stride = index_size2
        src_stride = src_size2
        destination = y
    else:
        valid_base = (x < index_size0) & (y < index_size1)
        dim_size = index_size2
        index_base = x * index_size1 * index_size2 + y * index_size2
        src_base = x * src_size1 * src_size2 + y * src_size2
        index_stride = 1
        src_stride = 1
        destination = z

    product = self_value if INCLUDE_SELF else 1.0
    selected_count = 0
    offset = 0
    if valid_base:
        while offset < dim_size:
            index_value = tl.load(index + index_base + offset * index_stride)
            value = tl.load(src + src_base + offset * src_stride).to(tl.float32)
            matched = index_value == destination
            product = tl.where(matched, product * value, product)
            selected_count += matched.to(tl.int32)
            offset += 1
    if not INCLUDE_SELF:
        product = tl.where(selected_count == 0, self_value, product)
    tl.store(out + output_offset, product)


@libentry()
@triton.jit
def _scatter_reduce_2d_kernel(
    inp,
    index,
    src,
    out,
    input_size0,
    input_size1,
    index_size0,
    index_size1,
    src_size1,
    DIM: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    output_offset = tl.program_id(0)
    y = output_offset % input_size1
    x = output_offset // input_size1
    offsets = tl.arange(0, BLOCK)
    if DIM == 0:
        valid_base = y < index_size1
        dim_size, index_base, src_base = index_size0, y, y
        index_stride, src_stride, destination = index_size1, src_size1, x
    else:
        valid_base = x < index_size0
        dim_size, index_base, src_base = index_size1, x * index_size1, x * src_size1
        index_stride, src_stride, destination = 1, 1, y

    valid = valid_base & (offsets < dim_size)
    indices = tl.load(index + index_base + offsets * index_stride, mask=valid, other=-1)
    selected = valid & (indices == destination)
    values = tl.load(
        src + src_base + offsets * src_stride, mask=selected, other=0.0
    ).to(tl.float32)
    self_value = tl.load(inp + output_offset).to(tl.float32)
    selected_count = tl.sum(selected.to(tl.int32), axis=0)
    if REDUCE == 0:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        if INCLUDE_SELF:
            reduced += self_value
    elif REDUCE == 1:
        reduced = 1.0
        for offset in tl.static_range(BLOCK):
            valid_offset = valid_base & (offset < dim_size)
            index_value = tl.load(
                index + index_base + offset * index_stride, mask=valid_offset, other=-1
            )
            value = tl.load(
                src + src_base + offset * src_stride, mask=valid_offset, other=1.0
            ).to(tl.float32)
            reduced *= tl.where(valid_offset & (index_value == destination), value, 1.0)
        if INCLUDE_SELF:
            reduced *= self_value
    elif REDUCE == 2:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        count = selected_count
        if INCLUDE_SELF:
            reduced += self_value
            count += 1.0
        reduced /= count
    elif REDUCE == 3:
        reduced = tl.max(tl.where(selected, values, float("-inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.maximum(reduced, self_value)
    else:
        reduced = tl.min(tl.where(selected, values, float("inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.minimum(reduced, self_value)
    if not INCLUDE_SELF:
        reduced = tl.where(selected_count == 0, self_value, reduced)
    tl.store(out + output_offset, reduced)


@libentry()
@triton.jit
def _scatter_reduce_general_kernel(
    inp,
    index,
    src,
    out,
    s0,
    s1,
    s2,
    s3,
    s4,
    i0,
    i1,
    i2,
    i3,
    i4,
    r0,
    r1,
    r2,
    r3,
    r4,
    DIM: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    output_offset = tl.program_id(0).to(tl.int64)
    rem = output_offset
    c0 = rem // (s1 * s2 * s3 * s4)
    rem = rem % (s1 * s2 * s3 * s4)
    c1 = rem // (s2 * s3 * s4)
    rem = rem % (s2 * s3 * s4)
    c2 = rem // (s3 * s4)
    rem = rem % (s3 * s4)
    c3 = rem // s4
    c4 = rem % s4

    istr0 = i1 * i2 * i3 * i4
    istr1 = i2 * i3 * i4
    istr2 = i3 * i4
    istr3 = i4
    istr4 = 1
    rstr0 = r1 * r2 * r3 * r4
    rstr1 = r2 * r3 * r4
    rstr2 = r3 * r4
    rstr3 = r4
    rstr4 = 1

    if DIM == 0:
        valid_fp = (c1 < i1) & (c2 < i2) & (c3 < i3) & (c4 < i4)
        index_base = c1 * istr1 + c2 * istr2 + c3 * istr3 + c4 * istr4
        src_base = c1 * rstr1 + c2 * rstr2 + c3 * rstr3 + c4 * rstr4
        index_stride = istr0
        src_stride = rstr0
        dim_size = i0
        destination = c0
    elif DIM == 1:
        valid_fp = (c0 < i0) & (c2 < i2) & (c3 < i3) & (c4 < i4)
        index_base = c0 * istr0 + c2 * istr2 + c3 * istr3 + c4 * istr4
        src_base = c0 * rstr0 + c2 * rstr2 + c3 * rstr3 + c4 * rstr4
        index_stride = istr1
        src_stride = rstr1
        dim_size = i1
        destination = c1
    elif DIM == 2:
        valid_fp = (c0 < i0) & (c1 < i1) & (c3 < i3) & (c4 < i4)
        index_base = c0 * istr0 + c1 * istr1 + c3 * istr3 + c4 * istr4
        src_base = c0 * rstr0 + c1 * rstr1 + c3 * rstr3 + c4 * rstr4
        index_stride = istr2
        src_stride = rstr2
        dim_size = i2
        destination = c2
    elif DIM == 3:
        valid_fp = (c0 < i0) & (c1 < i1) & (c2 < i2) & (c4 < i4)
        index_base = c0 * istr0 + c1 * istr1 + c2 * istr2 + c4 * istr4
        src_base = c0 * rstr0 + c1 * rstr1 + c2 * rstr2 + c4 * rstr4
        index_stride = istr3
        src_stride = rstr3
        dim_size = i3
        destination = c3
    else:
        valid_fp = (c0 < i0) & (c1 < i1) & (c2 < i2) & (c3 < i3)
        index_base = c0 * istr0 + c1 * istr1 + c2 * istr2 + c3 * istr3
        src_base = c0 * rstr0 + c1 * rstr1 + c2 * rstr2 + c3 * rstr3
        index_stride = istr4
        src_stride = rstr4
        dim_size = i4
        destination = c4

    offsets = tl.arange(0, BLOCK)
    valid = valid_fp & (offsets < dim_size)
    indices = tl.load(index + index_base + offsets * index_stride, mask=valid, other=-1)
    selected = valid & (indices == destination)
    values = tl.load(
        src + src_base + offsets * src_stride, mask=selected, other=0.0
    ).to(tl.float32)
    self_value = tl.load(inp + output_offset).to(tl.float32)
    selected_count = tl.sum(selected.to(tl.int32), axis=0)
    if REDUCE == 0:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        if INCLUDE_SELF:
            reduced += self_value
    elif REDUCE == 1:
        reduced = 1.0
        offset = 0
        while offset < dim_size:
            valid_offset = valid_fp & (offset < dim_size)
            index_value = tl.load(
                index + index_base + offset * index_stride,
                mask=valid_offset,
                other=-1,
            )
            value = tl.load(
                src + src_base + offset * src_stride,
                mask=valid_offset,
                other=1.0,
            ).to(tl.float32)
            reduced *= tl.where(valid_offset & (index_value == destination), value, 1.0)
            offset += 1
        if INCLUDE_SELF:
            reduced *= self_value
    elif REDUCE == 2:
        reduced = tl.sum(tl.where(selected, values, 0.0), axis=0)
        count = selected_count
        if INCLUDE_SELF:
            reduced += self_value
            count += 1
        reduced /= count
    elif REDUCE == 3:
        reduced = tl.max(tl.where(selected, values, float("-inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.maximum(reduced, self_value)
    else:
        reduced = tl.min(tl.where(selected, values, float("inf")), axis=0)
        if INCLUDE_SELF:
            reduced = tl.minimum(reduced, self_value)
    if not INCLUDE_SELF:
        reduced = tl.where(selected_count == 0, self_value, reduced)
    tl.store(out + output_offset, reduced)


@libentry()
@triton.jit
def _scatter_reduce_prod_general_kernel(
    inp,
    index,
    src,
    out,
    s0,
    s1,
    s2,
    s3,
    s4,
    i0,
    i1,
    i2,
    i3,
    i4,
    r0,
    r1,
    r2,
    r3,
    r4,
    DIM: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
):
    output_offset = tl.program_id(0).to(tl.int64)
    rem = output_offset
    c0 = rem // (s1 * s2 * s3 * s4)
    rem = rem % (s1 * s2 * s3 * s4)
    c1 = rem // (s2 * s3 * s4)
    rem = rem % (s2 * s3 * s4)
    c2 = rem // (s3 * s4)
    rem = rem % (s3 * s4)
    c3 = rem // s4
    c4 = rem % s4

    istr0 = i1 * i2 * i3 * i4
    istr1 = i2 * i3 * i4
    istr2 = i3 * i4
    istr3 = i4
    istr4 = 1
    rstr0 = r1 * r2 * r3 * r4
    rstr1 = r2 * r3 * r4
    rstr2 = r3 * r4
    rstr3 = r4
    rstr4 = 1

    if DIM == 0:
        valid_fp = (c1 < i1) & (c2 < i2) & (c3 < i3) & (c4 < i4)
        index_base = c1 * istr1 + c2 * istr2 + c3 * istr3 + c4 * istr4
        src_base = c1 * rstr1 + c2 * rstr2 + c3 * rstr3 + c4 * rstr4
        index_stride = istr0
        src_stride = rstr0
        dim_size = i0
        destination = c0
    elif DIM == 1:
        valid_fp = (c0 < i0) & (c2 < i2) & (c3 < i3) & (c4 < i4)
        index_base = c0 * istr0 + c2 * istr2 + c3 * istr3 + c4 * istr4
        src_base = c0 * rstr0 + c2 * rstr2 + c3 * rstr3 + c4 * rstr4
        index_stride = istr1
        src_stride = rstr1
        dim_size = i1
        destination = c1
    elif DIM == 2:
        valid_fp = (c0 < i0) & (c1 < i1) & (c3 < i3) & (c4 < i4)
        index_base = c0 * istr0 + c1 * istr1 + c3 * istr3 + c4 * istr4
        src_base = c0 * rstr0 + c1 * rstr1 + c3 * rstr3 + c4 * rstr4
        index_stride = istr2
        src_stride = rstr2
        dim_size = i2
        destination = c2
    elif DIM == 3:
        valid_fp = (c0 < i0) & (c1 < i1) & (c2 < i2) & (c4 < i4)
        index_base = c0 * istr0 + c1 * istr1 + c2 * istr2 + c4 * istr4
        src_base = c0 * rstr0 + c1 * rstr1 + c2 * rstr2 + c4 * rstr4
        index_stride = istr3
        src_stride = rstr3
        dim_size = i3
        destination = c3
    else:
        valid_fp = (c0 < i0) & (c1 < i1) & (c2 < i2) & (c3 < i3)
        index_base = c0 * istr0 + c1 * istr1 + c2 * istr2 + c3 * istr3
        src_base = c0 * rstr0 + c1 * rstr1 + c2 * rstr2 + c3 * rstr3
        index_stride = istr4
        src_stride = rstr4
        dim_size = i4
        destination = c4

    self_value = tl.load(inp + output_offset).to(tl.float32)
    product = self_value if INCLUDE_SELF else 1.0
    selected_count = 0
    offset = 0
    while offset < dim_size:
        index_value = tl.load(
            index + index_base + offset * index_stride, mask=valid_fp, other=-1
        )
        value = tl.load(
            src + src_base + offset * src_stride, mask=valid_fp, other=1.0
        ).to(tl.float32)
        matched = valid_fp & (index_value == destination)
        product = tl.where(matched, product * value, product)
        selected_count += matched.to(tl.int32)
        offset += 1
    if not INCLUDE_SELF:
        product = tl.where(selected_count == 0, self_value, product)
    tl.store(out + output_offset, product)


@libentry()
@triton.jit(do_not_specialize=["K", "N"])
def _scatter_reduce_backward_stats_kernel(
    G,
    X,
    I,
    S,
    R,
    DX,
    A,
    K,
    N,
    D: tl.constexpr,
    RPP: tl.constexpr,
    TILES: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE: tl.constexpr,
    WIDE: tl.constexpr,
):
    # XPU3 vector width must be 64 lanes: D < 64 packs RPP = 64 // D rows
    # into one program; D > 64 splits each row into TILES = D // 64 column
    # tiles. Every load/store is a contiguous 64-lane chunk.
    pid = tl.program_id(0)
    row_block = pid // TILES
    tile = pid % TILES
    lane = tl.arange(0, 64)
    chunk = row_block * (RPP * D) + tile * 64
    local_row = lane // D
    col = (lane % D) + tile * 64
    XTYPE: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    DTYPE: tl.constexpr = X.dtype.element_ty
    x = tl.load(X + chunk + lane).to(XTYPE)
    g = tl.load(G + chunk + lane).to(XTYPE)
    result = tl.load(R + chunk + lane).to(XTYPE)
    count = tl.full((64,), 0, tl.int32)
    zeros = tl.full((64,), 0, tl.int32)
    winners = tl.full((64,), 0, tl.int32)
    product = tl.full((64,), 1.0, XTYPE)
    nonzero = tl.full((64,), 1.0, XTYPE)
    first_row = row_block * RPP
    for t in range(0, K * RPP):
        r = t // K
        j = t % K
        off = (first_row + r) * K + j
        index = tl.load(I + off)
        value = tl.load(S + off).to(XTYPE)
        valid = (index >= 0) & (index < D)
        match = valid & (local_row == r) & (col == index)
        count += match.to(tl.int32)
        zeros += (match & (value == 0)).to(tl.int32)
        winners += (match & (value == result)).to(tl.int32)
        product *= tl.where(match, value, 1.0)
        nonzero *= tl.where(match & (value != 0), value, 1.0)
    if REDUCE == "sum":
        dx = g
        distributed = g
        exclusive = g
    elif REDUCE == "mean":
        divisor = count + INCLUDE
        divisor = tl.maximum(divisor, 1)
        distributed = (g / divisor).to(DTYPE).to(XTYPE)
        dx = distributed
        exclusive = distributed
    elif REDUCE == "prod":
        safe_x = tl.where(x == 0, 1, x)
        masked_product = (
            tl.where(count > 0, tl.where(INCLUDE, safe_x, 1) * product, safe_x)
            .to(DTYPE)
            .to(XTYPE)
        )
        dx = ((g * masked_product).to(DTYPE).to(XTYPE) / safe_x).to(DTYPE).to(XTYPE)
        distributed = (g * result).to(DTYPE).to(XTYPE)
        excluded = (
            tl.where(count > 0, tl.where(INCLUDE, x, 1) * nonzero, x)
            .to(DTYPE)
            .to(XTYPE)
        )
        exclusive = (g * excluded).to(DTYPE).to(XTYPE)
    else:
        divisor = winners + (x == result).to(tl.int32)
        distributed = (g / divisor).to(DTYPE).to(XTYPE)
        dx = ((x == result).to(XTYPE) * distributed).to(DTYPE).to(XTYPE)
        exclusive = distributed
    if WIDE and REDUCE == "prod":
        start = tl.where(INCLUDE, x, 1.0)
        dist_wide = g * start * product
        excl_wide = g * start * nonzero
        dx_wide = g * product
        dx_wide = tl.where(count > 0, dx_wide, g)
        # Near the fp16 subnormal floor the rounded forward result loses
        # most mantissa bits; native autograd derives dx/ds from that rounded
        # value, so mirror its DTYPE intermediate rounding there.  In the
        # normal range the fp32 product matches native within tolerance and
        # the float64 reference more closely.
        mag = tl.where(result < 0.0, -result, result)
        normal = mag >= 6.103515625e-05
        dx = tl.where(normal, dx_wide, dx)
        distributed = tl.where(normal, dist_wide, distributed)
        exclusive = tl.where(normal, excl_wide, exclusive)
    if not INCLUDE:
        dx = tl.where(count > 0, 0, dx)
    tl.store(DX + chunk + lane, dx)
    tl.store(A + chunk + lane, distributed)
    tl.store(A + N + chunk + lane, exclusive)
    tl.store(A + 2 * N + chunk + lane, zeros)


_REDUCTIONS = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}


def _pow2_guard(value, limit):
    return 2 <= value <= limit and (value & (value - 1)) == 0


def _pad5(shape, fill=1):
    """Rank-pad a shape tuple to 5 entries (scatter_reduce supports <= 5D)."""
    return tuple(shape) + (fill,) * (5 - len(shape))


def _scatter_reduce_forward_impl(inp, dim, index, src, reduce, include_self):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE")
    if reduce not in _REDUCTIONS:
        raise RuntimeError(
            f"reduce argument must be either sum, prod, mean, amax or amin, got {reduce}"
        )
    if _scalar_scatter_layout(inp, index, src):
        return _scalar_scatter_forward(inp, dim, index, src, reduce, include_self)
    if inp.ndim == 0:
        raise RuntimeError(
            "scatter_reduce(): Expected self to have non-zero dimensionality"
        )
    if inp.ndim > 5:
        raise AssertionError(
            f"scatter_reduce supports up to 5D tensors, got {inp.ndim}D"
        )

    dim %= inp.ndim
    if index.ndim != inp.ndim or src.ndim != inp.ndim:
        raise RuntimeError(
            "index and src must have the same number of dimensions as self"
        )
    for axis, size in enumerate(index.shape):
        if size > src.shape[axis] or (axis != dim and size > inp.shape[axis]):
            raise RuntimeError(
                "index must not be larger than src or self outside the scatter dimension"
            )

    result = inp.contiguous().clone()
    if index.numel() == 0 or result.numel() == 0:
        return result

    index = index.contiguous()
    src = src.contiguous()

    if (
        _HAS_RAW
        and inp.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and inp.ndim == 2
        and (dim % inp.ndim) == inp.ndim - 1
        and tuple(index.shape) == tuple(inp.shape)
        and tuple(src.shape) == tuple(inp.shape)
        and reduce in _SR_RC
    ):
        try:
            rows, cols = inp.shape
            inp32 = inp.to(torch.float32).contiguous()
            src32 = src.to(torch.float32).contiguous()
            out32 = inp32.clone()
            idx32 = index.to(torch.int32).contiguous()
            with torch_device_fn.device(inp.device):
                _raw_sr_reduce[(_SR_NCLU,)](
                    inp32,
                    idx32,
                    src32,
                    out32,
                    rows,
                    cols,
                    _SR_RC[reduce],
                    1 if include_self else 0,
                )
            return out32.to(inp.dtype)
        except Exception:  # pragma: no cover
            logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE raw path failed, fallback")
            result = inp.contiguous().clone()
    block = triton.next_power_of_2(index.shape[dim])
    if block > 65536:
        raise RuntimeError(
            "Kunlunxin scatter_reduce supports at most 65536 source elements along dim"
        )

    outer_d = 1
    for s in index.shape[:dim]:
        outer_d *= s
    idx_dim = index.shape[dim]
    inner_d = 1
    for s in index.shape[dim + 1 :]:
        inner_d *= s
    outer_i = 1
    for s in inp.shape[:dim]:
        outer_i *= s
    in_dim = inp.shape[dim]
    inner_i = 1
    for s in inp.shape[dim + 1 :]:
        inner_i *= s
    src_dim = src.shape[dim]
    src_inner = 1
    for s in src.shape[dim + 1 :]:
        src_inner *= s

    if inp.ndim == 2 and reduce != "prod":
        with torch_device_fn.device(inp.device):
            _scatter_reduce_2d_kernel[(result.numel(),)](
                inp.contiguous(),
                index,
                src,
                result,
                *inp.shape,
                *index.shape,
                src.shape[1],
                DIM=dim,
                REDUCE=_REDUCTIONS[reduce],
                INCLUDE_SELF=include_self,
                BLOCK=block,
            )
        return result

    aligned = all(
        index.shape[d] == src.shape[d] == inp.shape[d]
        for d in range(inp.ndim)
        if d != dim
    )

    input_contiguous = inp.contiguous()
    with torch_device_fn.device(inp.device):
        if not aligned:
            sp = _pad5(inp.shape, 1)
            ip = _pad5(index.shape, 1)
            rp = _pad5(src.shape, 1)
            if reduce == "prod":
                _scatter_reduce_prod_general_kernel[(result.numel(),)](
                    input_contiguous,
                    index,
                    src,
                    result,
                    *sp,
                    *ip,
                    *rp,
                    DIM=dim,
                    INCLUDE_SELF=include_self,
                    isCloseVectorization=True,
                    buffer_size_limit=2048,
                )
            else:
                _scatter_reduce_general_kernel[(result.numel(),)](
                    input_contiguous,
                    index,
                    src,
                    result,
                    *sp,
                    *ip,
                    *rp,
                    DIM=dim,
                    REDUCE=_REDUCTIONS[reduce],
                    INCLUDE_SELF=include_self,
                    BLOCK=block,
                    isCloseVectorization=True,
                    buffer_size_limit=2048,
                )
        elif reduce == "prod":
            _scatter_reduce_prod_3d_kernel[(result.numel(),)](
                input_contiguous,
                index,
                src,
                result,
                outer_i,
                in_dim,
                inner_i,
                outer_d,
                idx_dim,
                inner_d,
                src_dim,
                src_inner,
                DIM=1,
                INCLUDE_SELF=include_self,
                isCloseVectorization=True,
                buffer_size_limit=2048,
            )
        else:
            _scatter_reduce_kernel[(result.numel(),)](
                input_contiguous,
                index,
                src,
                result,
                outer_i,
                in_dim,
                inner_i,
                outer_d,
                idx_dim,
                inner_d,
                src_dim,
                src_inner,
                DIM=1,
                REDUCE=_REDUCTIONS[reduce],
                INCLUDE_SELF=include_self,
                BLOCK=block,
                isCloseVectorization=True,
                buffer_size_limit=2048,
            )
    return result


def _scatter_reduce_backward_2d_fast(
    grad_output, self, dim, index, src, reduce, include_self, result
):
    """Multi-row stats/dx kernel (V >= 64 lanes) + generic gather for ds."""
    rows = self.shape[0]
    width = self.shape[1]
    k = index.shape[1]
    rpp = (64 // width) if width < 64 else 1
    tiles = (width // 64) if width > 64 else 1
    wide = (
        reduce == "prod" and self.dtype in (torch.float16, torch.bfloat16) and k >= 32
    )
    dx = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    ds = torch.empty(src.shape, dtype=src.dtype, device=src.device)
    aux = torch.empty(
        (3, self.numel()),
        dtype=torch.float32 if wide else self.dtype,
        device=self.device,
    )
    with torch_device_fn.device(self.device):
        _scatter_reduce_backward_stats_kernel[(rows // rpp) * tiles,](
            grad_output,
            self,
            index,
            src,
            result,
            dx,
            aux,
            k,
            self.numel(),
            D=width,
            RPP=rpp,
            TILES=tiles,
            REDUCE=reduce,
            INCLUDE=include_self,
            WIDE=wide,
            enable_fp_fusion=False,
        )
        _reduce_src[triton.cdiv(src.numel(), 256),](
            index,
            src,
            result,
            aux,
            ds,
            src.numel(),
            self.numel(),
            tuple(self.shape),
            tuple(src.shape),
            index.stride(),
            src.stride(),
            result.stride(),
            contiguous_strides(self.shape),
            dim,
            reduce,
            256,
            enable_fp_fusion=False,
        )
    return dx, ds


def _scatter_reduce_backward_impl(
    grad_output, self, dim, index, src, reduce, include_self, result, need_src=True
):
    if _scalar_scatter_layout(grad_output, self, index, src):
        if need_src and index.ndim == 0 and src.ndim == 1:
            raise RuntimeError(
                "scatter backward requires compatible index and src shapes"
            )
        values = _scatter_reduce_backward_impl(
            *(torch.as_strided(t, (1,), (1,)) for t in (grad_output, self)),
            dim,
            torch.as_strided(index, (1,), (1,)),
            torch.as_strided(src, (1,), (1,)),
            reduce,
            include_self,
            torch.as_strided(result, (1,), (1,)),
            need_src=need_src,
        )
        return tuple(
            (torch.as_strided(t, (), ()) if (t is not None and ref.ndim == 0) else t)
            for (t, ref) in zip(values, (self, src))
        )
    if not need_src:
        if reduce == "sum" and include_self:
            return grad_output, None
        src = src[tuple(slice(0, n) for n in index.shape)]
    if reduce not in ("sum", "mean", "prod", "amax", "amin"):
        raise ValueError("unsupported scatter reducer")
    if index.shape != src.shape:
        raise RuntimeError("scatter backward requires src.shape == index.shape")
    dim %= self.ndim
    width = self.shape[1] if self.ndim == 2 else 0
    rpp = (64 // width) if 0 < width < 64 else 1
    if (
        need_src
        and self.ndim == 2
        and dim == 1
        and self.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and src.dtype == self.dtype
        and result.dtype == self.dtype
        and grad_output.dtype == self.dtype
        and index.dtype in (torch.int32, torch.int64)
        and self.shape[0] == index.shape[0]
        and self.shape[0] > 0
        and width in (16, 32, 64, 128)
        and self.shape[0] % rpp == 0
        and _pow2_guard(index.shape[1], 128)
        and grad_output.device == self.device
        and index.device == self.device
        and src.device == self.device
        and result.device == self.device
        and grad_output.is_contiguous()
        and self.is_contiguous()
        and index.is_contiguous()
        and src.is_contiguous()
        and result.is_contiguous()
        and not grad_output.is_neg()
        and not self.is_neg()
        and not index.is_neg()
        and not src.is_neg()
        and not result.is_neg()
    ):
        return _scatter_reduce_backward_2d_fast(
            grad_output, self, dim, index, src, reduce, include_self, result
        )
    dx = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    ds = (
        torch.empty(src.shape, dtype=src.dtype, device=src.device) if need_src else None
    )
    wide = False
    aux = torch.empty(
        (3, self.numel()),
        dtype=torch.float32 if wide else self.dtype,
        device=self.device,
    )
    # Deterministic statistics kernels; the generic integer-atomic
    # ``linear_stats`` shortcut is unreliable on XPU3.
    with torch_device_fn.device(self.device):
        if self.numel():
            _reduce_stats[self.numel(),](
                grad_output,
                self,
                index,
                src,
                result,
                dx,
                aux,
                self.numel(),
                tuple(self.shape),
                tuple(src.shape),
                grad_output.stride(),
                self.stride(),
                index.stride(),
                src.stride(),
                result.stride(),
                dim,
                reduce,
                include_self,
                wide,
                min(256, triton.next_power_of_2(max(1, src.shape[dim]))),
                enable_fp_fusion=False,
            )
        if need_src and src.numel():
            _reduce_src[triton.cdiv(src.numel(), 256),](
                index,
                src,
                result,
                aux,
                ds,
                src.numel(),
                self.numel(),
                tuple(self.shape),
                tuple(src.shape),
                index.stride(),
                src.stride(),
                result.stride(),
                contiguous_strides(self.shape),
                dim,
                reduce,
                256,
                enable_fp_fusion=False,
            )
    return dx, ds


class _ScatterReduceFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, inp, dim, index, src, reduce, include_self):
        result = _scatter_reduce_forward_impl(
            inp, dim, index, src, reduce, include_self
        )
        ctx.save_for_backward(inp, index, src, result)
        ctx.dim = dim
        ctx.reduce = reduce
        ctx.include_self = include_self
        return result

    @staticmethod
    def backward(ctx, grad_output):
        inp, index, src, result = ctx.saved_tensors
        need_src = ctx.needs_input_grad[3]
        dx, ds = _scatter_reduce_backward_impl(
            grad_output,
            inp,
            ctx.dim,
            index,
            src,
            ctx.reduce,
            ctx.include_self,
            result,
            need_src=need_src,
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            None,
            None,
            ds if need_src else None,
            None,
            None,
        )


def scatter_reduce(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE")
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return _ScatterReduceFunction.apply(inp, dim, index, src, reduce, include_self)
    return _scatter_reduce_forward_impl(inp, dim, index, src, reduce, include_self)


def scatter_reduce_backward(
    grad_output, self, dim, index, src, reduce, include_self, result
):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE_BACKWARD")
    return _scatter_reduce_backward_impl(
        grad_output,
        self,
        dim,
        index,
        src,
        reduce,
        include_self,
        result,
        need_src=True,
    )


def scatter_reduce_(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE_")
    result = _scatter_reduce_forward_impl(inp, dim, index, src, reduce, include_self)
    inp.copy_(result)
    return inp


def scatter_reduce_out(inp, dim, index, src, reduce, *, include_self=True, out=None):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE_TWO_OUT")
    result = _scatter_reduce_forward_impl(inp, dim, index, src, reduce, include_self)
    if tuple(out.shape) != tuple(result.shape):
        out.resize_(result.shape)
    out.copy_(result)
    return out
