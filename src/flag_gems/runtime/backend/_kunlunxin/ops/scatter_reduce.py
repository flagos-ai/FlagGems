import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:  # XPU TLE fast path (2-D row-wise scatter reduce)
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE_FAST = True
except Exception:  # pragma: no cover - environment without tle
    tle = None
    TensorDescriptor = None
    _HAS_TLE_FAST = False

logger = logging.getLogger(__name__)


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
@triton.jit
def _scatter_reduce_oneshot_kernel(
    inp,
    index,
    src,
    out,
    input_size1,
    input_size2,
    index_size0,
    index_size1,
    index_size2,
    src_size1,
    src_size2,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One programme per output, scanning the whole scatter axis once.

    Aligned 3-D view ``(outer, scatter_dim, inner)``. The scatter axis is read
    as one ``BLOCK``-wide tile (no loop): the XPU unroll pass mis-lowers
    loop-carried select/reduce accumulators, so long axes use the staged
    partial/combine pair instead.
    """
    output_offset = tl.program_id(0)
    z = output_offset % input_size2
    y = (output_offset // input_size2) % input_size1
    x = output_offset // (input_size1 * input_size2)

    valid_base = (x < index_size0) & (z < index_size2)
    # Clamped coordinates keep the base inside the allocations even for the
    # unused positions of a narrowed prefix.
    x_safe = tl.minimum(x, index_size0 - 1)
    z_safe = tl.minimum(z, index_size2 - 1)
    index_base = x_safe * index_size1 * index_size2 + z_safe
    src_base = x_safe * src_size1 * src_size2 + z_safe
    destination = y

    lanes = tl.arange(0, BLOCK)
    valid = valid_base & (lanes < index_size1)
    safe = tl.minimum(lanes, index_size1 - 1)
    indices = tl.load(index + index_base + safe * index_size2).to(tl.int64)
    selected = valid & (indices == destination)
    values = tl.load(src + src_base + safe * src_size2).to(tl.float32)
    self_value = tl.load(inp + output_offset).to(tl.float32)

    if REDUCE == 1:
        # Signed log-magnitude product: no cross-lane multiply is available.
        # Selecting the raw value (not the log result) keeps one select type.
        # Three separate reductions in one XPU kernel trigger an intermittent
        # device launch exception, so pack the selected count and negative-sign
        # parity into a single int32 reduction.
        neg_mask = selected & (values.to(tl.int32, bitcast=True) < 0)
        packed = tl.sum(selected.to(tl.int32) * 65536 + neg_mask.to(tl.int32), axis=0)
        selected_count = packed // 65536
        negative = packed & 65535
        masked = tl.where(selected, values, 1.0)
        product = tl.exp(tl.sum(tl.log(tl.abs(masked)), axis=0))
        sign = tl.where((negative & 1) == 1, -1.0, 1.0)
        product = product * sign
        reduced = product * self_value if INCLUDE_SELF else product
    else:
        selected_count = tl.sum(selected.to(tl.int32), axis=0)
        if REDUCE == 0:
            total = tl.sum(tl.where(selected, values, 0.0), axis=0)
            reduced = total + self_value if INCLUDE_SELF else total
        elif REDUCE == 2:
            total = tl.sum(tl.where(selected, values, 0.0), axis=0)
            numerator = total + self_value if INCLUDE_SELF else total
            denominator = selected_count + 1 if INCLUDE_SELF else selected_count
            reduced = numerator / tl.maximum(denominator, 1)
        elif REDUCE == 3:
            total = tl.max(tl.where(selected, values, -float("inf")), axis=0)
            reduced = tl.maximum(total, self_value) if INCLUDE_SELF else total
        else:
            total = tl.min(tl.where(selected, values, float("inf")), axis=0)
            reduced = tl.minimum(total, self_value) if INCLUDE_SELF else total

    if not INCLUDE_SELF:
        reduced = tl.where(selected_count == 0, self_value, reduced)
    tl.store(out + output_offset, reduced)


@libentry()
@triton.jit(do_not_specialize=["nchunks"])
def _scatter_reduce_partial_kernel(
    index,
    src,
    part_val,
    part_aux,
    nchunks,
    input_size1,
    input_size2,
    index_size0,
    index_size1,
    index_size2,
    src_size1,
    src_size2,
    REDUCE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-(output, chunk) partial reduction for a long scatter axis."""
    output_offset = tl.program_id(0)
    chunk = tl.program_id(1)
    z = output_offset % input_size2
    y = (output_offset // input_size2) % input_size1
    x = output_offset // (input_size1 * input_size2)

    valid_base = (x < index_size0) & (z < index_size2)
    x_safe = tl.minimum(x, index_size0 - 1)
    z_safe = tl.minimum(z, index_size2 - 1)
    index_base = x_safe * index_size1 * index_size2 + z_safe
    src_base = x_safe * src_size1 * src_size2 + z_safe
    destination = y

    lanes = tl.arange(0, BLOCK)
    offsets = chunk * BLOCK + lanes
    valid = valid_base & (offsets < index_size1)
    safe = tl.minimum(offsets, index_size1 - 1)
    indices = tl.load(index + index_base + safe * index_size2).to(tl.int64)
    selected = valid & (indices == destination)
    values = tl.load(src + src_base + safe * src_size2).to(tl.float32)
    slot = output_offset * nchunks + chunk

    if REDUCE == 0:
        tl.store(part_val + slot, tl.sum(tl.where(selected, values, 0.0), axis=0))
    elif REDUCE == 1:
        masked = tl.where(selected, values, 1.0)
        tl.store(part_val + slot, tl.sum(tl.log(tl.abs(masked)), axis=0))
        marker = (2 + (values.to(tl.int32, bitcast=True) < 0).to(tl.int32)) * (
            selected.to(tl.int32)
        )
        tl.store(part_aux + slot, tl.sum(marker, axis=0))
    elif REDUCE == 2:
        tl.store(part_val + slot, tl.sum(tl.where(selected, values, 0.0), axis=0))
    elif REDUCE == 3:
        tl.store(
            part_val + slot,
            tl.max(tl.where(selected, values, -float("inf")), axis=0),
        )
    else:
        tl.store(
            part_val + slot,
            tl.min(tl.where(selected, values, float("inf")), axis=0),
        )
    if REDUCE != 1:
        tl.store(part_aux + slot, tl.sum(selected.to(tl.int32), axis=0))


@libentry()
@triton.jit(do_not_specialize=["nchunks"])
def _scatter_reduce_combine_kernel(
    inp,
    part_val,
    part_aux,
    out,
    nchunks,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fold the per-chunk partials of one output and apply self."""
    output_offset = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    valid = lanes < nchunks
    safe = tl.minimum(lanes, nchunks - 1)
    slots = output_offset * nchunks + safe
    values = tl.load(part_val + slots)
    self_value = tl.load(inp + output_offset).to(tl.float32)

    aux = tl.load(part_aux + slots)
    if REDUCE == 0:
        total = tl.sum(tl.where(valid, values, 0.0), axis=0)
        count = tl.sum(tl.where(valid, aux, 0), axis=0)
        reduced = total + self_value if INCLUDE_SELF else total
    elif REDUCE == 1:
        log_sum = tl.sum(tl.where(valid, values, 0.0), axis=0)
        marker = tl.sum(tl.where(valid, aux, 0), axis=0)
        product = tl.exp(log_sum)
        product = product * tl.where((marker & 1) == 1, -1.0, 1.0)
        reduced = product * self_value if INCLUDE_SELF else product
    elif REDUCE == 2:
        total = tl.sum(tl.where(valid, values, 0.0), axis=0)
        count = tl.sum(tl.where(valid, aux, 0), axis=0)
        numerator = total + self_value if INCLUDE_SELF else total
        denominator = count + 1 if INCLUDE_SELF else count
        reduced = numerator / tl.maximum(denominator, 1)
    elif REDUCE == 3:
        total = tl.max(tl.where(valid, values, -float("inf")), axis=0)
        count = tl.sum(tl.where(valid, aux, 0), axis=0)
        reduced = tl.maximum(total, self_value) if INCLUDE_SELF else total
    else:
        total = tl.min(tl.where(valid, values, float("inf")), axis=0)
        count = tl.sum(tl.where(valid, aux, 0), axis=0)
        reduced = tl.minimum(total, self_value) if INCLUDE_SELF else total

    if not INCLUDE_SELF:
        if REDUCE == 1:
            reduced = tl.where(marker >= 2, reduced, self_value)
        else:
            reduced = tl.where(count == 0, self_value, reduced)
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


# ---------------------------------------------------------------------------
# 2-D row-wise fast path (contiguous, dim=-1, index/src shape == inp shape).
#
# One cluster program owns XR rows.  TMA bulk copies move index/src/inp rows
# into LM, a shared-memory accumulator (one flat slot per output element) is
# updated with shared-memory atomics via inline asm, and the result row is
# copied back with one bulk store.  This turns the previous O(N*dim) scan into
# O(N) work and fixes the native-vs-Gems gap on the benchmark shapes.
# ---------------------------------------------------------------------------


@triton.jit
def _tle_atomic_add_f32(val, ptr):
    tl.inline_asm_elementwise(
        asm="1: loada.w $0, $4; add.f.rn $1, $0, $3; storea.w $2, $1, $4; bneq $2, zero, 1b;",
        constraints="=&r,=&r,=&r,r,r",
        args=[val, ptr],
        dtype=(tl.int32, tl.float32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tle_atomic_add_i32(val, ptr):
    tl.inline_asm_elementwise(
        asm="1: loada.w $0, $4; add.s $1, $0, $3; storea.w $2, $1, $4; bneq $2, zero, 1b;",
        constraints="=&r,=&r,=&r,r,r",
        args=[val, ptr],
        dtype=(tl.int32, tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tle_atomic_max_f32(val, ptr):
    tl.inline_asm_elementwise(
        asm=(
            "1: loada.w $0, $4; setle.f $2, $0, $0; bneq $2, zero, 3f; addli $1, $0, 0; j 4f; 3: setle.f $2, $3, "
            "$0; bneq $2, zero, 5f; addli $1, $3, 0; j 4f; 5: addli $1, $0, 0; 4: storea.w $2, $1, $4; bneq $2, "
            "zero, 1b;"
        ),
        constraints="=&r,=&r,=&r,r,r",
        args=[val, ptr],
        dtype=(tl.int32, tl.float32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tle_atomic_min_f32(val, ptr):
    tl.inline_asm_elementwise(
        asm=(
            "1: loada.w $0, $4; setle.f $2, $0, $0; bneq $2, zero, 3f; addli $1, $0, 0; j 4f; 3: setle.f $2, $0, "
            "$3; bneq $2, zero, 5f; addli $1, $3, 0; j 4f; 5: addli $1, $0, 0; 4: storea.w $2, $1, $4; bneq $2, "
            "zero, 1b;"
        ),
        constraints="=&r,=&r,=&r,r,r",
        args=[val, ptr],
        dtype=(tl.int32, tl.float32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tle_bar_sm(dummy):
    tl.inline_asm_elementwise(
        asm="mfence { lm, sm }; csr_set csr3, $1; sync_group; add.s $0, $1, $1;",
        constraints="=r,r",
        args=[dummy],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tle_scatter_reduce_kernel(
    inp_desc,
    idx_desc,
    src_desc,
    out_desc,
    XR: tl.constexpr,
    K: tl.constexpr,
    CK: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    NEED_COUNT: tl.constexpr,
    IN_DT: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * XR
    bd = tl.full([64], 65535, tl.int32)
    rids = tl.broadcast_to(tl.arange(0, XR)[:, None], (XR, CK))
    lcols = tl.broadcast_to(tl.arange(0, CK)[None, :], (XR, CK))
    acc = tle.gpu.alloc([XR * K], tl.float32, layout=None, scope=tle.gpu.smem)
    ibuf = tle.gpu.alloc([XR, CK], tl.int64, layout=None, scope=tle.gpu.lmem)
    sbuf = tle.gpu.alloc([XR, CK], IN_DT, layout=None, scope=tle.gpu.lmem)
    bbuf = tle.gpu.alloc([XR, CK], IN_DT, layout=None, scope=tle.gpu.lmem)
    if REDUCE == 1:
        aux1 = tle.gpu.alloc([XR * K], tl.int32, layout=None, scope=tle.gpu.smem)
        aux2 = tle.gpu.alloc([XR * K], tl.int32, layout=None, scope=tle.gpu.smem)
    elif NEED_COUNT:
        cnt = tle.gpu.alloc([XR * K], tl.int32, layout=None, scope=tle.gpu.smem)

    if REDUCE == 3:
        init = tl.full([XR, CK], -float("inf"), tl.float32)
    elif REDUCE == 4:
        init = tl.full([XR, CK], float("inf"), tl.float32)
    else:
        init = tl.zeros([XR, CK], tl.float32)
    for c in tl.static_range(0, K, CK):
        lin = rids * K + (c + lcols)
        tl.store(tle.gpu.local_ptr(acc, (lin,)), init)
        if REDUCE == 1:
            z = tl.zeros([XR, CK], tl.int32)
            tl.store(tle.gpu.local_ptr(aux1, (lin,)), z)
            tl.store(tle.gpu.local_ptr(aux2, (lin,)), z)
        elif NEED_COUNT:
            tl.store(
                tle.gpu.local_ptr(cnt, (lin,)),
                tl.zeros([XR, CK], tl.int32),
            )
    _tle_bar_sm(bd)

    for c in tl.static_range(0, K, CK):
        tle.gpu.copy(idx_desc, ibuf, [XR, CK], [row0, c])
        tle.gpu.copy(src_desc, sbuf, [XR, CK], [row0, c])
        ii64 = tl.load(tle.gpu.local_ptr(ibuf, (rids, lcols)))
        # Validate the original int64 index before narrowing or using it as an
        # accumulator address: negative values, values >= K, or values that wrap
        # when narrowed must not reach memory. Invalid lanes are clamped to
        # column 0 (in-bounds); the host raises from the validator flags.
        zero64 = tl.full((), 0, tl.int64)
        limit64 = tl.full((), K, tl.int64)
        oob = (ii64 < zero64) | (ii64 >= limit64)
        ii = ii64.to(tl.int32)
        ii = tl.where(oob, 0, ii)
        vv = tl.load(tle.gpu.local_ptr(sbuf, (rids, lcols))).to(tl.float32)
        # ii is an absolute destination column in [0, K); the chunk offset
        # applies only to the source position just copied.
        lq = rids * K + ii
        q = tle.gpu.local_ptr(acc, (lq,))
        if REDUCE == 1:
            sbits = vv.to(tl.int32, bitcast=True)
            abits = sbits & 0x7FFFFFFF
            is_zero = abits == 0
            is_inf = abits == 0x7F800000
            is_nan = abits > 0x7F800000
            fin = (abits != 0) & (abits < 0x7F800000)
            logv = tl.where(fin, tl.log(tl.abs(vv)), 0.0)
            negbit = (sbits < 0).to(tl.int32)
            one = tl.full([XR, CK], 1, tl.int32)
            inc1 = is_zero.to(tl.int32) + (is_inf.to(tl.int32) << 16)
            inc2 = is_nan.to(tl.int32) + (one << 13) + (negbit << 26)
            _tle_atomic_add_f32(logv, q.to(tl.int64))
            _tle_atomic_add_i32(inc1, tle.gpu.local_ptr(aux1, (lq,)).to(tl.int64))
            _tle_atomic_add_i32(inc2, tle.gpu.local_ptr(aux2, (lq,)).to(tl.int64))
        else:
            if REDUCE == 3:
                _tle_atomic_max_f32(vv, q.to(tl.int64))
            elif REDUCE == 4:
                _tle_atomic_min_f32(vv, q.to(tl.int64))
            else:
                _tle_atomic_add_f32(vv, q.to(tl.int64))
            if NEED_COUNT:
                qc = tle.gpu.local_ptr(cnt, (lq,))
                _tle_atomic_add_i32(tl.full([XR, CK], 1, tl.int32), qc.to(tl.int64))
    _tle_bar_sm(bd)

    for c in tl.static_range(0, K, CK):
        tle.gpu.copy(inp_desc, bbuf, [XR, CK], [row0, c])
        lin = rids * K + (c + lcols)
        accv = tl.load(tle.gpu.local_ptr(acc, (lin,)))
        base = tl.load(tle.gpu.local_ptr(bbuf, (rids, lcols))).to(tl.float32)
        if REDUCE == 1:
            a1 = tl.load(tle.gpu.local_ptr(aux1, (lin,)))
            a2 = tl.load(tle.gpu.local_ptr(aux2, (lin,)))
            zcnt = a1 & 0xFFFF
            icnt = (a1 >> 16) & 0xFFFF
            ncnt = a2 & 0x1FFF
            tcnt = (a2 >> 13) & 0x1FFF
            neg = ((a2 >> 26) & 1).to(tl.int32)
            nan_cond = (ncnt > 0) | ((zcnt > 0) & (icnt > 0))
            negf = tl.where(neg == 1, -1.0, 1.0)
            finite_res = tl.exp(accv) * negf
            zbits = neg << 31
            zero_res = zbits.to(tl.float32, bitcast=True)
            inf_res = (zbits | 0x7F800000).to(tl.float32, bitcast=True)
            nan_res = tl.full([XR, CK], 0x7FC00000, tl.int32).to(
                tl.float32, bitcast=True
            )
            src_res = tl.where(
                nan_cond,
                nan_res,
                tl.where(zcnt > 0, zero_res, tl.where(icnt > 0, inf_res, finite_res)),
            )
            if INCLUDE_SELF:
                res = src_res * base
            else:
                res = tl.where(tcnt > 0, src_res, base)
        elif REDUCE == 2:
            cval = tl.load(tle.gpu.local_ptr(cnt, (lin,)))
            if INCLUDE_SELF:
                num = accv + base
                den = cval + 1
            else:
                num = accv
                den = cval
            mean = num / tl.maximum(den.to(tl.float32), 1.0)
            if INCLUDE_SELF:
                res = mean
            else:
                res = tl.where(cval > 0, mean, base)
        elif REDUCE == 0:
            if INCLUDE_SELF:
                res = accv + base
            else:
                cval = tl.load(tle.gpu.local_ptr(cnt, (lin,)))
                res = tl.where(cval > 0, accv, base)
        elif REDUCE == 3:
            if INCLUDE_SELF:
                res = tl.maximum(accv, base, propagate_nan=tl.PropagateNan.ALL)
            else:
                cval = tl.load(tle.gpu.local_ptr(cnt, (lin,)))
                res = tl.where(cval > 0, accv, base)
        else:
            if INCLUDE_SELF:
                res = tl.minimum(accv, base, propagate_nan=tl.PropagateNan.ALL)
            else:
                cval = tl.load(tle.gpu.local_ptr(cnt, (lin,)))
                res = tl.where(cval > 0, accv, base)
        tl.store(tle.gpu.local_ptr(bbuf, (rids, lcols)), res.to(IN_DT))
        tle.gpu.copy(bbuf, out_desc, [XR, CK], [row0, c])


@triton.jit
def _scatter_reduce_validate_kernel(index, bad_flags, K, N, BLOCK: tl.constexpr):
    """Count out-of-range int64 indices per program before the TLE fast path."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    idx = tl.load(index + offs, mask=mask, other=0)
    oob = mask & ((idx < 0) | (idx >= K))
    tl.store(bad_flags + pid, tl.sum(oob.to(tl.int32), axis=0))


_TLE_FAST_DTYPES = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}
# rows-per-program / chunk geometry: XR*CK stays modest so the per-core LM
# stack stays below the 8 KB hardware budget (XR must be 1 for K >= 1024).
_TLE_FAST_XR = {64: 64, 256: 16, 1024: 1, 4096: 1}


def _tle_scatter_reduce_fast(inp, dim, index, src, out, reduce, include_self):
    if not _HAS_TLE_FAST:
        return False
    if dim != 1 or inp.ndim != 2:
        return False
    if reduce not in ("sum", "prod", "mean", "amax", "amin"):
        return False
    if inp.dtype not in _TLE_FAST_DTYPES or out.dtype != inp.dtype:
        return False
    if src.dtype != inp.dtype or index.dtype != torch.int64:
        return False
    if not (
        inp.is_contiguous()
        and index.is_contiguous()
        and src.is_contiguous()
        and out.is_contiguous()
    ):
        return False
    if index.shape != inp.shape or src.shape != inp.shape:
        return False
    R, K = inp.shape
    XR = _TLE_FAST_XR.get(K)
    if XR is None or R < XR or R % XR != 0:
        return False
    CK = min(K, 1024)
    try:
        inp_desc = TensorDescriptor.from_tensor(inp, block_shape=[XR, CK])
        idx_desc = TensorDescriptor.from_tensor(index, block_shape=[XR, CK])
        src_desc = TensorDescriptor.from_tensor(src, block_shape=[XR, CK])
        out_desc = TensorDescriptor.from_tensor(out, block_shape=[XR, CK])
    except Exception:
        return False
    rid = _REDUCTIONS[reduce]
    need_count = rid != 1 and (
        reduce == "mean" or (not include_self and reduce in ("sum", "amax", "amin"))
    )
    n_index = index.numel()
    vblock = 1024
    vgrid = triton.cdiv(n_index, vblock)
    bad_flags = torch.empty((vgrid,), dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _scatter_reduce_validate_kernel[(vgrid,)](
            index, bad_flags, K, n_index, BLOCK=vblock
        )
        if any(bad_flags.tolist()):
            raise RuntimeError(
                f"index is out of bounds for dimension 1 with size {K} "
                f"in scatter_reduce (reduce={reduce})"
            )
        _tle_scatter_reduce_kernel[(R // XR,)](
            inp_desc,
            idx_desc,
            src_desc,
            out_desc,
            XR=XR,
            K=K,
            CK=CK,
            REDUCE=rid,
            INCLUDE_SELF=include_self,
            NEED_COUNT=need_count,
            IN_DT=_TLE_FAST_DTYPES[inp.dtype],
        )
    return True


_REDUCTIONS = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}
# Widest single-tile scan kept for the fixed-width kernels. Longer scatter
# axes use the staged partial/combine pair with _CHUNK_BLOCK-wide tiles.
_MAX_BLOCK = 4096
_CHUNK_BLOCK = 4096


def _pad5(shape, fill=1):
    """Rank-pad a shape tuple to the fixed 5-D decoder width."""
    return tuple(shape) + (fill,) * (5 - len(shape))


def _canonicalize_active_prefix(inp, dim, index, src, reduce, include_self):
    """Collapse an arbitrary-rank scatter to the aligned 3D form.

    Only ``index.size(axis)`` elements of the non-scatter axes are addressed,
    so narrowing ``inp``/``src`` to the active prefix makes the problem
    representable as ``(outer, scatter_dim, inner)``. This is used for the
    unaligned >5-D case, which the fixed-width 5-D decoder cannot express.
    """
    index_shape = tuple(int(size) for size in index.shape)
    active_inp = inp
    active_src = src
    for axis, size in enumerate(index_shape):
        active_src = active_src.narrow(axis, 0, size)
        if axis != dim:
            active_inp = active_inp.narrow(axis, 0, size)

    outer = 1
    for size in index_shape[:dim]:
        outer *= size
    inner = 1
    for size in index_shape[dim + 1 :]:
        inner *= size

    inp3 = active_inp.contiguous().reshape(outer, active_inp.size(dim), inner)
    index3 = index.contiguous().reshape(outer, index_shape[dim], inner)
    src3 = active_src.contiguous().reshape(outer, index_shape[dim], inner)
    active_result = scatter_reduce(
        inp3, 1, index3, src3, reduce, include_self=include_self
    ).reshape(tuple(active_inp.shape))

    if all(
        axis == dim or size == inp.size(axis) for axis, size in enumerate(index_shape)
    ):
        return active_result

    result = inp.contiguous().clone()
    result_active = result
    for axis, size in enumerate(index_shape):
        if axis != dim:
            result_active = result_active.narrow(axis, 0, size)
    result_active.copy_(active_result)
    return result


def scatter_reduce(inp, dim, index, src, reduce, *, include_self=True, _out=None):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE")
    if reduce not in _REDUCTIONS:
        raise RuntimeError(
            f"reduce argument must be either sum, prod, mean, amax or amin, got {reduce}"
        )
    if _out is None and (
        0 in (inp.ndim, index.ndim, src.ndim)
        or (torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad))
    ):
        from flag_gems.ops.scatter_reduce import _scatter_autograd

        return _scatter_autograd(
            scatter_reduce,
            [inp, src],
            dict(dim=dim, index=index, reduce=reduce, include_self=include_self),
        )
    if inp.ndim == 0:
        raise RuntimeError(
            "scatter_reduce(): Expected self to have non-zero dimensionality"
        )

    if dim < -inp.ndim or dim >= inp.ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{-inp.ndim}, {inp.ndim - 1}], but got {dim})"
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

    input_contiguous = inp.contiguous()
    if (
        _out is not None
        and _out.is_contiguous()
        and _out.shape == inp.shape
        and _out.dtype == inp.dtype
        and _out.device == inp.device
    ):
        result = _out
    else:
        result = input_contiguous.clone()
    if index.numel() == 0 or result.numel() == 0:
        if result.data_ptr() != input_contiguous.data_ptr():
            result.copy_(input_contiguous)
        return result

    if (
        _HAS_TLE_FAST
        and inp.ndim == 2
        and dim == 1
        and index.shape == inp.shape
        and src.shape == inp.shape
        and _tle_scatter_reduce_fast(inp, dim, index, src, result, reduce, include_self)
    ):
        return result

    index = index.contiguous()
    src = src.contiguous()
    block = triton.next_power_of_2(index.shape[dim])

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

    aligned = all(
        index.shape[d] == src.shape[d] == inp.shape[d]
        for d in range(inp.ndim)
        if d != dim
    )

    if not aligned and (inp.ndim > 5 or block > _MAX_BLOCK or reduce == "prod"):
        result.copy_(
            _canonicalize_active_prefix(inp, dim, index, src, reduce, include_self)
        )
        return result

    with torch_device_fn.device(inp.device):
        if block > _MAX_BLOCK:
            # Long scatter axis: no single tile can hold it, and a looped
            # accumulator mis-lowers on this backend, so reduce in two
            # loop-free kernels through a (output, chunk) partial buffer.
            nchunks = triton.cdiv(idx_dim, _CHUNK_BLOCK)
            part_val = torch.empty(
                result.numel() * nchunks, dtype=torch.float32, device=inp.device
            )
            part_aux = torch.empty(
                result.numel() * nchunks, dtype=torch.int32, device=inp.device
            )
            _scatter_reduce_partial_kernel[(result.numel(), nchunks)](
                index,
                src,
                part_val,
                part_aux,
                nchunks,
                in_dim,
                inner_i,
                outer_d,
                idx_dim,
                inner_d,
                src_dim,
                src_inner,
                REDUCE=_REDUCTIONS[reduce],
                BLOCK=_CHUNK_BLOCK,
            )
            _scatter_reduce_combine_kernel[(result.numel(),)](
                input_contiguous,
                part_val,
                part_aux,
                result,
                nchunks,
                REDUCE=_REDUCTIONS[reduce],
                INCLUDE_SELF=include_self,
                BLOCK=triton.next_power_of_2(nchunks),
            )
        elif inp.ndim == 2 and reduce != "prod":
            _scatter_reduce_2d_kernel[(result.numel(),)](
                input_contiguous,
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
        elif not aligned:
            sp = _pad5(inp.shape, 1)
            ip = _pad5(index.shape, 1)
            rp = _pad5(src.shape, 1)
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
            _scatter_reduce_oneshot_kernel[(result.numel(),)](
                input_contiguous,
                index,
                src,
                result,
                in_dim,
                inner_i,
                outer_d,
                idx_dim,
                inner_d,
                src_dim,
                src_inner,
                REDUCE=_REDUCTIONS[reduce],
                INCLUDE_SELF=include_self,
                BLOCK=block,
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


def scatter_reduce_(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE_")
    target = inp if inp.is_contiguous() else None
    result = scatter_reduce(
        inp, dim, index, src, reduce, include_self=include_self, _out=target
    )
    if result is inp:
        return inp
    inp.copy_(result)
    return inp


def scatter_reduce_out(inp, dim, index, src, reduce, *, include_self=True, out=None):
    logger.debug("GEMS_KUNLUNXIN SCATTER_REDUCE_TWO_OUT")
    if out is not None and out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype} instead"
        )
    target = (
        out
        if out is not None
        and out.is_contiguous()
        and out.shape == inp.shape
        and out.dtype == inp.dtype
        and out.device == inp.device
        else None
    )
    result = scatter_reduce(
        inp, dim, index, src, reduce, include_self=include_self, _out=target
    )
    if out is None:
        return result
    if result is not out:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
    return out


@triton.jit
def _row_counts(
    I,
    S,
    R,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    EXTREMA: tl.constexpr,
    T: tl.constexpr,
):
    # Assign each output to one program, so repeated indices cannot race.
    for dest in range(tl.program_id(0), N, tl.num_programs(0)):
        col = dest % D
        x = tl.load(R + dest).to(tl.float32)
        total = tl.full((T,), 0, tl.int32)
        ties = tl.full((T,), 0, tl.int32)
        for j in range(tl.cdiv(K, T)):
            lane = j * T + tl.arange(0, T)
            off = (dest // D) * K + lane
            idx = tl.load(I + off, lane < K, other=-1).to(tl.int32)
            hit = idx == col
            total += hit.to(tl.int32)
            if EXTREMA:
                v = tl.load(S + off, lane < K, other=0).to(tl.float32)
                ties += tl.where(hit, (x == v).to(tl.int32), 0)
        tl.store(C + dest, tl.sum(total, 0))
        if EXTREMA:
            tl.store(C + N + dest, tl.sum(ties, 0))


def count_rows(index, src, result, counts, dim, reduce):
    _row_counts[(min(result.numel(), 128),)](
        index,
        src,
        result,
        counts,
        result.numel(),
        src.shape[dim],
        result.shape[dim],
        reduce in ("amax", "amin"),
        256,
    )
