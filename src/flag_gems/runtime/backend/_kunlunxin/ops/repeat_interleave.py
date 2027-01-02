import logging
import math

import torch
import triton
from triton import language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import contiguous_cast
from flag_gems.utils.shape_utils import c_contiguous_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


@triton.jit
def repeat_interleave_self_int_kernel(
    in_ptr,
    out_ptr,
    numel,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    IS2: tl.constexpr,
    IS3: tl.constexpr,
    IS4: tl.constexpr,
    IS5: tl.constexpr,
    ISD: tl.constexpr,
    OSD: tl.constexpr,
    SDR: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program handles BLOCK consecutive *output* elements (contiguous
    # stores, which the XPU backend can vectorize); dims beyond ndim are size
    # 1 / stride 0 so a fixed 6-wide chain covers any input rank.
    # p is decomposed by the OUTPUT shapes (S0..S5 = S0..S_{n-1}, padded with
    # 1). The input offset of output index (i_0..i_{n-1}) is
    #   sum_j i_j * IS_j + (i_D // R - i_D) * ISD
    # with i_D = (p // OSD) % SDR (SDR = size of the output along `dim`,
    # OSD = the output's c-contiguous stride along `dim`).
    pid = ext.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < numel
    t = p
    i5 = t % S5
    t = t // S5
    i4 = t % S4
    t = t // S4
    i3 = t % S3
    t = t // S3
    i2 = t % S2
    t = t // S2
    i1 = t % S1
    t = t // S1
    i0 = t
    base = i0 * IS0 + i1 * IS1 + i2 * IS2 + i3 * IS3 + i4 * IS4 + i5 * IS5
    iD = (p // OSD) % SDR
    in_off = base + (iD // R - iD) * ISD
    val = tl.load(in_ptr + in_off, mask=m)
    tl.store(out_ptr + p, val, mask=m)


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    from flag_gems.ops.repeat_interleave import _uniform_input

    inp, repeats = _uniform_input(inp, repeats, dim)
    logger.debug("GEMS_KUNLUNXIN REPEAT_INTERLEAVE_SELF_INT")
    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )
    inp_shape = list(inp.shape)
    inp_stride = list(inp.stride())
    output_shape = list(inp.shape)

    if dim < 0:
        dim = dim + len(inp_shape)

    output_shape[dim] *= repeats

    if output_size is not None and output_size != output_shape[dim]:
        raise RuntimeError(
            "repeat_interleave: Invalid output_size, expected {} but got {}".format(
                output_shape[dim], output_size
            )
        )

    output = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)

    if output.numel() == 0:
        return output

    if (not inp.is_contiguous()) and len(inp_shape) <= 6:
        # Non-contiguous inputs: the broadcast copy below lowers the 0-stride
        # view into the XPU tiled local-memory path (gm2lm/lm2gm with a
        # 512-thread cluster), which miscompiles on XPU for some non-contiguous
        # shapes (illegal memory access / wrong values). Use a dedicated kernel
        # that iterates the output space with contiguous stores instead.
        n = len(inp_shape)
        is_pad = (inp_stride + [0] * (6 - n))[:6]
        o_strides = c_contiguous_stride(output_shape)
        osd = o_strides[dim]
        sdr = output_shape[dim]
        numel = output.numel()
        BLOCK = 2048
        grid = (triton.cdiv(numel, BLOCK),)
        repeat_interleave_self_int_kernel[grid](
            inp,
            output,
            numel,
            *((output_shape + [1] * (6 - n))[:6])[1:],
            *is_pad,
            is_pad[dim],
            osd,
            sdr,
            repeats,
            BLOCK,
            num_warps=8,
        )
        return output

    in_view_stride = inp_stride[: dim + 1] + [0] + inp_stride[dim + 1 :]
    out_view_shape = inp_shape[: dim + 1] + [repeats] + inp_shape[dim + 1 :]
    out_view_stride = c_contiguous_stride(out_view_shape)

    in_view = StridedBuffer(inp, out_view_shape, in_view_stride)
    out_view = StridedBuffer(output, out_view_shape, out_view_stride)
    ndim = len(out_view_shape)
    copy_func.instantiate(ndim)(in_view, out0=out_view)
    return output


@triton.jit(
    do_not_specialize=["count", "stride"],
    do_not_specialize_on_alignment=["counts", "prefix"],
)
def _scan_counts(counts, prefix, count, stride, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    active = i < count
    offset = tl.minimum(i, count - 1).to(tl.int64) * stride
    value = tl.where(active, tl.load(counts + offset), 0).to(tl.int64)
    if counts.dtype.element_ty == tl.int32:
        # With at most 4096 counts a valid sum is below 2**43. Encode
        # negative counts as that sentinel so a single scan validates
        # and sums. Even 4096 sentinels fit in an int64 accumulator.
        bad: tl.constexpr = 1 << 43
        end = tl.cumsum(tl.where(value < 0, bad, value), 0)
        checked = tl.where(end >= bad, -2, end)
    else:
        end = tl.cumsum(value, 0)
        # Scan the validation bits in the same direction. Tail padding cannot
        # affect a live lane. On XPU, a block-wide max over the comparison
        # flags produced spurious errors on valid short inputs.
        # At most 4096 overflow flags fit below the negative-count bit.
        # The largest possible status, 4096 * 8193, fits in int32.
        flags = (value < 0).to(tl.int32) * 8192 + (end < 0).to(tl.int32)
        status = tl.cumsum(flags, 0)
        checked = tl.where(status >= 8192, -2, tl.where(status > 0, -1, end))
    tl.store(prefix + i, checked, active)


def _run_scan(repeats, prefix, count, stride, block):
    from triton.runtime import driver

    # The grid is fixed and both pointer alignments are unspecialized.
    # Keep the two runtime scalars in the signed int32 ABI on replay.
    cache = getattr(driver.active, "flat_launchers", None) if stride < 2**31 else None
    if cache is not None:
        key = (repeats.device.index, repeats.dtype, block)
        launch, stream = cache.acquire(_scan_counts, key)
        if launch is not None:
            launch(stream, repeats.data_ptr(), prefix.data_ptr(), count, stride)
            return
    compiled = _scan_counts[(1,)](
        repeats,
        prefix,
        count,
        stride,
        BLOCK=block,
        num_warps=8 if block > 2048 else 4,
        buffer_size_limit=2048,
    )
    if cache is not None:
        cache.bind(_scan_counts, key, compiled, (1,))


def _xpu_prefix(repeats, output_size):
    from flag_gems.ops.repeat_interleave import _checked_counts, _prefix

    count = repeats.numel()
    if not 0 < count <= 4096:
        return _prefix(repeats, output_size)
    repeats = _checked_counts(repeats, output_size)
    prefix = torch.empty(count, dtype=torch.int64, device=repeats.device)
    block = max(64, triton.next_power_of_2(count))
    with torch_device_fn.device(repeats.device):
        _run_scan(repeats, prefix, count, repeats.stride(0), block)
    total = int(prefix[-1].item())
    if total == -2:
        raise RuntimeError("repeats must be non-negative")
    if total < 0:
        raise RuntimeError("repeat_interleave prefix overflow")
    if output_size is not None and output_size != total:
        raise RuntimeError("repeat_interleave output_size does not match repeats")
    return prefix, total


@triton.jit
def _repeat_span(prefix, row):
    # XPU may ignore a false scalar load mask. Always load a valid element
    # and explicitly zero the carry for the first row.
    previous = tl.load(prefix + tl.maximum(row - 1, 0))
    start = previous * (row > 0).to(tl.int64)
    return start, tl.load(prefix + row) - start


@triton.jit
def repeat_interleave_tensor_kernel(prefix, out, BLOCK: tl.constexpr):
    row = ext.program_id(0)
    start, length = _repeat_span(prefix, row)
    for base in range(0, length, BLOCK):
        cols = base + tl.arange(0, BLOCK)
        tl.store(out + start + cols, row, cols < length)


def _indices(prefix, total, dtype):
    out = torch.empty(total, dtype=dtype, device=prefix.device)
    if total:
        from triton.runtime import driver

        grid = (prefix.numel(),)
        with torch_device_fn.device(prefix.device):
            # The two buffers here are new aligned allocations. On XPU
            # the grid is part of the compiled program.
            cache = getattr(driver.active, "flat_launchers", None)
            if cache is not None and prefix.numel() <= 4096:
                key = (prefix.device.index, dtype, grid)
                launch, stream = cache.acquire(repeat_interleave_tensor_kernel, key)
                if launch is not None:
                    launch(stream, prefix.data_ptr(), out.data_ptr())
                    return out
            compiled = repeat_interleave_tensor_kernel[grid](
                prefix, out, BLOCK=64, num_warps=1
            )
            if cache is not None and prefix.numel() <= 4096:
                cache.bind(repeat_interleave_tensor_kernel, key, compiled, grid)
    return out


def repeat_interleave_tensor(repeats, *, output_size=None):
    from flag_gems.ops.repeat_interleave import _indices_input

    logger.debug("GEMS_KUNLUNXIN REPEAT_INTERLEAVE_TENSOR")
    prefix, total = _indices_input(repeats, output_size, _xpu_prefix)
    return _indices(prefix, total, repeats.dtype)


@triton.jit
def repeat_interleave_self_tensor_kernel(
    inp,
    out,
    cumsum,
    repeats,
    D,
    rsum,
    inner,
    DIRECT: tl.constexpr,
    BLOCK_I: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Input-side decomposition: one program handles one (o, j, chunk) tile.
    # The tile is loaded ONCE and stored r_j times to the r_j consecutive
    # output rows [start, start + r_j); start = cumsum[j] - r_j. This replaces
    # the index-materialize + gather approach: the store side is moved r_j
    # times anyway, but the LOAD side is done once per input tile
    # (outer*D*chunks loads of BLOCK_I instead of rsum loads), and building
    # the mapping needs only cumsum (no index tensor, no .item() sync beyond
    # the single rsum host read).
    # 3D grid = (D, outer, chunks): the inner (contiguous) dim is split across
    # programs instead of being serial-looped inside one program. With
    # grid=(outer*D,) a large `inner` leaves too few programs and each one
    # serializes over inner/BLOCK_I chunks (few programs + large per-thread
    # serial work). Separate program_id axes also avoid the flat-grid
    # pid//D / pid%D in-kernel division, which the XPU OffsetAnalysis
    # miscompiles for pid>=12.
    j = ext.program_id(axis=0)  # index along the repeat dim (0..D-1)
    o = ext.program_id(axis=1)  # index along the flattened outer dims
    ck = ext.program_id(axis=2)  # chunk index over the inner dim
    if DIRECT:
        r = tl.load(repeats + j)
        start = tl.load(cumsum + j) - r
    else:
        start, r = _repeat_span(cumsum, j)
    base_in = (o * D + j) * inner
    base_out = (o * rsum + start) * inner
    cols = ck * BLOCK_I + tl.arange(0, BLOCK_I)
    if NEED_MASK:
        m = cols < inner
        v = tl.load(inp + base_in + tl.minimum(cols, inner - 1))
        for rep in range(0, r):
            tl.store(out + base_out + rep * inner + cols, v, mask=m)
    else:
        v = tl.load(inp + base_in + cols)
        for rep in range(0, r):
            tl.store(out + base_out + rep * inner + cols, v)


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    from flag_gems.ops.repeat_interleave import (
        _needs_gather,
        _repeat_gather,
        _tensor_input,
    )

    from .index_select import index_select

    logger.debug("GEMS_KUNLUNXIN REPEAT_INTERLEAVE_SELF_TENSOR")
    if _needs_gather(inp):
        return _repeat_gather(inp, repeats, dim, output_size, _xpu_prefix, _indices)
    inp, dim, prefix, shape = _tensor_input(inp, repeats, dim, output_size, _xpu_prefix)
    total = shape[dim]
    if not total or not inp.numel():
        return torch.empty(shape, dtype=inp.dtype, device=inp.device)
    inner = math.prod(shape[dim + 1 :])
    outer = math.prod(shape[:dim])
    count = inp.shape[dim]
    with torch_device_fn.device(inp.device):
        inp = contiguous_cast(inp)
        if inner == 1:
            return index_select(inp, dim, _indices(prefix, total, torch.int64))
        block = min(max(triton.next_power_of_2(inner), 64), 32768)
        grid = (count, outer, triton.cdiv(inner, block))
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        direct = (
            repeats.device == inp.device
            and repeats.numel() == count
            and repeats.is_contiguous()
            and not repeats.is_neg()
        )
        repeat_interleave_self_tensor_kernel[grid](
            inp,
            out,
            prefix,
            repeats if direct else prefix,
            count,
            total,
            inner,
            DIRECT=direct,
            BLOCK_I=block,
            NEED_MASK=inner % block != 0,
            num_warps=8,
            buffer_size_limit=8192,
        )
    return out
