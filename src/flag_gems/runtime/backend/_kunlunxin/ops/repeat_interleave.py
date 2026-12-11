import logging

import torch
import triton
from triton import language as tl

from flag_gems.utils import triton_lang_extension as ext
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

    if repeats == 0:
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


@triton.jit
def repeat_interleave_tensor_kernel(
    repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr
):
    pid = ext.program_id(0)
    mask = pid < size
    cumsum = tl.load(cumsum_ptr + pid, mask, other=0)
    repeats = tl.load(repeats_ptr + pid, mask, other=0)
    out_offset = cumsum - repeats

    tl.device_assert(repeats >= 0, "repeats can not be negative")

    out_ptr += out_offset
    for start_k in range(0, repeats, BLOCK_SIZE):
        offsets_k = start_k + tl.arange(0, BLOCK_SIZE)
        mask_k = offsets_k < repeats
        tl.store(out_ptr + offsets_k, pid, mask=mask_k)


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS SHARED_REPEAT_INTERLEAVE_TENSOR")
    from flag_gems.ops.repeat_interleave import (
        repeat_interleave_tensor as common_repeat,
    )

    return common_repeat(repeats, output_size=output_size)


@triton.jit
def repeat_interleave_self_tensor_kernel(
    inp,
    out,
    cumsum,
    repeats,
    D,
    rsum,
    inner,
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
    r = tl.load(repeats + j)
    tl.device_assert(r >= 0, "repeats can not be negative")
    start = tl.load(cumsum + j) - r
    base_in = (o * D + j) * inner
    base_out = (o * rsum + start) * inner
    cols = ck * BLOCK_I + tl.arange(0, BLOCK_I)
    if NEED_MASK:
        m = cols < inner
        v = tl.load(inp + base_in + cols, mask=m, other=0)
        for rep in range(0, r):
            tl.store(out + base_out + rep * inner + cols, v, mask=m)
    else:
        v = tl.load(inp + base_in + cols)
        for rep in range(0, r):
            tl.store(out + base_out + rep * inner + cols, v)


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS SHARED_REPEAT_INTERLEAVE_SELF_TENSOR")
    from flag_gems.ops.repeat_interleave import (
        repeat_interleave_self_tensor as common_repeat,
    )

    return common_repeat(inp, repeats, dim, output_size=output_size)
