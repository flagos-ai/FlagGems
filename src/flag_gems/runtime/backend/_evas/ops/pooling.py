"""EVAS forward average pooling over complete die-local image planes.

Gather each output window and reduce in FP32. Ceil-mode divisors exclude
positions beyond the padded input. Inputs and outputs share split0 ownership;
a size-one split axis uses die0."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from ..utils.double_die import is_double_die_enabled

logger = logging.getLogger(__name__)


@triton.jit
def _pool_body(
    x, y, total, pid, SPEC: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr
):
    ID: tl.constexpr = SPEC[0]
    IH: tl.constexpr = SPEC[1]
    IW: tl.constexpr = SPEC[2]
    OD: tl.constexpr = SPEC[3]
    OH: tl.constexpr = SPEC[4]
    OW: tl.constexpr = SPEC[5]
    KD: tl.constexpr = SPEC[6]
    KH: tl.constexpr = SPEC[7]
    KW: tl.constexpr = SPEC[8]
    SD: tl.constexpr = SPEC[9]
    SH: tl.constexpr = SPEC[10]
    SW: tl.constexpr = SPEC[11]
    PD: tl.constexpr = SPEC[12]
    PH: tl.constexpr = SPEC[13]
    PW: tl.constexpr = SPEC[14]
    COUNT_PAD: tl.constexpr = SPEC[15]
    OVERRIDE: tl.constexpr = SPEC[16]
    ADAPTIVE: tl.constexpr = SPEC[17]
    index = pid * BLOCK + tl.arange(0, BLOCK)
    window = tl.arange(0, WINDOW)
    valid = index < total
    ox = index % OW
    oy = (index // OW) % OH
    oz = (index // (OW * OH)) % OD
    plane = index // (OW * OH * OD)
    if ADAPTIVE:
        z0 = tl.full((BLOCK,), 0, tl.int32)
        y0 = oy * IH // OH
        x0 = ox * IW // OW
        z1 = tl.full((BLOCK,), 1, tl.int32)
        y1 = tl.cdiv((oy + 1) * IH, OH)
        x1 = tl.cdiv((ox + 1) * IW, OW)
        MAX_H: tl.constexpr = (IH + OH - 1) // OH + (IH % OH != 0)
        MAX_W: tl.constexpr = (IW + OW - 1) // OW + (IW % OW != 0)
        iz = z0[:, None]
        iy = y0[:, None] + (window // MAX_W)[None, :]
        ix = x0[:, None] + (window % MAX_W)[None, :]
        window_valid = window < MAX_H * MAX_W
    else:
        z0 = oz * SD - PD
        y0 = oy * SH - PH
        x0 = ox * SW - PW
        z1 = tl.minimum(z0 + KD, ID)
        y1 = tl.minimum(y0 + KH, IH)
        x1 = tl.minimum(x0 + KW, IW)
        iz = z0[:, None] + (window // (KH * KW))[None, :]
        iy = y0[:, None] + ((window // KW) % KH)[None, :]
        ix = x0[:, None] + (window % KW)[None, :]
        window_valid = window < KD * KH * KW
    inside = (
        valid[:, None]
        & window_valid[None, :]
        & (iz >= 0)
        & (iz < z1[:, None])
        & (iy >= 0)
        & (iy < y1[:, None])
        & (ix >= 0)
        & (ix < x1[:, None])
    )
    offset = ((plane[:, None] * ID + iz) * IH + iy) * IW + ix
    values = tl.load(x + offset, mask=inside, other=0).to(tl.float32)
    accumulator = tl.sum(values, axis=1)
    if OVERRIDE != 0:
        divisor = tl.full((BLOCK,), OVERRIDE, tl.float32)
    elif COUNT_PAD and not ADAPTIVE:
        # ceil-mode windows can extend beyond the padded input. That part
        # contributes neither values nor padding positions to the divisor.
        divisor = (
            (tl.minimum(z0 + KD, ID + PD) - z0)
            * (tl.minimum(y0 + KH, IH + PH) - y0)
            * (tl.minimum(x0 + KW, IW + PW) - x0)
        ).to(tl.float32)
    else:
        divisor = (
            (z1 - tl.maximum(z0, 0))
            * (y1 - tl.maximum(y0, 0))
            * (x1 - tl.maximum(x0, 0))
        ).to(tl.float32)
    tl.store(y + index, tl.div_rn(accumulator, divisor), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["total"])
def _pool_single(
    x, y, total, SPEC: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr
):
    _pool_body(x, y, total, tl.program_id(0), SPEC, BLOCK, WINDOW)


def _launch_pool(input, shape, spec, spatial_dims=2):
    dual = is_double_die_enabled()
    if dual and shape[0] > 1:
        output = torch.ops.lpu.empty_with_format(
            list(shape), dtype=input.dtype, device=input.device, split_dim=0
        )
    elif dual:
        output = torch.ops.lpu.empty_with_format(
            list(shape),
            dtype=input.dtype,
            device=input.device,
            split_dim=None,
            die_affinity=0,
        )
    else:
        output = torch.empty(shape, dtype=input.dtype, device=input.device)
    if not output.numel():
        return output
    source = input.contiguous()
    block = 4
    if spec[-1]:
        ih, iw, oh, ow = spec[1], spec[2], spec[4], spec[5]
        window = ((ih + oh - 1) // oh + (ih % oh != 0)) * (
            (iw + ow - 1) // ow + (iw % ow != 0)
        )
    else:
        window = spec[6] * spec[7] * spec[8]
    options = dict(
        SPEC=spec,
        BLOCK=block,
        WINDOW=triton.next_power_of_2(window),
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    _pool_single[(triton.cdiv(output.numel(), block),)](
        source, output, output.numel(), **options
    )
    return output


def _parameter(value, dims, name):
    result = (value,) * dims if isinstance(value, int) else tuple(value)
    if len(result) != dims or any(not isinstance(item, int) for item in result):
        raise ValueError(f"{name} must contain {dims} integers")
    return result


def _check_input(input, dims):
    if input.ndim not in (dims + 1, dims + 2):
        raise ValueError(f"Expected a {dims + 1}D or {dims + 2}D pooling input")
    if any(size <= 0 for size in input.shape[1:]) or (
        input.ndim == dims + 1 and input.shape[0] <= 0
    ):
        raise ValueError("Pooling requires nonempty channel and spatial dimensions")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"EVAS pooling does not support {input.dtype}")


def _avg_pool(
    input,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dims,
):
    _check_input(input, dims)
    kernel = _parameter(kernel_size, dims, "kernel_size")
    steps = (
        kernel
        if stride is None or stride == () or stride == []
        else _parameter(stride, dims, "stride")
    )
    pads = _parameter(padding, dims, "padding")
    if any(
        k <= 0 or s <= 0 or p < 0 or p > k // 2 for k, s, p in zip(kernel, steps, pads)
    ):
        raise ValueError("Invalid pooling kernel, stride or padding")
    if divisor_override is not None and (
        not isinstance(divisor_override, int) or divisor_override == 0
    ):
        raise ValueError("divisor_override must be a nonzero integer")
    spatial = tuple(input.shape[-dims:])
    if dims == 3 and any(size < k for size, k in zip(spatial, kernel)):
        raise ValueError(
            "Input image must be at least as large as the 3D pooling kernel"
        )
    out = []
    for size, k, s, p in zip(spatial, kernel, steps, pads):
        length = (size + 2 * p - k + (s - 1 if ceil_mode else 0)) // s + 1
        if ceil_mode and (length - 1) * s >= size + p:
            length -= 1
        if length <= 0:
            raise ValueError("Calculated pooling output size is too small")
        out.append(length)
    if dims == 2:
        spatial = (1, *spatial)
        out = [1, *out]
        kernel = (1, *kernel)
        steps = (1, *steps)
        pads = (0, *pads)
    spec = (
        *spatial,
        *out,
        *kernel,
        *steps,
        *pads,
        bool(count_include_pad),
        divisor_override or 0,
        False,
    )
    return _launch_pool(input, (*input.shape[:-dims], *out[-dims:]), spec, dims)


def avg_pool2d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    logger.debug("GEMS_EVAS AVG_POOL2D")
    return _avg_pool(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        2,
    )


def avg_pool3d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    logger.debug("GEMS_EVAS AVG_POOL3D")
    return _avg_pool(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        3,
    )


def adaptive_avg_pool2d(input, output_size):
    logger.debug("GEMS_EVAS ADAPTIVE_AVG_POOL2D")
    _check_input(input, 2)
    raw = (
        (output_size, output_size)
        if isinstance(output_size, int)
        else tuple(output_size)
    )
    if len(raw) != 2:
        raise ValueError("output_size must contain two dimensions")
    shape = tuple(input.shape[-2:])
    out = tuple(size if value is None else value for size, value in zip(shape, raw))
    if any(not isinstance(size, int) or size < 0 for size in out):
        raise ValueError("output_size dimensions must be nonnegative integers")
    spec = (1, *shape, 1, *out, 1, 1, 1, 1, 1, 1, 0, 0, 0, False, 0, True)
    return _launch_pool(input, (*input.shape[:-2], *out), spec)
