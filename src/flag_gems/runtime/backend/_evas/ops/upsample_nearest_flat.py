"""EVAS nearest upsampling with one flat owner for each output word."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _nearest_flat_kernel(
    out,
    source,
    COUNT: tl.constexpr,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    IN_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    RECIPROCAL: tl.constexpr,
    EXPLICIT: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < COUNT
    safe = tl.where(valid, position, 0)
    element = safe // FACTOR
    input_spatial: tl.constexpr = INPUT[0] * IN_STRIDES[0]
    output_spatial: tl.constexpr = OUTPUT[0] * OUT_STRIDES[0]
    input_offset = (element // output_spatial) * input_spatial
    for axis in tl.static_range(len(INPUT)):
        coord = (element // OUT_STRIDES[axis]) % OUTPUT[axis]
        if INPUT[axis] == OUTPUT[axis] and (len(INPUT) == 2 or not EXPLICIT[axis]):
            selected = coord
        elif 2 * INPUT[axis] == OUTPUT[axis] and (
            len(INPUT) == 2 or not EXPLICIT[axis]
        ):
            selected = coord // 2
        else:
            selected = tl.minimum(
                tl.floor(coord.to(tl.float32) * RECIPROCAL[axis]).to(tl.int32),
                INPUT[axis] - 1,
            )
        input_offset += selected * IN_STRIDES[axis]
    word = tl.load(source + input_offset * FACTOR + safe % FACTOR, valid, other=0)
    tl.store(out + position, word, valid)


def _reciprocal(input_size, output_size, scale, dimensions):
    # Match the original hosts' float32 division for 1D/3D and the 2D
    # Python ratio, subsequently converted to the kernel's float32 operand.
    if scale is not None and scale > 0:
        value = 1.0 / scale
        return (
            float(torch.tensor(value, dtype=torch.float32, device="cpu").item())
            if dimensions != 2
            else value
        )
    if dimensions == 2:
        return input_size / output_size
    return float(
        (
            torch.tensor(input_size, dtype=torch.float32, device="cpu")
            / torch.tensor(output_size, dtype=torch.float32, device="cpu")
        ).item()
    )


def _nearest(input, output_size, scales):
    assert input.device.type == "lpu"
    dimensions = len(output_size)
    if input.ndim != dimensions + 2:
        raise RuntimeError("Input dimensionality does not match nearest upsampling")
    if (
        input.shape[1] == 0
        or any(size <= 0 for size in input.shape[2:])
        or any(size <= 0 for size in output_size)
    ):
        raise RuntimeError(
            "Input and output spatial sizes and channels must be positive"
        )
    if input.dtype not in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.float64,
        torch.uint8,
    ):
        raise RuntimeError(f"nearest upsampling is not implemented for {input.dtype}")
    output_size = tuple(output_size)
    output = torch.empty(
        (*input.shape[:2], *output_size), dtype=input.dtype, device=input.device
    )
    if not output.numel():
        return output
    # Materialize views without changing the logical tensor or the output's
    # existing allocation layout. The ordinary buffer bridge owns die mapping.
    source = input
    if not source.is_contiguous() or source.storage_offset():
        source = torch.empty(input.shape, dtype=input.dtype, device=input.device)
        source.copy_(input)
    word_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[
        input.element_size()
    ]
    factor = max(input.element_size() // 4, 1)
    if factor * max(source.numel(), output.numel()) > 2147483647:
        raise OverflowError("EVAS nearest word offsets exceed int32")
    reciprocals = tuple(
        _reciprocal(i, o, s, dimensions)
        for i, o, s in zip(source.shape[2:], output_size, scales)
    )
    count = factor * output.numel()
    if factor == 2:
        # dtype views keep torch-lpu's original shard shape. Describe the same
        # allocation as words without replacing its dtype/shape metadata.
        source_words = StridedBuffer(
            source, shape=(factor * source.numel(),), strides=(1,), dtype=word_dtype
        )
        output_words = StridedBuffer(
            output, shape=(count,), strides=(1,), dtype=word_dtype
        )
    else:
        source_words, output_words = source.view(word_dtype), output.view(word_dtype)
    with torch_device_fn.device(input.device):
        _nearest_flat_kernel[(triton.cdiv(count, 512),)](
            output_words,
            source_words,
            count,
            tuple(source.shape[2:]),
            output_size,
            tuple(math.prod(source.shape[axis + 3 :]) for axis in range(dimensions)),
            tuple(math.prod(output_size[axis + 1 :]) for axis in range(dimensions)),
            reciprocals,
            tuple(s is not None and s > 0 for s in scales),
            factor,
            512,
        )
    return output


def upsample_nearest1d(input, output_size=None, scales=None):
    logger.debug("GEMS_EVAS UPSAMPLE_NEAREST1D")
    assert input.ndim == 3, "The ndim of input must be 3"
    assert (
        output_size is not None or scales is not None
    ), "Either output_size or scales should be defined."
    if output_size is None:
        output_size = (int(input.shape[2] * scales),)
    return _nearest(input, output_size, (scales,))


def upsample_nearest2d(input, output_size, scales_h=None, scales_w=None):
    logger.debug("GEMS_EVAS UPSAMPLE_NEAREST2D")
    assert input.ndim == 4, "The ndim of input must be 4"
    assert len(output_size) == 2, "The len of output_size must be 2"
    return _nearest(input, output_size, (scales_h, scales_w))


def upsample_nearest3d(input, output_size, scales_d=None, scales_h=None, scales_w=None):
    logger.debug("GEMS_EVAS UPSAMPLE_NEAREST3D")
    assert input.ndim == 5, "The ndim of input must be 5"
    return _nearest(input, output_size, (scales_d, scales_h, scales_w))
