import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.indices import checked_indices

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _gather_kernel(
    inp,
    index,
    out,
    shape: tl.constexpr,
    input_strides: tl.constexpr,
    output_strides: tl.constexpr,
    dim: tl.constexpr,
    numel: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    remaining = offsets
    input_offset = tl.full((BLOCK,), 0, tl.int32)
    output_offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coord = remaining % shape[axis]
        remaining = remaining // shape[axis]
        if axis != dim:
            input_offset += coord * input_strides[axis]
        output_offset += coord * output_strides[axis]
    selected = tl.load(index + offsets, valid, other=0)
    input_offset += selected * input_strides[dim]
    input_offset = tl.where(valid, input_offset, 0)
    output_offset = tl.where(valid, output_offset, 0)
    for word in tl.static_range(WORDS):
        value = tl.load(inp + input_offset * WORDS + word, valid, other=0)
        tl.store(out + output_offset * WORDS + word, value, valid)


def _word_buffer(tensor, words):
    if tensor.element_size() < 4:
        return tensor
    return StridedBuffer(
        tensor,
        shape=(*tensor.shape, words),
        strides=(*(stride * words for stride in tensor.stride()), 1),
        dtype=torch.int32,
    )


def gather(inp, dim, index, out=None, sparse_grad=False):
    logger.debug("GEMS_EVAS GATHER")
    rank = max(inp.ndim, 1)
    if rank != max(index.ndim, 1):
        raise IndexError("self and index must have the same number of dimensions")
    if not -rank <= dim < rank:
        raise IndexError("gather dimension out of range")
    dim %= rank
    input_shape = tuple(inp.shape) or (1,)
    index_shape = tuple(index.shape) or (1,)
    for axis in range(rank):
        if axis != dim and index_shape[axis] > input_shape[axis]:
            raise RuntimeError(
                "gather index size exceeds input size outside gather dimension"
            )
    if index.device != inp.device:
        raise RuntimeError("gather input and indices must be on the same device")
    index = checked_indices(index, input_shape[dim], "gather")
    if out is None:
        out = torch.empty(index.shape, dtype=inp.dtype, device=inp.device)
    else:
        if out.dtype != inp.dtype or out.device != inp.device:
            raise RuntimeError("gather out must have the input dtype and device")
        if out.shape != index.shape:
            out.resize_(index.shape)
    if out.numel():
        words = max(inp.element_size() // 4, 1)
        _gather_kernel[(triton.cdiv(out.numel(), 512),)](
            _word_buffer(inp, words),
            index,
            _word_buffer(out, words),
            index_shape,
            tuple(inp.stride()) or (1,),
            tuple(out.stride()) or (1,),
            dim,
            out.numel(),
            WORDS=words,
            BLOCK=512,
            num_warps=1,
        )
    return out


@libentry()
@triton.jit
def _gather_backward_kernel(
    grad,
    index,
    output,
    shape: tl.constexpr,
    index_shape: tl.constexpr,
    width: tl.constexpr,
    index_width: tl.constexpr,
    BLOCK_OUTPUT: tl.constexpr,
    BLOCK_INDEX: tl.constexpr,
):
    row = tl.program_id(0)
    remaining = row
    index_row = tl.full((), 0, tl.int32)
    index_stride: tl.constexpr = 1
    valid_row = tl.full((), True, tl.int1)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coord = remaining % shape[axis]
        remaining = remaining // shape[axis]
        valid_row &= coord < index_shape[axis]
        index_row += coord * index_stride
        index_stride *= index_shape[axis]
    index_row = tl.where(valid_row, index_row, 0)
    columns = tl.program_id(1) * BLOCK_OUTPUT + tl.arange(0, BLOCK_OUTPUT)
    accumulator = tl.zeros((BLOCK_OUTPUT,), tl.float32)
    for start in range(triton.cdiv(index_width, BLOCK_INDEX)):
        positions = start * BLOCK_INDEX + tl.arange(0, BLOCK_INDEX)
        mask = valid_row & (positions < index_width)
        source = index_row * index_width + positions
        indices = tl.load(index + source, mask, other=-1)
        values = tl.load(grad + source, mask, other=0).to(tl.float32)
        matches = mask[:, None] & (indices[:, None] == columns[None, :])
        accumulator += tl.sum(tl.where(matches, values[:, None], 0.0), axis=0)
    tl.store(output + row * width + columns, accumulator, columns < width)


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_EVAS GATHER_BACKWARD")
    if sparse_grad:
        raise NotImplementedError(
            "EVAS gather backward does not support sparse gradients"
        )
    if grad.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "EVAS gather backward supports float16, bfloat16 and float32"
        )
    rank = max(self.ndim, 1)
    dim %= rank
    input_shape = tuple(self.shape) or (1,)
    if self.ndim == 0:
        from flag_gems.ops.sum import sum

        return sum(grad).reshape(())
    if index.ndim == 0:
        index = index.reshape(1)
        grad = grad.reshape(1)
    index = checked_indices(index, input_shape[dim], "gather backward")
    shape = tuple(self.shape[axis] for axis in range(self.ndim) if axis != dim)
    index_shape = tuple(index.shape[axis] for axis in range(index.ndim) if axis != dim)
    output = torch.empty(
        (*shape, self.shape[dim]), dtype=grad.dtype, device=grad.device
    )
    if output.numel():
        grad = grad.movedim(dim, -1).contiguous()
        index = index.movedim(dim, -1).contiguous()
        _gather_backward_kernel[(math.prod(shape), triton.cdiv(self.shape[dim], 32))](
            grad,
            index,
            output,
            shape,
            index_shape,
            self.shape[dim],
            index.shape[-1],
            BLOCK_OUTPUT=32,
            BLOCK_INDEX=32,
            num_warps=1,
        )
    return output.movedim(-1, dim).contiguous()
