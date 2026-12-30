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


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _gather_last_dim_mm_kernel(
    inp,
    index,
    out,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    base_m = pid * BLOCK_M
    cols = tl.arange(0, BLOCK_N)
    valid_n = cols < N
    for i in range(BLOCK_M):
        m = base_m + i
        if m < M:
            row = tl.load(inp + m * N + cols, mask=valid_n, other=0)
            for k_start in range(0, K, BLOCK_K):
                ks = k_start + tl.arange(0, BLOCK_K)
                valid_k = ks < K
                sel = tl.load(index + m * K + ks, mask=valid_k, other=0)
                val = tl.gather(row, sel, axis=0)
                tl.store(out + m * K + ks, val, mask=valid_k)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _gather_last_dim_direct_kernel(
    inp,
    index,
    out,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    k_blks = tl.cdiv(K, BLOCK_K)
    m_blk = pid // k_blks
    k_blk = pid % k_blks
    ks = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    valid_k = ks < K
    base_m = m_blk * BLOCK_M
    for i in range(BLOCK_M):
        m = base_m + i
        if m < M:
            idx_row = m * K + ks
            sel = tl.load(index + idx_row, mask=valid_k, other=0)
            in_off = tl.where(valid_k, m * N + sel, 0)
            v = tl.load(inp + in_off, mask=valid_k, other=0)
            tl.store(out + idx_row, v, mask=valid_k)


def _select_gather_block_m(rows: int) -> int:
    if rows >= 1024:
        return 32
    if rows >= 256:
        return 16
    if rows >= 64:
        return 4
    return 1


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
        if (
            dim == rank - 1
            and words == 1
            and inp.is_contiguous()
            and index.is_contiguous()
            and out.is_contiguous()
            and inp.storage_offset() == 0
            and index.storage_offset() == 0
            and out.storage_offset() == 0
            and index_shape[:-1] == input_shape[:-1]
            and inp.numel() <= 2**31 - 1
            and out.numel() <= 2**31 - 1
        ):
            M = math.prod(index_shape[:-1])
            N = input_shape[-1]
            K = index_shape[-1]
            block_m = _select_gather_block_m(M)
            if N <= 8192:
                block_n = max(64, triton.next_power_of_2(N))
                block_k = min(2048, max(64, triton.next_power_of_2(K)))
                _gather_last_dim_mm_kernel[(triton.cdiv(M, block_m),)](
                    inp,
                    index,
                    out,
                    M,
                    N,
                    K,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                block_k = min(2048, max(64, triton.next_power_of_2(K)))
                _gather_last_dim_direct_kernel[
                    (triton.cdiv(M, block_m) * triton.cdiv(K, block_k),)
                ](
                    inp,
                    index,
                    out,
                    M,
                    N,
                    K,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    num_warps=1,
                    num_stages=1,
                )
            return out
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
