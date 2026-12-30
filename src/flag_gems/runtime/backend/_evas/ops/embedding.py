import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from ..utils.double_die import is_double_die_enabled
from ..utils.indices import checked_indices
from ..utils.readonly_data import prepare_shared_readonly
from .gather import _word_buffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _embedding_kernel(
    weight,
    index,
    output,
    num_indices,
    total_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    col_blocks: tl.constexpr = tl.cdiv(total_cols, BLOCK)
    m_blk = pid // col_blocks
    col_blk = pid % col_blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    valid = cols < total_cols
    base = m_blk * BLOCK_M
    for i in range(BLOCK_M):
        tok = base + i
        if tok < num_indices:
            row = tl.load(index + tok)
            value = tl.load(weight + row * total_cols + cols, mask=valid, other=0)
            tl.store(output + tok * total_cols + cols, value, mask=valid)


@libentry()
@triton.jit
def _embedding_shard_kernel(
    weight_shard,
    index,
    output,
    num_indices,
    row_start,
    row_end,
    total_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    col_blocks: tl.constexpr = tl.cdiv(total_cols, BLOCK)
    m_blk = pid // col_blocks
    col_blk = pid % col_blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    valid = cols < total_cols
    base = m_blk * BLOCK_M
    for i in range(BLOCK_M):
        tok = base + i
        if tok < num_indices:
            row = tl.load(index + tok)
            if (row >= row_start) & (row < row_end):
                local_row = row - row_start
                value = tl.load(
                    weight_shard + local_row * total_cols + cols, mask=valid, other=0
                )
                tl.store(output + tok * total_cols + cols, value, mask=valid)


def _select_embedding_block_m(num_indices: int) -> int:
    if num_indices >= 1024:
        return 64
    if num_indices >= 256:
        return 16
    if num_indices >= 64:
        return 4
    return 1


def _try_unzip_row_shards(weight):
    """Return physical ``(w0, w1)`` row shards for a split-dim-0 LPU table, or ``None``."""
    if (
        weight.device.type != "lpu"
        or not is_double_die_enabled()
        or weight.shape[0] < 2
        or not weight.is_contiguous()
        or weight.storage_offset() != 0
    ):
        return None
    try:
        if weight.split_dim() != 0:
            return None
        shards = torch.ops.lpu.unzip_double_die_tensor(weight)
    except (AttributeError, RuntimeError):
        return None
    if len(shards) != 2:
        return None
    w0, w1 = shards
    if (
        w0.ndim != 2
        or w1.ndim != 2
        or w0.shape[1] != weight.shape[1]
        or w1.shape[1] != weight.shape[1]
        or w0.shape[0] + w1.shape[0] != weight.shape[0]
        or not w0.is_contiguous()
        or not w1.is_contiguous()
        or w0.storage_offset() != 0
        or w1.storage_offset() != 0
        or w0.split_dim() != -1
        or w1.split_dim() != -1
    ):
        return None
    return w0, w1


def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    logger.debug("GEMS_EVAS EMBEDDING")
    if weight.ndim != 2:
        raise RuntimeError("embedding weight must be two dimensional")
    if weight.device != indices.device:
        raise RuntimeError("embedding weight and indices must be on the same device")
    indices = checked_indices(indices, weight.shape[0], "embedding")
    weight = prepare_shared_readonly(weight, name="weight")
    shards = _try_unzip_row_shards(weight)
    if shards is not None:
        w0, w1 = shards
        out_shape = (*indices.shape, weight.shape[1])
        num_indices = indices.numel()
        if num_indices == 0 or weight.shape[1] == 0:
            return torch.empty(out_shape, dtype=weight.dtype, device=weight.device)
        words = max(weight.element_size() // 4, 1)
        total_cols = weight.shape[1] * words
        block = min(8192, max(64, triton.next_power_of_2(total_cols)))
        block_m = _select_embedding_block_m(num_indices)
        idx_flat = indices.reshape(-1)
        if idx_flat.split_dim() != -1:
            idx_local = torch.ops.lpu.empty_with_format(
                (num_indices,),
                dtype=idx_flat.dtype,
                device=idx_flat.device,
                split_dim=None,
                die_affinity=0,
            )
            idx_local.copy_(idx_flat)
        else:
            idx_local = idx_flat
        out_local = torch.ops.lpu.empty_with_format(
            (num_indices, weight.shape[1]),
            dtype=weight.dtype,
            device=weight.device,
            split_dim=None,
            die_affinity=0,
        )
        grid = (triton.cdiv(num_indices, block_m) * triton.cdiv(total_cols, block),)
        split_rows = int(w0.shape[0])
        total_rows = int(weight.shape[0])
        out_buf = _word_buffer(out_local, words)
        _embedding_shard_kernel[grid](
            _word_buffer(w0, words),
            idx_local,
            out_buf,
            num_indices,
            0,
            split_rows,
            total_cols,
            BLOCK_M=block_m,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
        _embedding_shard_kernel[grid](
            _word_buffer(w1, words),
            idx_local,
            out_buf,
            num_indices,
            split_rows,
            total_rows,
            total_cols,
            BLOCK_M=block_m,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
        if len(out_shape) >= 2 and out_shape[0] > 1:
            output = torch.empty(out_shape, dtype=weight.dtype, device=weight.device)
            output.copy_(out_local.reshape(out_shape))
            return output
        return out_local.reshape(out_shape)
    if not weight.is_contiguous():
        weight = weight.contiguous()
    output = torch.empty(
        (*indices.shape, weight.shape[1]), dtype=weight.dtype, device=weight.device
    )
    if output.numel():
        words = max(weight.element_size() // 4, 1)
        total_cols = weight.shape[1] * words
        block = min(8192, max(64, triton.next_power_of_2(total_cols)))
        num_indices = indices.numel()
        block_m = _select_embedding_block_m(num_indices)
        _embedding_kernel[
            (triton.cdiv(num_indices, block_m) * triton.cdiv(total_cols, block),)
        ](
            _word_buffer(weight, words),
            indices.reshape(-1),
            _word_buffer(output, words),
            num_indices,
            total_cols,
            BLOCK_M=block_m,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    return output


@libentry()
@triton.jit
def _embedding_backward_kernel(
    grad,
    index,
    output,
    width: tl.constexpr,
    count: tl.constexpr,
    padding_idx: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_FEATURE: tl.constexpr,
    BLOCK_INDEX: tl.constexpr,
):
    row = tl.program_id(0)
    features = tl.program_id(1) * BLOCK_FEATURE + tl.arange(0, BLOCK_FEATURE)
    accumulator = tl.zeros((BLOCK_FEATURE,), tl.float32)
    frequency = tl.full((), 0, tl.int32)
    for start in range(triton.cdiv(count, BLOCK_INDEX)):
        positions = start * BLOCK_INDEX + tl.arange(0, BLOCK_INDEX)
        valid = (positions < count) & (row != padding_idx)
        selected = tl.load(index + positions, valid, other=-1)
        matches = valid & (selected == row)
        values = tl.load(
            grad + positions[:, None] * width + features[None, :],
            matches[:, None] & (features[None, :] < width),
            other=0,
        ).to(tl.float32)
        accumulator += tl.sum(values, axis=0)
        if SCALE:
            frequency += tl.sum(matches.to(tl.int32), 0)
    if SCALE:
        accumulator /= tl.maximum(frequency, 1).to(tl.float32)
    tl.store(output + row * width + features, accumulator, features < width)


def embedding_backward(
    grad_outputs,
    indices,
    num_weights,
    padding_idx=-1,
    scale_grad_by_freq=False,
    sparse=False,
):
    logger.debug("GEMS_EVAS EMBEDDING_BACKWARD")
    if sparse:
        raise NotImplementedError(
            "EVAS embedding backward does not support sparse gradients"
        )
    if grad_outputs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "EVAS embedding backward supports float16, bfloat16 and float32"
        )
    indices = checked_indices(indices, num_weights, "embedding backward")
    grad_outputs = grad_outputs.contiguous()
    output = torch.empty(
        (num_weights, grad_outputs.shape[-1]),
        dtype=grad_outputs.dtype,
        device=grad_outputs.device,
    )
    if output.numel():
        _embedding_backward_kernel[(num_weights, triton.cdiv(output.shape[1], 32))](
            grad_outputs,
            indices,
            output,
            output.shape[1],
            indices.numel(),
            -1 if padding_idx is None else padding_idx,
            SCALE=scale_grad_by_freq,
            BLOCK_FEATURE=32,
            BLOCK_INDEX=32,
            num_warps=1,
        )
    return output


def embedding_dense_backward(
    grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
):
    logger.debug("GEMS_EVAS EMBEDDING_DENSE_BACKWARD")
    return embedding_backward(
        grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
    )
