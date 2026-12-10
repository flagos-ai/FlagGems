import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def index_select_dense_kernel(
    inp,
    out,
    index,
    TOTAL: tl.constexpr,
    N: tl.constexpr,
    INNER: tl.constexpr,
    INDEX_LEN: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < TOTAL
    outer = offsets // (INDEX_LEN * INNER)
    selected = (offsets // INNER) % INDEX_LEN
    suffix = offsets % INNER
    indices = tl.load(index + selected * INDEX_STRIDE, mask, other=0)
    valid = mask & (indices >= 0) & (indices < N)
    values = tl.load(inp + (outer * N + indices) * INNER + suffix, valid, other=0)
    tl.store(out + offsets, values, mask)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = tle.program_id(axis=0)
    pid_y = tle.program_id(axis=1)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    rows_mask = rows_offsets < M
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

    out_mask = rows_mask and (cols_offsets < index_len)

    indices = tl.load(index + cols_offsets, mask=(cols_offsets < index_len), other=0)
    valid_lower_bound = indices >= 0
    valid_upper_bound = indices < N
    index_valid_mask = valid_lower_bound & valid_upper_bound

    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    final_mask = out_mask & index_valid_mask
    selected = tl.load(inp + inp_off, mask=final_mask, other=0.0)
    tl.store(out + out_off, selected, mask=final_mask)


def index_select(inp, dim, index):
    logger.debug("GEMS INDEX SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()
    if inp.is_contiguous() and inp.numel() < 2**31:
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if out.numel():
            inner = math.prod(inp_shape[dim + 1 :])
            with runtime.torch_device_fn.device(inp.device):
                index_select_dense_kernel[(triton.cdiv(out.numel(), 1024),)](
                    inp,
                    out,
                    index,
                    out.numel(),
                    inp_shape[dim],
                    inner,
                    index_len,
                    index.stride(0),
                    1024,
                    num_warps=4,
                )
        return out

    # with dim_compress
    inp = dim_compress(inp, dim)
    N = inp_shape[dim]
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(index_len, meta["BLOCK_N"]),
    )
    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        out = out.permute(order).contiguous()
        return out.reshape(out.shape)
    else:
        return out
