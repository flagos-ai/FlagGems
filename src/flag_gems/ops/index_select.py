# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = ext.program_id(axis=0)
    pid_y = ext.program_id(axis=1)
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


@triton.jit
def _select_dense(
    inp,
    index,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    INNER: tl.constexpr,
    COUNT,
    INDEX_STRIDE: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    slot = pos // INNER
    row = tl.load(index + (slot % K) * INDEX_STRIDE, pos < COUNT, 0)
    valid = (row >= 0) & (row < N)
    if not LARGE:
        row = row.to(tl.int32)
    source = (slot // K * N + row) * INNER + pos % INNER
    value = tl.load(inp + source, (pos < COUNT) & valid, 0)
    tl.store(out + pos, value, pos < COUNT)


def index_select(inp, dim, index):
    logger.debug("GEMS INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()

    if index_len == 0 or (inp.numel() == 0 and inp_shape[dim] > 0):
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if (
        runtime.device.vendor_name in ("nvidia", "iluvatar")
        and inp.is_contiguous()
        and not (inp.is_conj() or inp.is_neg())
        and not index.is_neg()
        and inp_shape[dim] > 0
        and index.dtype in (torch.int32, torch.int64)
        and inp.dtype not in (torch.complex64, torch.complex128)
    ):
        out_shape = inp_shape.copy()
        out_shape[dim] = index_len
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        inner = math.prod(inp_shape[dim + 1 :])
        count = out.numel()
        block = 256 if count < 65536 else 1024
        with torch_device_fn.device(inp.device):
            _select_dense[(triton.cdiv(count, block),)](
                inp,
                index,
                out,
                inp_shape[dim],
                index_len,
                inner,
                count,
                index.stride(0),
                max(inp.numel(), count, index_len * index.stride(0)) >= 2**31,
                block,
                num_warps=4,
            )
        return out

    # The fallback kernel uses flat offsets for the index.
    index = index.contiguous()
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
