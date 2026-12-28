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

"""NaN-correct, split-N implementation of ``max`` with ``dim``.

The generic kernel updates its running maximum with ``max_value > result``.
That drops NaN and returns the wrong index for a NaN row.  This module keeps
the same fast finite-value path, but uses a monotonic packed key for the
NaN-aware fallback:

* NaNs sort above every finite value;
* ``+0`` and ``-0`` share one key, so the left-most equal element wins;
* the value is reloaded from the original input at the selected index, which
  preserves the sign of zero and the NaN payload.

Large reductions are split along the reduced axis.  Partial maxima are written
to a small workspace and reduced by a second kernel, which gives the device
enough independent programs for shapes like ``(4, 1048577, 4)[1]``.
"""

from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.limits import get_dtype_min

_MaxOut = namedtuple("max", ["values", "indices"])

# The split path is useful only when there is enough work per row and enough
# rows/tiles to fill the device.  Below these limits the launch overhead of
# the second kernel dominates.
_MIN_SPLIT_ELEMENTS = 1 << 20
_MIN_SPLIT_REDUCTION = 16384
_PARTIAL_N = 4096
_FINAL_M = 32
_FINAL_T = 64


@triton.jit
def _sort_key(vals):
    """Return an int64 key with the same order as torch.max (NaN highest)."""
    dtype = vals.dtype
    if dtype.is_floating():
        if dtype.primitive_bitwidth < 32:
            vals = vals.to(tl.float32)
        bits = vals.to(tl.uint32, bitcast=True)
        sign = bits >> 31
        key = tl.where(sign != 0, ~bits, bits | 0x80000000)
        key = tl.where(vals == 0, 0x80000000, key)
        key = tl.where(vals != vals, 0xFFFFFFFF, key)
        return key.to(tl.int64)
    return vals.to(tl.int64)


@triton.jit
def _max_dim_single_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    min_value = get_dtype_min(inp.type.element_ty)
    result_key = tl.full([BLOCK_M], -9223372036854775807 - 1, tl.int64)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int64)
    for start in range(0, N, BLOCK_N):
        n_offset = start + tl.arange(0, BLOCK_N)
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + m_offset[:, None].to(tl.int64) * N + n_offset[None, :]
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        keys = _sort_key(inp_vals)
        block_key, block_index = tl.max(keys, axis=1, return_indices=True)
        update = block_key > result_key
        result_key = tl.where(update, block_key, result_key)
        result_index = tl.where(
            update, (start + block_index).to(tl.int64), result_index
        )
    offset = m_offset.to(tl.int64) * N + result_index
    values = tl.load(inp + offset, mask=m_offset < M, other=0)
    tl.store(out_value + m_offset, values, mask=m_offset < M)
    tl.store(out_index + m_offset, result_index, mask=m_offset < M)


@triton.jit
def _max_dim_partial_kernel(
    inp,
    partial_value,
    partial_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
    inp_ptrs = inp + m_offset[:, None].to(tl.int64) * N + n_offset[None, :]
    inp_vals = tl.load(inp_ptrs, mask=mask, other=get_dtype_min(inp.type.element_ty))
    block_value, block_index = tl.max(inp_vals, axis=1, return_indices=True)
    block_index = (pid_n * BLOCK_N + block_index).to(tl.int64)
    if inp.type.element_ty.is_floating():
        has_nan = tl.max((inp_vals != inp_vals).to(tl.int32), axis=1) > 0
        block_value = tl.where(has_nan, float("nan"), block_value)
        block_index = tl.where(has_nan, tl.zeros_like(block_index), block_index)
    workspace_offset = pid_n * M + m_offset
    tl.store(partial_value + workspace_offset, block_value, mask=m_offset < M)
    tl.store(partial_index + workspace_offset, block_index, mask=m_offset < M)


@triton.jit
def _max_dim_final_kernel(
    partial_value,
    partial_index,
    out_value,
    out_index,
    M,
    N_TILES,
    BLOCK_M: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dtype = partial_value.type.element_ty
    min_value = get_dtype_min(dtype)
    result = tl.full([BLOCK_M], min_value, dtype)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int64)
    result_nan = tl.zeros([BLOCK_M], dtype=tl.int1)
    for start in range(0, N_TILES, BLOCK_T):
        t_offset = start + tl.arange(0, BLOCK_T)
        mask = (m_offset[:, None] < M) & (t_offset[None, :] < N_TILES)
        offset = t_offset[None, :] * M + m_offset[:, None]
        values = tl.load(partial_value + offset, mask=mask, other=min_value)
        indices = tl.load(partial_index + offset, mask=mask, other=0)
        block_value = tl.max(values, axis=1).to(dtype)
        if dtype.is_floating():
            result_nan = result_nan | (
                tl.max((values != values).to(tl.int32), axis=1) > 0
            )
        update = block_value > result
        candidate = tl.min(
            tl.where(
                (values == block_value[:, None]) & mask,
                indices,
                9223372036854775807,
            ),
            axis=1,
        )
        result = tl.where(update, block_value, result)
        result_index = tl.where(update, candidate, result_index)
    if dtype.is_floating():
        result = tl.where(result_nan, float("nan"), result)
    tl.store(out_value + m_offset, result, mask=m_offset < M)
    tl.store(out_index + m_offset, result_index, mask=m_offset < M)


@triton.jit
def _max_dim_stride_partial_kernel(
    inp,
    partial_value,
    partial_index,
    M,
    N,
    K,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offset = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (n_offset[:, None] < N) & (k_offset[None, :] < K)
    offset = (
        pid_m.to(tl.int64) * N * K
        + n_offset[:, None].to(tl.int64) * K
        + k_offset[None, :]
    )
    dtype = inp.type.element_ty
    values = tl.load(inp + offset, mask=mask, other=get_dtype_min(dtype))
    block_value, block_index = tl.max(values, axis=0, return_indices=True)
    block_index = (pid_n * BLOCK_N + block_index).to(tl.int64)
    if dtype.is_floating():
        has_nan = tl.max((values != values).to(tl.int32), axis=0) > 0
        block_value = tl.where(has_nan, float("nan"), block_value)
        block_index = tl.where(has_nan, tl.zeros_like(block_index), block_index)
    workspace_offset = pid_n * (M * K) + pid_m * K + k_offset
    tl.store(partial_value + workspace_offset, block_value, mask=k_offset < K)
    tl.store(partial_index + workspace_offset, block_index, mask=k_offset < K)


def _use_split(M: int, N: int) -> bool:
    return N >= _MIN_SPLIT_REDUCTION and M * N >= _MIN_SPLIT_ELEMENTS


def _use_stride(M: int, N: int, K: int) -> bool:
    return K >= 2 and N >= 1024 and M * N * K >= _MIN_SPLIT_ELEMENTS


def _stride(inp, M: int, N: int, K: int, out_value, out_index):
    if K <= 8:
        block_k = triton.next_power_of_2(K)
        block_n = 2048
    else:
        block_k = min(64, triton.next_power_of_2(K))
        block_n = max(256, 16384 // block_k)
    num_tiles = triton.cdiv(N, block_n)
    partial_value = torch.empty(
        (num_tiles * M * K,), dtype=inp.dtype, device=inp.device
    )
    partial_index = torch.empty(
        (num_tiles * M * K,), dtype=torch.int64, device=inp.device
    )
    with torch_device_fn.device(inp.device):
        _max_dim_stride_partial_kernel[(M, num_tiles, triton.cdiv(K, block_k))](
            inp,
            partial_value,
            partial_index,
            M,
            N,
            K,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
        )
        _max_dim_final_kernel[(triton.cdiv(M * K, _FINAL_M),)](
            partial_value,
            partial_index,
            out_value,
            out_index,
            M * K,
            num_tiles,
            BLOCK_M=_FINAL_M,
            BLOCK_T=_FINAL_T,
        )
    return out_value, out_index


def _single(inp, M: int, N: int):
    out_value = torch.empty((M,), dtype=inp.dtype, device=inp.device)
    out_index = torch.empty((M,), dtype=torch.int64, device=inp.device)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        _max_dim_single_kernel[grid](
            inp,
            out_value,
            out_index,
            M,
            N,
            BLOCK_M=1,
            BLOCK_N=min(4096, max(1, triton.next_power_of_2(N))),
        )
    return out_value, out_index


def _split(inp, M: int, N: int):
    num_tiles = triton.cdiv(N, _PARTIAL_N)
    partial_value = torch.empty((num_tiles, M), dtype=inp.dtype, device=inp.device)
    partial_index = torch.empty((num_tiles, M), dtype=torch.int64, device=inp.device)
    out_value = torch.empty((M,), dtype=inp.dtype, device=inp.device)
    out_index = torch.empty((M,), dtype=torch.int64, device=inp.device)
    with torch_device_fn.device(inp.device):
        _max_dim_partial_kernel[(M, num_tiles)](
            inp,
            partial_value,
            partial_index,
            M,
            N,
            BLOCK_M=1,
            BLOCK_N=_PARTIAL_N,
        )
        _max_dim_final_kernel[(triton.cdiv(M, _FINAL_M),)](
            partial_value,
            partial_index,
            out_value,
            out_index,
            M,
            num_tiles,
            BLOCK_M=_FINAL_M,
            BLOCK_T=_FINAL_T,
        )
    return out_value, out_index


def max_dim(inp: torch.Tensor, dim: int = None, keepdim: bool = False):
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = list(inp.shape)
    dim = dim % inp.ndim
    N = shape[dim]
    shape[dim] = 1
    M = 1
    for size in shape[:dim]:
        M *= size
    K = 1
    for size in shape[dim + 1 :]:
        K *= size

    inp = inp.contiguous()
    out_value = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    out_index = torch.empty(shape, dtype=torch.int64, device=inp.device)
    flat_value = out_value.view(-1)
    flat_index = out_index.view(-1)

    rows = M * K
    if _use_stride(M, N, K):
        values, indices = _stride(inp, M, N, K, flat_value, flat_index)
        # A NaN partial is caught by the final reduction.  Fall back to the
        # exact packed-key kernel only for this rare path.
        if inp.dtype.is_floating_point and bool((flat_value != flat_value).any()):
            compressed = inp.permute(
                *[i for i in range(inp.ndim) if i != dim], dim
            ).contiguous()
            values, indices = _single(compressed, rows, N)
            flat_value.copy_(values)
            flat_index.copy_(indices)
    else:
        # Keep the reduction axis last and make the input contiguous.  For a
        # non-last reduction dim this is a copy; the split kernel still
        # recovers the parallelism lost in the old one-program-per-row path.
        input_4d = inp.permute(
            *[i for i in range(inp.ndim) if i != dim], dim
        ).contiguous()
        if _use_split(rows, N):
            values, indices = _split(input_4d, rows, N)
            flat_value.copy_(values)
            flat_index.copy_(indices)
            # NaN would otherwise be lost by the finite-value partial maxima.
            if inp.dtype.is_floating_point and bool((flat_value != flat_value).any()):
                values, indices = _single(input_4d, rows, N)
                flat_value.copy_(values)
                flat_index.copy_(indices)
        else:
            values, indices = _single(input_4d, rows, N)
            flat_value.copy_(values)
            flat_index.copy_(indices)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)
    return _MaxOut(values=out_value, indices=out_index)
