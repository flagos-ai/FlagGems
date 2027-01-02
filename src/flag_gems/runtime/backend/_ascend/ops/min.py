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
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.min import (  # noqa: F401 — re-export for test introspection
    _global_plan,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def min_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=max_value)
    min_val = tl.min(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, min_val)


@libentry()
@triton.jit
def min_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    max_value = get_dtype_max(mid.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=max_value)
    min_val = tl.min(mid_val)
    tl.store(out, min_val)


@libentry()
@triton.jit
def min_kernel_persist(inp, mid, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0)
    nprog = ext.num_programs(0)
    lane = tl.arange(0, BLOCK_SIZE)
    max_value = get_dtype_max(inp.type.element_ty)
    acc = tl.full([BLOCK_SIZE], max_value, tl.float32)
    for blk in range(pid, tl.cdiv(M, BLOCK_SIZE), nprog):
        offset = blk * BLOCK_SIZE + lane
        mask = offset < M
        inp_val = tl.load(inp + offset, mask=mask, other=max_value).to(tl.float32)
        acc = tl.minimum(acc, inp_val)
    tl.store(mid + pid, tl.min(acc).to(mid.dtype.element_ty))


def heur_block_n(args):
    return triton.next_power_of_2(args["N"])


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("min"),
    key=[
        "M",
        "N",
    ],
)
@triton.jit
def min_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # set offset
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    # you just cannot create a function that return a tl.dtype in triton lang
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_offset[:, None] < M and n_offset[None, :] < N
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        if dtype is tl.int64:
            inp_vals = tl.where(mask, inp_vals, max_value)
        local_min, local_argmin = tl.min(inp_vals, 1, return_indices=True)
        # if return indices is not supported, call a tl.argmax in addition
        # local_argmin = tl.argmin(inp_vals, 1)
        update = local_min < min_values
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(update, start_n + local_argmin, argmin_values)

    offset_index = m_offset * K + pid_k
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    tl.store(out_value_ptrs, min_values, mask=mask1)
    tl.store(out_index_ptrs, argmin_values, mask=mask1)


@triton.jit
def _min_outer_kernel(
    inp,
    out_value,
    out_index,
    N,
    K,
    R: tl.constexpr,
    BC: tl.constexpr,
):
    """Reduction over a non-inner dimension: M is folded into the grid's y axis
    via the caller (pid_m encodes m * cdiv(K, R)); each program owns R adjacent
    k-columns and walks the N reduction dimension in BC-sized chunks, loading
    [R, BC] tiles."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k0 = pid_k * R + tl.arange(0, R)
    km = k0 < K
    base = pid_m.to(tl.int64) * N * K
    max_value = 3.4028234663852886e38
    best = tl.full([R], max_value, tl.float32)
    besti = tl.zeros([R], tl.int64)
    for n0 in range(0, N, BC):
        ns = n0 + tl.arange(0, BC)
        mask = km[:, None] & (ns[None, :] < N)
        v = tl.load(
            inp + base + ns[None, :].to(tl.int64) * K + k0[:, None],
            mask=mask,
            other=0,
        ).to(tl.float32)
        v = tl.where(mask, v, max_value)
        lmin, larg = tl.min(v, 1, return_indices=True)
        upd = lmin < best
        best = tl.where(upd, lmin, best)
        besti = tl.where(upd, n0 + larg, besti)
    out_off = pid_m.to(tl.int64) * K + k0
    tl.store(out_value + out_off, best.to(out_value.dtype.element_ty), mask=km)
    tl.store(out_index + out_off, besti, mask=km)


@triton.jit
def _min_inner_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    max_value = 3.4028234663852886e38
    best = tl.full([BLOCK_M], max_value, tl.float32)
    besti = tl.zeros([BLOCK_M], tl.int64)
    for c0 in range(0, N, BLOCK_N):
        c = c0 + tl.arange(0, BLOCK_N)
        mask = (m[:, None] < M) & (c[None, :] < N)
        v = tl.load(
            inp + m[:, None].to(tl.int64) * N + c[None, :],
            mask=mask,
            other=max_value,
        ).to(tl.float32)
        lmin, larg = tl.min(v, 1, return_indices=True)
        upd = lmin < best
        best = tl.where(upd, lmin, best)
        besti = tl.where(upd, c0 + larg, besti)
    tl.store(out_value + m, best.to(out_value.dtype.element_ty), mask=m < M)
    tl.store(out_index + m, besti, mask=m < M)


def min(inp):
    logger.debug("GEMS_ASCEND MIN")
    M = inp.numel()
    if M == 0:
        raise RuntimeError(
            "min(): Expected reduction dim to be specified for input.numel() == 0."
        )
    if not inp.is_contiguous():
        inp = inp.contiguous()
    dtype = inp.dtype
    if M <= 16384:
        block_size = triton.next_power_of_2(M)
        mid_size = 1
        mid = torch.empty((1,), dtype=dtype, device=inp.device)
        out = torch.empty([], dtype=dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            min_kernel_1[(1,)](inp, mid, M, block_size)
            min_kernel_2[(1,)](mid, out, 1, 1)
        return out
    # Persistent first stage: a single tile of 16384 overflows the UB for
    # multi-buffer on Ascend; 4096-element tiles with one program per vector
    # core measured 1.5x of ATen for a 1M tensor.
    block_size = 4096
    cores = 48
    try:
        props = torch.npu.get_device_properties(inp.device)
        cores = int(getattr(props, "vector_core_num", 0) or 0) or 48
    except Exception:
        pass
    mid_size = triton.cdiv(M, block_size)
    if mid_size > cores:
        mid_size = cores
    block_mid = triton.next_power_of_2(mid_size)
    mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
    out = torch.empty([], dtype=dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        min_kernel_persist[(mid_size,)](inp, mid, M, block_size)
        min_kernel_2[(1,)](mid, out, mid_size, block_mid)
    return out


def min_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_ASCEND MIN_DIM")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = inp.shape
    dim = dim % inp.ndim
    N = shape[dim]
    M = math.prod(shape[:dim])
    K = math.prod(shape[dim + 1 :])
    if inp.numel() == 0:
        # Native torch.min on this device returns zeros (and index 0) for a
        # reduction over an empty dim, and empty results for an empty spectator
        # dim; the old code divided by zero here.
        shape_list = list(shape)
        shape_list[dim] = 1
        out_value = torch.zeros(shape_list, dtype=inp.dtype, device=inp.device)
        out_index = torch.zeros(shape_list, dtype=torch.int64, device=inp.device)
        if not keepdim:
            out_value = torch.squeeze(out_value, dim)
            out_index = torch.squeeze(out_index, dim)
        Min_out = namedtuple("min", ["values", "indices"])
        return Min_out(values=out_value, indices=out_index)

    inp = inp.contiguous()

    shape_list = list(shape)
    shape_list[dim] = 1
    out_value = torch.empty(shape_list, dtype=inp.dtype, device=inp.device)
    out_index = torch.empty(shape_list, dtype=torch.int64, device=inp.device)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)

    with torch_device_fn.device(inp.device):
        if K == 1:
            # Inner (last-dim) reduction: tile the M rows and the N reduction
            # dimension; the old generic kernel used the GPU-tuned autotune
            # configs (BLOCK_M up to 256, BLOCK_N up to 256) which overflows
            # the Ascend UB or runs at 0.16x on 4096x4096.
            bm = 8
            bn = triton.next_power_of_2(N)
            if bn > 2048:
                bn = 2048
            grid = (triton.cdiv(M, bm),)
            _min_inner_kernel[grid](
                inp, out_value, out_index, M, N, BLOCK_M=bm, BLOCK_N=bn
            )
        else:
            # Non-inner reduction: each program handles R adjacent k columns
            # and walks N in BC chunks, loading [R, BC] tiles.  The old kernel
            # gathered one column per row and ran at 0.01x on (64, 512, 512).
            r = triton.next_power_of_2(K)
            if r > 128:
                r = 128
            bc = 64
            grid = (M, triton.cdiv(K, r))
            _min_outer_kernel[grid](inp, out_value, out_index, N, K, R=r, BC=bc)
    Min_out = namedtuple("min", ["values", "indices"])
    out = Min_out(values=out_value, indices=out_index)
    return out
