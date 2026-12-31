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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_TL_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float64: tl.float64,
    torch.int64: tl.int64,
    torch.int32: tl.int32,
    torch.int16: tl.int16,
    torch.int8: tl.int8,
    torch.uint8: tl.uint8,
}


@triton.jit
def _fused_contig_kernel(
    out_ptr,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    NPT: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr = p0
    off = o0
    num = n0
    if NPT > 1:
        sel = t == 1
        ptr = tl.where(sel, p1, ptr)
        off = tl.where(sel, o1, off)
        num = tl.where(sel, n1, num)
    if NPT > 2:
        sel = t == 2
        ptr = tl.where(sel, p2, ptr)
        off = tl.where(sel, o2, off)
        num = tl.where(sel, n2, num)
    if NPT > 3:
        sel = t == 3
        ptr = tl.where(sel, p3, ptr)
        off = tl.where(sel, o3, off)
        num = tl.where(sel, n3, num)
    if NPT > 4:
        sel = t == 4
        ptr = tl.where(sel, p4, ptr)
        off = tl.where(sel, o4, off)
        num = tl.where(sel, n4, num)
    if NPT > 5:
        sel = t == 5
        ptr = tl.where(sel, p5, ptr)
        off = tl.where(sel, o5, off)
        num = tl.where(sel, n5, num)
    if NPT > 6:
        sel = t == 6
        ptr = tl.where(sel, p6, ptr)
        off = tl.where(sel, o6, off)
        num = tl.where(sel, n6, num)
    if NPT > 7:
        sel = t == 7
        ptr = tl.where(sel, p7, ptr)
        off = tl.where(sel, o7, off)
        num = tl.where(sel, n7, num)

    idx = k.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pp = ptr.to(tl.pointer_type(DT))
    if MASKED:
        valid = idx < num
        x = tl.load(pp + idx, mask=valid)
        tl.store(out_ptr + off + idx, x, mask=valid)
    else:
        x = tl.load(pp + idx)
        tl.store(out_ptr + off + idx, x)


@triton.jit
def _copy_stride_kernel(
    out_ptr,
    src_ptr,
    out_off,
    n_elements,
    D0,
    S0,
    D1,
    S1,
    D2,
    S2,
    D3,
    S3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    local = offs
    i3 = local % D3
    local = local // D3
    i2 = local % D2
    local = local // D2
    i1 = local % D1
    local = local // D1
    i0 = local
    phys = (
        i0.to(tl.int64) * S0
        + i1.to(tl.int64) * S1
        + i2.to(tl.int64) * S2
        + i3.to(tl.int64) * S3
    )
    x = tl.load(src_ptr + phys, mask=mask)
    tl.store(out_ptr + out_off + offs, x, mask=mask)


def _copy_tensor_into(out, tensor, out_off):
    total = tensor.numel()
    dims = [1, 1, 1, 1]
    strides = [0, 0, 0, 0]
    for index, (dim, stride) in enumerate(zip(tensor.shape, tensor.stride())):
        dims[index] = dim
        strides[index] = stride
    block = 4096
    grid = (triton.cdiv(total, block),)
    with torch_device_fn.device(tensor.device):
        _copy_stride_kernel[grid](
            out,
            tensor,
            out_off,
            total,
            dims[0],
            strides[0],
            dims[1],
            strides[1],
            dims[2],
            strides[2],
            dims[3],
            strides[3],
            BLOCK=block,
            num_warps=8,
        )


def _fused_contig(ts, out):
    dtype = ts[0].dtype
    offsets = []
    cur = 0
    for t in ts:
        offsets.append(cur)
        cur += t.numel()
    npt = len(ts)
    nums = [t.numel() for t in ts]
    esize = ts[0].element_size()
    block = 16384 if esize <= 2 else 4096
    # Every tensor runs on the same chunk grid, so the unmasked path is only
    # safe when all tensors have the same size and that size is a whole number
    # of blocks. Unequal sizes otherwise leave the shorter tensors with fewer
    # chunks than max_chunks and read/write past their storage.
    equal_sizes = all(num == nums[0] for num in nums)
    masked = not equal_sizes or nums[0] % block != 0
    max_chunks = max((num + block - 1) // block for num in nums)
    ptrs = [t.data_ptr() for t in ts] + [0] * (8 - npt)
    offs = offsets + [0] * (8 - npt)
    ns = nums + [0] * (8 - npt)
    tl_dt = _TL_DTYPE[dtype]
    with torch_device_fn.device(ts[0].device):
        _fused_contig_kernel[(npt, max_chunks)](
            out,
            *ptrs,
            *offs,
            *ns,
            NPT=npt,
            MASKED=masked,
            BLOCK=block,
            DT=tl_dt,
            num_warps=8,
        )
    return out


def flatten_dense_tensors(tensors):
    logger.debug("GEMS_KUNLUNXIN FLATTEN_DENSE_TENSORS")
    if isinstance(tensors, (list, tuple)) and tensors:
        ts = list(tensors)
        if all(isinstance(t, torch.Tensor) for t in ts):
            same_device = all(t.device == ts[0].device for t in ts)
            dense = all(
                t.layout == torch.strided and not (t.is_conj() or t.is_neg())
                for t in ts
            )
            supported = dense and same_device and all(t.dtype in _TL_DTYPE for t in ts)
            if supported:
                out_dtype = ts[0].dtype
                for t in ts[1:]:
                    out_dtype = torch.promote_types(out_dtype, t.dtype)
                if out_dtype in _TL_DTYPE:
                    small_rank = all(t.dim() <= 4 for t in ts)
                    uniform = all(t.dtype == ts[0].dtype for t in ts)
                    if len(ts) == 1 and ts[0].is_contiguous():
                        return ts[0].view(-1)
                    if small_rank and len(ts) <= 8:
                        total = 0
                        for t in ts:
                            total += t.numel()
                        out = torch.empty(total, dtype=out_dtype, device=ts[0].device)
                        if total == 0:
                            return out
                        if (
                            uniform
                            and len(ts) >= 2
                            and all(t.numel() > 0 for t in ts)
                            and all(t.is_contiguous() for t in ts)
                        ):
                            return _fused_contig(ts, out)
                        cur = 0
                        for t in ts:
                            if t.numel() > 0:
                                _copy_tensor_into(out, t, cur)
                            cur += t.numel()
                        return out
    from flag_gems.ops.flatten_dense_tensors import (
        flatten_dense_tensors as _generic_flatten,
    )

    return _generic_flatten(tensors)
