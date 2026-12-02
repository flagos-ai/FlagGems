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

"""Kunlunxin (XPU) specialization of ``aten::_fw_primal_copy``."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAXD = 8
# 16K elements per program with 8 warps measured best on this backend
# (aggregate 0.8376 vs 0.7283 for the generic 8K/4-warp config).
_BLOCK = 1 << 14
_NW = 8


@triton.jit
def _copy_flat_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    vals = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, vals, mask=mask)


@triton.jit
def _copy_strided_kernel(
    src_ptr,
    dst_ptr,
    sizes_ptr,
    strides_ptr,
    ndim,
    numel,
    BLOCK: tl.constexpr,
    MAXD: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    rem = offs.to(tl.int64)
    src_off = tl.zeros([BLOCK], dtype=tl.int64)
    for d in tl.static_range(MAXD):
        dd = ndim - 1 - d
        active = dd >= 0
        dd_safe = tl.maximum(dd, 0)
        size_d = tl.load(sizes_ptr + dd_safe)
        stride_d = tl.load(strides_ptr + dd_safe)
        size_safe = tl.where(active, size_d, 1)
        stride_safe = tl.where(active, stride_d, 0)
        idx_d = rem % size_safe
        rem = rem // size_safe
        src_off += idx_d.to(tl.int64) * stride_safe
    vals = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + offs, vals, mask=mask)


def _fw_primal_copy(self: torch.Tensor, level: int) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN _FW_PRIMAL_COPY")
    block, warps = _BLOCK, _NW
    if not self.is_contiguous() and self.dim() > _MAXD:
        return self.contiguous()
    numel = self.numel()
    if self.is_contiguous():
        out = torch.empty_like(self)
        if numel == 0:
            return out
        grid = (triton.cdiv(numel, block),)
        _copy_flat_kernel[grid](self, out, numel, BLOCK=block, num_warps=warps)
        return out
    out = torch.empty_like(self, memory_format=torch.contiguous_format)
    if numel == 0:
        return out
    sizes = torch.tensor(list(self.shape), dtype=torch.int64, device=self.device)
    strides = torch.tensor(list(self.stride()), dtype=torch.int64, device=self.device)
    ndim = len(self.shape)
    grid = (triton.cdiv(numel, block),)
    _copy_strided_kernel[grid](
        self, out, sizes, strides, ndim, numel, BLOCK=block, MAXD=_MAXD, num_warps=warps
    )
    return out


def _fw_primal_copy_out(
    self: torch.Tensor, level: int, *, out: torch.Tensor
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN _FW_PRIMAL_COPY_OUT")
    block, warps = _BLOCK, _NW
    if out.dtype != self.dtype:
        raise RuntimeError("_fw_primal_copy.out: dtype of input and output must match.")
    if out.device != self.device:
        raise RuntimeError(
            "_fw_primal_copy.out: input and output must be on the same device."
        )
    if out.shape != self.shape:
        out.resize_(self.shape)
    if self.dim() > _MAXD:
        out.copy_(self)
        return out
    numel = self.numel()
    if numel == 0:
        return out
    if self.is_contiguous() and out.is_contiguous():
        grid = (triton.cdiv(numel, block),)
        _copy_flat_kernel[grid](self, out, numel, BLOCK=block, num_warps=warps)
        return out
    src = self if self.is_contiguous() else self.contiguous()
    dst = out if out.is_contiguous() else out.contiguous()
    sizes = torch.tensor(list(src.shape), dtype=torch.int64, device=src.device)
    strides = torch.tensor(list(src.stride()), dtype=torch.int64, device=src.device)
    ndim = len(src.shape)
    grid = (triton.cdiv(numel, block),)
    _copy_strided_kernel[grid](
        src, dst, sizes, strides, ndim, numel, BLOCK=block, MAXD=_MAXD, num_warps=warps
    )
    return out
