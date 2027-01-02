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
"""Kunlunxin override for ``aten::_cast_Double``.

The generic implementation allocates a contiguous output for strided inputs
whose layout is not non-overlapping-and-dense, while the native ``_cast_Double``
allocates the dense layout with the input's dimension permutation
(``infer_dense_strides``).  The vendor runtime's ``torch.empty_like`` falls
back to a contiguous allocation for such views, so the generic result failed
the stride assertions of tests/test_cast_Double (permuted_slice layout).

The override derives the output strides per ATen's preserve-format rule, the
same pattern as the cast_Char override, and adds native-layout-aware launch
shapes: the generic BLOCK=1024 tile is launch-bound on this backend (one small
program per 1024 elements), so the fast path uses unmasked wide tiles with a
raised DMA buffer limit.  Non-overlapping strided views whose memory layout is
a uniform stride-K sequence (e.g. ``x[:, ::2]``) get a dedicated stride-K
kernel instead of the per-element divmod mapping.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Double import _cast_double_kernel, _cast_double_strided
from flag_gems.ops.cast_Double import cast_Double as _generic_cast_Double
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.cast_Byte import _infer_dense_strides
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["cast_Double"]

_SUPPORTED = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_STRIDE_K_BLOCK = 4096
_WIDE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_non_overlap_dense = torch.ops.aten.is_non_overlapping_and_dense  # torch-ok: metadata


@libentry()
@triton.jit
def _cast_double_flat(X, Y, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets)
    tl.store(Y + offsets, x.to(tl.float64))


@libentry()
@triton.jit
def _cast_double_stride_k(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets * K)
    tl.store(Y + offsets, x.to(tl.float64))


@libentry()
@triton.jit
def _cast_complex_double_kernel(Real, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(Real + offsets * 2, mask=mask, other=0.0)
    tl.store(Y + offsets, x.to(tl.float64), mask=mask)


def _cast_double_complex_out(x):
    out = torch.empty(x.size(), dtype=torch.float64, device=x.device)
    n = x.numel()
    if n == 0:
        return out
    real = torch.view_as_real(x)  # torch-ok: zero-copy metadata view
    with torch_device_fn.device(x.device):
        _cast_complex_double_kernel[(triton.cdiv(n, 1024),)](real, out, n, BLOCK=1024)
    return out


class _CastDoubleComplex(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.input_dtype = x.dtype
        return _cast_double_complex_out(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.input_dtype)


def _pick_block(n):
    if n <= 1024:
        return 1024
    if n <= 65536:
        return 8192
    if n <= 262144:
        return 16384
    return 32768


def _uniform_flat_stride(size, stride):
    """Return K when flat offset == K * row-major index, else 0."""
    if not size:
        return 0
    k = stride[-1]
    if k <= 0:
        return 0
    inner = 1
    for dim in range(len(size) - 1, -1, -1):
        if stride[dim] != k * inner:
            return 0
        inner *= size[dim]
    return k


def cast_Double(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_DOUBLE")
    if self.dtype == torch.float64:
        return self
    if (
        self.is_complex()
        and self.device.type != "cpu"
        and self.layout == torch.strided
        and not self.is_neg()
        and self.is_contiguous()
        and self.dtype in (torch.complex64, torch.complex128)
    ):
        if self.requires_grad and torch.is_grad_enabled():
            return _CastDoubleComplex.apply(self)
        return _cast_double_complex_out(self)
    if (
        self.device.type == "cpu"
        or self.layout != torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or (self.requires_grad and torch.is_grad_enabled())
        or self.dtype not in _SUPPORTED
    ):
        # Unsupported inputs (complex/quantized/negative-view/sparse dtypes,
        # autograd-tracked inputs, CPU) take the generic fallback path.
        return _generic_cast_Double(self, non_blocking=non_blocking)
    n = self.numel()
    dense = self.is_contiguous() or _non_overlap_dense(self)
    if dense:
        out = torch.empty_strided(  # torch-ok: allocation only
            self.size(), self.stride(), dtype=torch.float64, device=self.device
        )
    else:
        # Match the reference _cast_Double output layout (infer_dense_strides).
        out = torch.empty_strided(  # torch-ok: allocation only
            self.size(),
            _infer_dense_strides(tuple(self.size()), self.stride()),
            dtype=torch.float64,
            device=self.device,
        )
    if n == 0:
        return out
    with torch_device_fn.device(self.device):
        if dense and self.dtype in _WIDE_DTYPES:
            block = _pick_block(n)
            grid = (triton.cdiv(n, block),)
            opts = {"num_warps": 4}
            if block >= 16384:
                opts["buffer_size_limit"] = 4096
            if n % block == 0:
                _cast_double_flat[grid](self, out, BLOCK=block, **opts)
            else:
                tail_grid = (triton.cdiv(n, 1024),)
                _cast_double_kernel[tail_grid](self, out, n, BLOCK=1024)
        elif dense:
            # The wide int16/bool conversion trips the TritonXPU-to-LLVM
            # lowering; the generic BLOCK=1024 kernel covers every dtype.
            grid = (triton.cdiv(n, 1024),)
            _cast_double_kernel[grid](self, out, n, BLOCK=1024)
        else:
            k = _uniform_flat_stride(tuple(self.size()), self.stride())
            if (
                self.dtype in _WIDE_DTYPES
                and k > 1
                and out.is_contiguous()
                and self.ndim > 0
                and n % _STRIDE_K_BLOCK == 0
                and n * k < 2**31
            ):
                grid = (n // _STRIDE_K_BLOCK,)
                _cast_double_stride_k[grid](
                    self,
                    out,
                    K=k,
                    BLOCK=_STRIDE_K_BLOCK,
                    num_warps=4,
                )
            else:
                order = sorted(
                    range(self.ndim), key=lambda dim: out.stride(dim), reverse=True
                )
                shape = tuple(self.shape[dim] for dim in order)
                strides = tuple(self.stride(dim) for dim in order)
                grid = (triton.cdiv(n, 1024),)
                _cast_double_strided[grid](self, out, n, shape, strides, BLOCK=1024)
    return out
