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
"""Kunlunxin override for ``aten::_cast_Char``.

Structurally this mirrors the tuned ``cast_Byte`` implementation (affine MULT
fast path plus a coalesced row kernel), and differs only where the native int8
op does:

* NaN narrows to 0 for float16/float32 but to -1 for bfloat16 on this backend,
  so the value converter is dtype aware.
* The result layout follows ATen's ``infer_dense_strides`` (same helper the
  byte op uses), which keeps the input's layout permutation instead of
  returning a contiguous buffer.

The flat gather/scatter formulation used previously ran at ~0.1x of native on
large tensors because XPU lowers the per-lane offset chain to a "Discrete"
access; the affine/row formulation below avoids that.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Char import cast_Char as _generic_cast_Char
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.cast_Byte import (
    _infer_dense_strides,
    _row_partition,
    _uniform_multiple,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["cast_Char"]

_SUPPORTED = (
    torch.bool,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@triton.jit
def _cast_char_value(x):
    # bfloat16 arrives through a uint16 alias and is rebuilt from its raw bits:
    # the natural bf16 -> f32 -> i32 chain is folded into `fptosi bfloat`, which
    # the XPU LLVM cannot select (same workaround as cast_Byte).
    if x.dtype == tl.uint16:
        # bf16: native NaN narrows to -1, which the plain chain already yields
        x = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        x = x.to(tl.int32)
    elif x.dtype.is_floating():
        if x.dtype == tl.float16:
            x = x.to(tl.float32)
        # NaN must narrow to 0.  A `tl.where(x != x, 0.0, x)` select makes the
        # whole store cone fall back to a scalar loop on this backend (0.25x vs
        # 0.52x at 16.7M elements), so clamp instead: any |x| >= 1e30 already
        # saturates the int32 conversion to the same byte as native, and NaN
        # becomes -1e30 -> INT_MIN -> 0.
        x = tl.minimum(tl.maximum(x, -1e30), 1e30)
        x = x.to(tl.int32)
    return x.to(tl.int8)


@libentry()
@triton.jit
def _cast_char_kernel(X, Y, N, MULT: tl.constexpr, BLOCK: tl.constexpr):
    # MULT == 1 is the non-overlapping-and-dense case (output keeps the input
    # strides); a uniform subsample uses MULT == c and stays a single affine
    # pass with no per-lane index arithmetic.
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets * MULT, mask, other=0)
    tl.store(Y + offsets, _cast_char_value(x), mask)


@libentry()
@triton.jit
def _cast_char_row_kernel(
    X,
    Y,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    Y_STRIDES: tl.constexpr,
    ROW_DIM: tl.constexpr,
    ROW_LEN: tl.constexpr,
    NCOL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program copies BLOCK consecutive columns of one row along the dense
    # output's stride-1 dimension, so both accesses stay affine and coalesced.
    pid = tl.program_id(0)
    row = pid // NCOL_BLOCKS
    col_block = pid % NCOL_BLOCKS
    src_base = 0
    dst_base = 0
    remaining = row
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        if dim != ROW_DIM:
            idx = remaining % SHAPE[dim]
            src_base += idx * X_STRIDES[dim]
            dst_base += idx * Y_STRIDES[dim]
            remaining //= SHAPE[dim]
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < ROW_LEN
    x = tl.load(X + src_base + cols * X_STRIDES[ROW_DIM], mask, other=0)
    tl.store(Y + dst_base + cols * Y_STRIDES[ROW_DIM], _cast_char_value(x), mask)


def cast_Char(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_CHAR")
    if self.dtype == torch.int8:
        return self
    if (
        self.device.type == "cpu"
        or self.layout != torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or self.dtype not in _SUPPORTED
    ):
        # Unsupported inputs (complex/quantized/negative-view/sparse dtypes)
        # take the reference-vendor path via the generic implementation.
        return _generic_cast_Char(self, non_blocking=non_blocking)
    n = self.numel()
    if n == 0:
        return torch.empty_like(self, dtype=torch.int8)
    with torch_device_fn.device(self.device):
        # bfloat16 is read through a uint16 alias (same element size, so the
        # reinterpretation keeps size/strides) and widened in the kernel.
        src = self.view(torch.uint16) if self.dtype == torch.bfloat16 else self
        if self.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(self):
            out = torch.empty_strided(
                self.size(), self.stride(), dtype=torch.int8, device=self.device
            )
            # Larger blocks cut the discrete-access overhead that dominates the
            # flat path on XPU (measured 0.076x -> 0.24x at 16.7M elements);
            # keep small inputs on a small block to avoid masking waste. Cap at
            # 2048: a wider tile trips ConvertTritonXPUToLLVM on the float ->
            # int8 lowering ("triton_xpu.unpack reached lowering without a
            # bufPtr"), the same cap cast_Byte uses.
            block = min(2048, triton.next_power_of_2(n))
            _cast_char_kernel[(triton.cdiv(n, block),)](src, out, n, 1, BLOCK=block)
        else:
            strides = _infer_dense_strides(tuple(self.size()), self.stride())
            out = torch.empty_strided(
                self.size(), strides, dtype=torch.int8, device=self.device
            )
            mult = _uniform_multiple(tuple(self.size()), self.stride(), strides)
            if mult is not None:
                # Same 2048 tile cap as the flat path above: wider tiles fail to
                # lower for floating-point sources on this backend.
                block = min(2048, triton.next_power_of_2(n))
                _cast_char_kernel[(triton.cdiv(n, block),)](
                    src, out, n, mult, BLOCK=block
                )
            else:
                row_dim, row_len, rows, block, ncol = _row_partition(
                    tuple(self.size()), strides
                )
                _cast_char_row_kernel[(rows * ncol,)](
                    src,
                    out,
                    tuple(self.size()),
                    self.stride(),
                    tuple(strides),
                    row_dim,
                    row_len,
                    ncol,
                    BLOCK=block,
                )
    return out
