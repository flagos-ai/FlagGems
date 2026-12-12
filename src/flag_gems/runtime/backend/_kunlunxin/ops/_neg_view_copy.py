# Copyright 2026 The FlagOS Contributors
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

"""Kunlunxin ``aten::_neg_view_copy`` (materialized negation).

The generic kernel launches a 2048-byte tile with at most two warps and one
program per tile.  On P800 that reaches ~68 GB/s, ~23x slower than the native
copy (0.99 ms vs 0.043 ms for 16.7M fp16 elements).  Here the contiguous path
runs through the tuned KLX pointwise codegen (12 CTAs, large buffer, unroll 8),
which lands within a few percent of native.

Sign handling is done at the bit level for three independent reasons:

* ``v * -1.0`` (the generic expression) does not negate ``+0.0`` to ``-0.0``
  for bfloat16 on this backend, which failed
  ``test_neg_view_copy_special_values[dtype6-nan]``.  Unary ``-x`` in the
  pointwise codegen has the same defect for bfloat16.
* An in-kernel ``bitcast`` of bfloat16 to int16 (or an int16 XOR) is not
  usable: bfloat16 is internally widened to fp32, so the bitcast trips
  ``TritonXPUDtypeConvert`` (32->16), and an int16-lane ``^`` promotes the
  mask to int32 and flips the wrong half of every 32-bit lane (50% of the
  elements come out wrong), while int16 arithmetic negation fails to select
  in llc.
* An int32-lane XOR is exact for a single fp32 value and, with mask
  ``0x80008000``, for a *pair* of fp16/bfloat16 values: it flips bit 15 and
  bit 31, i.e. the sign bit of both 16-bit lanes, including zeros, NaNs,
  infinities and subnormals.  Keeping the mask as a signed int32 literal
  avoids the scalar-promotion path above.

The pair view needs a 4-byte-aligned, even element count; odd tails (and
misaligned views) use a raw int16 kernel with a runtime mask, whose result is
exact as well.  Integer payloads use the generic implementation (arithmetic
negation is the two's-complement wrap ATen produces) and non-contiguous
layouts keep the generic strided kernel.
"""

import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig
from _kunlunxin.utils.pointwise_dynamic import pointwise_dynamic

from flag_gems.ops._neg_view_copy import _SUPPORTED
from flag_gems.ops._neg_view_copy import _negate as _generic_negate

logger = logging.getLogger(__name__)

# Same geometry as the tuned neg/__iand__ pointwise ops on this backend.  The
# 1D tiles fed here are dense contiguous views, so the xpu3 large-tile gather
# guard does not apply.
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def _neg_pair_i32(x):
    # 0x80008000 as int32: flip the sign bit of two adjacent 16-bit lanes
    # (fp16/bf16 pairs).  Writing it as a negative literal keeps it int32 and
    # avoids Triton's scalar promotion to int64.
    return x ^ -2147450880


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def _neg_i32(x):
    # 0x80000000 as int32: flip the sign bit of one fp32 lane.
    return x ^ -2147483648


@triton.jit(do_not_specialize=["n", "MASK"])
def _neg_i16_kernel(src, dst, n, MASK, BLOCK: tl.constexpr, NEED_MASK: tl.constexpr):
    """int16 sign flip with a runtime mask (odd tails / misaligned views)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = offs < n
        tl.store(dst + offs, tl.load(src + offs, mask=m) ^ MASK, mask=m)
    else:
        tl.store(dst + offs, tl.load(src + offs) ^ MASK)


def _neg_pair_16bit(src, dst):
    """Exact negation of fp16/bf16 via int32 lane pairs, int16 kernel tail."""
    numel = src.numel()
    nbytes = numel * src.element_size()
    if nbytes % 4 == 0 and src.data_ptr() % 4 == 0 and dst.data_ptr() % 4 == 0:
        try:
            pair_src = src.view(torch.int32)
            pair_dst = dst.view(torch.int32)
        except RuntimeError:
            pass
        else:
            _neg_pair_i32(pair_src, out0=pair_dst)
            return dst
    block = 256
    n = numel
    _neg_i16_kernel[((n + block - 1) // block,)](
        src.view(torch.int16),
        dst.view(torch.int16),
        n,
        -32768,
        BLOCK=block,
        NEED_MASK=(n % block != 0),
        num_warps=4,
    )
    return dst


def _negate(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Write ``-src`` into the pre-allocated ``dst``."""
    if src.numel() == 0:
        return dst
    if src.is_contiguous() and dst.is_contiguous():
        if src.dtype in (torch.float16, torch.bfloat16):
            return _neg_pair_16bit(src, dst)
        if src.dtype == torch.float32:
            try:
                pair_src = src.view(torch.int32)
                pair_dst = dst.view(torch.int32)
            except RuntimeError:
                return _generic_negate(src, dst)
            _neg_i32(pair_src, out0=pair_dst)
            return dst
    # Integer dtypes, strided/non-contiguous layouts and fp64 keep the generic
    # implementation (flat or stride-decomposing kernel).
    return _generic_negate(src, dst)


class _NegViewCopy(torch.autograd.Function):
    """Autograd bridge: ``d(-x)/dx == -grad_out``, both directions on device."""

    @staticmethod
    def forward(ctx, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        return _negate(x, out)

    @staticmethod
    def backward(ctx, grad_out):
        out = torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
        return _negate(grad_out, out)


def _neg_view_copy(self: torch.Tensor, *, out: torch.Tensor = None) -> torch.Tensor:
    """``aten::_neg_view_copy``: fresh contiguous tensor holding ``-self``.

    Passing ``out=`` selects the ``.out`` overload: the negated copy is
    written into the caller buffer and that object is returned.
    """
    if out is not None:
        return _neg_view_copy_out(self, out=out)
    logger.debug("GEMS_KUNLUNXIN _NEG_VIEW_COPY")
    if not isinstance(self, torch.Tensor):
        raise TypeError("_neg_view_copy expects a torch.Tensor input")
    if self.dtype not in _SUPPORTED:
        raise RuntimeError("_neg_view_copy is not implemented for " + str(self.dtype))

    if self.requires_grad and torch.is_grad_enabled():
        return _NegViewCopy.apply(self)
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    return _negate(self, out)


def _neg_view_copy_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """``aten::_neg_view_copy.out``: write ``-self`` into ``out``."""
    logger.debug("GEMS_KUNLUNXIN _NEG_VIEW_COPY_OUT")
    if not isinstance(self, torch.Tensor):
        raise TypeError("_neg_view_copy expects a torch.Tensor input")
    if self.dtype not in _SUPPORTED:
        raise RuntimeError("_neg_view_copy is not implemented for " + str(self.dtype))
    if not isinstance(out, torch.Tensor):
        raise TypeError("_neg_view_copy.out expects a torch.Tensor out buffer")
    if out.dtype != self.dtype:
        raise RuntimeError("_neg_view_copy.out: dtype of input and output must match.")
    if out.device != self.device:
        raise RuntimeError(
            "_neg_view_copy.out: input and output must be on the same device."
        )
    if out.shape != self.shape:
        out.resize_(self.shape)
    return _negate(self, out)
