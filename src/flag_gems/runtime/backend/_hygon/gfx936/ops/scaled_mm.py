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

from flag_gems.ops.scaled_mm import _is_large_dense_fp8_pair, _prepare_scaled_mm
from flag_gems.ops.scaled_mm import _scaled_mm_impl as _generic_scaled_mm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _decode_fp8(x, E4: tl.constexpr):
    if E4:
        # Align the three mantissa bits with FP16. The exponent bias
        # difference (15 - 7) requires an exact factor of 256, also for
        # subnormals. E4M3FN reserves only the largest magnitude for NaN.
        bits = x.to(tl.uint16)
        mag = bits & 0x7F
        half = (mag << 7) | ((bits & 0x80) << 8)
        half = tl.where(mag == 0x7F, 0x7E00, half)
        return half.to(tl.uint16).to(tl.float16, bitcast=True) * tl.full(
            (), 256, tl.float16
        )
    else:
        # E5M2 already uses the FP16 exponent bias and special values.
        return (x.to(tl.uint16) << 8).to(tl.uint16).to(tl.float16, bitcast=True)


@libentry()
@triton.jit
def _scaled_mm_kernel(
    A,
    B,
    SA,
    SB,
    Bias,
    Out,
    K: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    A_E4: tl.constexpr,
    B_E4: tl.constexpr,
    ROW_A: tl.constexpr,
    ROW_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # The dense path has full tiles and a column-major right operand.
    # Decode in registers to avoid the long gfx936 FP8 cast sequence.
    A = A.to(tl.pointer_type(tl.uint8))
    B = B.to(tl.pointer_type(tl.uint8))
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in range(K // BLOCK_K):
        kk = block * BLOCK_K + k
        a = tl.load(A + m[:, None] * K + kk[None, :])
        b = tl.load(B + kk[:, None] + n[None, :] * K)
        acc = tl.dot(_decode_fp8(a, A_E4), _decode_fp8(b, B_E4), acc)
    if ROW_A:
        acc *= tl.load(SA + m)[:, None]
    else:
        acc *= tl.load(SA)
    if ROW_B:
        acc *= tl.load(SB + n)[None, :]
    else:
        acc *= tl.load(SB)
    if Bias is not None:
        acc += tl.load(Bias + n)[None, :].to(tl.float32)
    tl.store(Out + m[:, None] * OM + n[None, :] * ON, acc)


def _scaled_mm_impl(self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out):
    args = self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    if not _is_large_dense_fp8_pair(self, mat2):
        return _generic_scaled_mm(*args)

    scale_a, scale_b, bias, out, row_a, row_b = _prepare_scaled_mm(*args)
    m, k = self.shape
    n = mat2.shape[1]
    bm, bn, bk = 32, 32, 32
    with torch_device_fn.device(self.device):
        _scaled_mm_kernel[(m // bm, n // bn)](
            self,
            mat2,
            scale_a,
            scale_b,
            bias,
            out,
            k,
            *out.stride(),
            self.dtype == torch.float8_e4m3fn,
            mat2.dtype == torch.float8_e4m3fn,
            row_a,
            row_b,
            bm,
            bn,
            bk,
            num_warps=1,
            num_stages=2,
        )
    return out


def scaled_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    logger.debug("GEMS_HYGON_GFX936 SCALED_MM")
    # Match ATen GPU semantics: scale_result and the fast accumulation hint
    # do not change the mathematical result in this implementation.
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, None
    )


def scaled_mm_out(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    logger.debug("GEMS_HYGON_GFX936 SCALED_MM_OUT")
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    )
