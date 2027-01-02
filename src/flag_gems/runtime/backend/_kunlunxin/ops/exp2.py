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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic
from .special_exp2 import (
    _SDNN_AVAILABLE,
    _SDNN_MIN_NUMEL,
    _special_exp2_sdnn,
)

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    unroll_num=4,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def exp2_func(x):
    LN2 = 0.69314718056
    return tl.exp(x.to(tl.float32) * LN2)


# Pointwise geometry for the in-place entry (KLX P800 probes):
# - isCloseVectorization=True drops the 16-bit small-shape time from ~6.4us to
#   ~5.5us (parity with vendor native) and speeds up the fp32 big tiles.
# - kunlunAutoGrid=True uses a single CTA up to 131072 elements and the
#   12-CTA grid (which enables the XPU interleave pass) above that.
# - unroll_num=16 is the safe plateau for all sizes; the 128 variant below is
#   only qualified on the 16.7M-element fp32 geometry (2M-lane tile), same as
#   special_exp2's large-fp32 path.
exp2_inplace_config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=16,
)

exp2_inplace_large_fp32_config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=128,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=exp2_inplace_config_)
@triton.jit
def exp2_inplace_func(x):
    LN2 = 0.6931471805599453
    return tl.exp(x.to(tl.float32) * LN2)


@pointwise_dynamic(
    promotion_methods=[(0, "INT_TO_FLOAT")], config=exp2_inplace_large_fp32_config_
)
@triton.jit
def exp2_inplace_large_fp32_func(x):
    LN2 = 6.931471805599453e-01
    return tl.exp(x.to(tl.float32) * LN2)


_LARGE_FP32_MIN_NUMEL = 8 * 1024 * 1024
_IS_16BIT = (torch.float16, torch.bfloat16)


def exp2(A):
    logger.debug("GEMS_KUNLUNXIN EXP2")
    return exp2_func(A)


def exp2_(A):
    logger.debug("GEMS_KUNLUNXIN EXP2_")
    if (
        A.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and A.is_contiguous()
        and not A.is_conj()
        and not A.is_neg()
    ):
        numel = A.numel()
        if A.dtype in _IS_16BIT:
            if _SDNN_AVAILABLE and numel >= _SDNN_MIN_NUMEL:
                out = _special_exp2_sdnn(A, numel, out=A)
                if out is not None:
                    return out
            return exp2_inplace_func(A, out0=A)
        if numel >= _LARGE_FP32_MIN_NUMEL:
            return exp2_inplace_large_fp32_func(A, out0=A)
        return exp2_inplace_func(A, out0=A)
    return exp2_func(A, out0=A)
