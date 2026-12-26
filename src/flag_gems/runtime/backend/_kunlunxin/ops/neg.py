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

from flag_gems.ops.neg import _needs_graph_op, _neg_graph

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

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
def neg_func(x):
    return -x


@triton.jit
def _neg_bf16_kernel(src, dst, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(src + idx, mask=idx < n, other=0)
    tl.store(dst + idx, (bits ^ -32768).to(tl.int16), mask=idx < n)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def _neg_bf16_func(x):
    # Strided bf16 view: bit-flip the sign through fp32 instead of staging with
    # contiguous(), which on a transposed bf16 tensor routes through the TLE
    # transpose copy path.
    bits = x.to(tl.float32).to(tl.int32, bitcast=True)
    bits = bits ^ -2147483648
    return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)


def _neg_forward(inp, inplace=False):
    if inp.dtype == torch.bfloat16:
        # Work on stored bits so signed zero and NaN payloads match native neg.
        if not inp.is_contiguous():
            return _neg_bf16_func(inp, out0=inp) if inplace else _neg_bf16_func(inp)
        src = inp
        out = src if inplace else torch.empty_like(src)
        n = src.numel()
        if n:
            with torch.cuda.device(inp.device):
                _neg_bf16_kernel[(triton.cdiv(n, 512),)](
                    src.view(torch.int16), out.view(torch.int16), n, BLOCK=512
                )
        return inp if inplace else out
    if inplace:
        return neg_func(inp, out0=inp)
    return neg_func(inp)


class _Neg(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        return _neg_forward(inp)

    @staticmethod
    def backward(ctx, grad):
        return neg(grad)


def neg(A):
    if _needs_graph_op(A):
        return _neg_graph(A)
    logger.debug("GEMS_KUNLUNXIN NEG")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Neg.apply(A)
    return _neg_forward(A)


def _neg_inplace_cuda(inp):
    logger.debug("GEMS_KUNLUNXIN NEG_")
    return _neg_forward(inp, inplace=True)


if not hasattr(torch, "_kunlunxin_neg_inplace_lib"):
    _NEG_INPLACE_LIB = torch.library.Library("flag_gems", "FRAGMENT")
    _NEG_INPLACE_LIB.impl("_neg_inplace_graph_v1", _neg_inplace_cuda, "CUDA")
    torch._kunlunxin_neg_inplace_lib = _NEG_INPLACE_LIB


def neg_(A):
    # Call the graph custom op unconditionally: Dynamo traces this wrapper
    # directly, and a Python branch on torch.compiler.is_compiling() before an
    # in-place alias custom op drops its autograd edge on the compiled path.
    # The CUDA implementation above keeps the vendor fast path.
    return torch.ops.flag_gems._neg_inplace_graph_v1.default(A)
