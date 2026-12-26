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

from flag_gems import runtime
from flag_gems.ops.clone import _is_fake_or_meta
from flag_gems.ops.neg import _negative_value
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@triton.jit
def _negate_component(x):
    if x.dtype == tl.float32:
        # Complex64 copies flip the sign even for NaNs, unlike real CUDA neg.
        bits = x.to(tl.uint32, bitcast=True) ^ 0x80000000
        return bits.to(tl.float32, bitcast=True)
    return _negative_value(x)


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def _resolve_complex_parts(real, imag, negate_real, negate_imag):
    if negate_real:
        real = _negate_component(real)
    if negate_imag:
        imag = _negate_component(imag)
    return real, imag


def _materialize_complex(x):
    out = torch.empty_like(x, memory_format=torch.preserve_format)
    if x.numel() == 0 or _is_fake_or_meta(x):
        return out

    # Neither x.conj() nor x.clone() is safe here: their registered kernels
    # can call the resolvers again. Read the physical components directly.
    parts = torch.view_as_real(out)
    strides = tuple(2 * s for s in x.stride())
    real = StridedBuffer(x, strides=strides, dtype=parts.dtype)
    imag = StridedBuffer(x, strides=strides, dtype=parts.dtype, offset=1)
    # Both bits negate the imaginary component, so together they cancel.
    neg = x.is_neg()
    kernel = _resolve_complex_parts.instantiate(x.ndim)
    kernel(real, imag, neg, neg != x.is_conj(), out0=parts[..., 0], out1=parts[..., 1])
    return out


class _ResolveComplex(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _materialize_complex(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Resolving a bit changes storage, not the logical value.
        return grad_output


def _resolve_complex(x):
    if x.device.type != runtime.device.name and not x.is_meta:
        return x.to(runtime.device.name)
    if torch.is_grad_enabled() and x.requires_grad:
        return _ResolveComplex.apply(x)
    return _materialize_complex(x)


def resolve_conj(A: torch.Tensor):
    logger.debug("GEMS RESOLVE_CONJ")
    if not A.is_conj():
        return A
    return _resolve_complex(A)
