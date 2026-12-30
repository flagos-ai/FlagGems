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
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.kernel_utils import strided_offset
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

_BLOCK = 1024


@triton.jit
def _negate_component(x):
    if x.dtype == tl.float32:
        # Complex64 copies flip the sign even for NaNs, unlike real CUDA neg.
        bits = x.to(tl.uint32, bitcast=True) ^ 0x80000000
        return bits.to(tl.float32, bitcast=True)
    return _negative_value(x)


@triton.jit
def _resolve_complex_kernel(
    src,
    dst,
    n,
    SHAPE: tl.constexpr,
    SRC_STRIDES: tl.constexpr,
    DST_STRIDES: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Work on interleaved words, not two rank-N, stride-2 pointwise outputs.
    # Ascend can miscompile the latter even for a contiguous complex matrix.
    lane = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        i = tile.to(tl.int64) * BLOCK + lane
        if len(SHAPE) == 0:
            src_i = i
            dst_i = i
        else:
            src_i = strided_offset(i, SHAPE, SRC_STRIDES)
            dst_i = strided_offset(i, SHAPE, DST_STRIDES)
        value = tl.load(src + src_i, mask=i < n)
        flipped = _negate_component(value)
        if CONJ:
            # Conjugation alone flips odd words; with neg it flips even ones.
            flipped = tl.where((lane & 1) == (0 if NEG else 1), flipped, value)
        tl.store(dst + dst_i, flipped, mask=i < n)


def _materialize_complex(x):
    out = torch.empty_like(x, memory_format=torch.preserve_format)
    if x.numel() == 0 or _is_fake_or_meta(x):
        return out

    # Reading x's physical storage avoids re-entering registered conj or clone.
    dst = torch.view_as_real(out)
    src = StridedBuffer(x, dtype=dst.dtype)
    # preserve_format gives us a dense output. Matching layouts (including
    # transposes) can be copied in storage order without decoding coordinates.
    if x.stride() == out.stride():
        shape = src_strides = dst_strides = ()
    else:
        shape = tuple(dst.shape)
        src_strides = tuple(2 * s for s in x.stride()) + (1,)
        dst_strides = dst.stride()
    n = dst.numel()
    grid = (min(triton.cdiv(n, _BLOCK), get_codegen_config().max_grid_size[0]),)
    with torch_device_fn.device(x.device):
        _resolve_complex_kernel[grid](
            src,
            dst,
            n,
            shape,
            src_strides,
            dst_strides,
            x.is_neg(),
            x.is_conj(),
            _BLOCK,
        )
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
