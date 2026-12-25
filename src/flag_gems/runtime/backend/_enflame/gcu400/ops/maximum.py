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

from flag_gems.ops.maximum import maximum_backward
from flag_gems.runtime import device

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_PERSIST_MIN_N = 2**16
_PERSIST_MAX_N_F32 = 2**28
_BLOCK = 65536
_BLOCK_F32 = 32768
_GRID_CAP = 48
_INT32_SAFE_LIMIT = 0x7FFFFFFF


@triton.jit
def _maximum_persist_kernel(X, Y, OUT, N, BLOCK: tl.constexpr, UPCAST: tl.constexpr):
    # Grid-stride persistent flat kernel (L600, 48 SIPs): tile_size 65536 @
    # num_warps=2 reaches ~3.0 TB/s on 2-byte streams vs ~2.1-2.6 TB/s for the
    # generated bptr/GSL wrapper (bench core, kernel-mode do_bench median).
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    step = num * BLOCK
    for base in range(pid * BLOCK, N, step):
        off = base + tl.arange(0, BLOCK)
        m = off < N
        x = tl.load(X + off, mask=m, other=0)
        y = tl.load(Y + off, mask=m, other=0)
        if UPCAST:
            x = x.to(tl.float32)
            y = y.to(tl.float32)
        r = tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)
        tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)

    # ATen's maximum propagates NaN (maximum(nan, v) == nan); tl.maximum's
    # default PropagateNan.NONE returns the non-NaN operand instead.
    return tl.maximum(X, Y, propagate_nan=tl.PropagateNan.ALL)


class MaximumFunction(torch.autograd.Function):
    """Autograd wrapper for ``torch.maximum`` on GCU400.

    The backend kernels have no autograd formula, so an input that requires
    grad is routed through this Function: ``forward`` runs the backend
    implementation and ``backward`` the shared ``maximum_backward`` kernels
    (which also reduce the broadcast operands and restore their dtype).
    """

    @staticmethod
    def forward(ctx, X, Y):
        ctx.save_for_backward(X, Y)
        return _maximum_forward(X, Y)

    @staticmethod
    def backward(ctx, grad_output):
        X, Y = ctx.saved_tensors
        return maximum_backward(grad_output, X, Y, ctx.needs_input_grad)


def maximum(X, Y):
    logger.debug("GEMS_ENFLAME_GCU400 MAXIMUM")
    if X.device != Y.device:
        # ATen treats a 0-d CPU operand as a wrapped scalar (result dtype from
        # the device operand) and rejects a non-scalar CPU operand.  The
        # generic op implements both; this backend's kernels cannot take a
        # CPU pointer.
        from flag_gems.ops.maximum import maximum as _generic_maximum

        return _generic_maximum(X, Y)
    if (
        torch.is_grad_enabled()
        and (X.requires_grad or Y.requires_grad)
        and X.is_floating_point()
        and Y.is_floating_point()
    ):
        return MaximumFunction.apply(X, Y)
    return _maximum_forward(X, Y)


def _maximum_forward(X, Y):
    assert X.device.type == device and Y.device.type == device
    # Fast path: same-shape contiguous float inputs. fp32 n >= 2**28 stays on
    # the generated wrapper (measured even-or-better there, interleaved A/B),
    # everything below the threshold dispatches to the persistent flat kernel.
    if (
        X.dtype == Y.dtype
        and X.dtype in _FLOAT_DTYPES
        and X.shape == Y.shape
        and X.is_contiguous()
        and Y.is_contiguous()
    ):
        n = X.numel()
        if (
            n >= _PERSIST_MIN_N
            and n <= _INT32_SAFE_LIMIT - _BLOCK
            and not (X.dtype == torch.float32 and n >= _PERSIST_MAX_N_F32)
        ):
            block = _BLOCK_F32 if X.dtype == torch.float32 else _BLOCK
            out = torch.empty_like(X)
            grid = (min(_GRID_CAP, triton.cdiv(n, block)),)
            _maximum_persist_kernel[grid](
                X,
                Y,
                out,
                n,
                BLOCK=block,
                UPCAST=X.dtype == torch.bfloat16,
                num_warps=2,
            )
            return out
    return maximum_kernel(X, Y)
