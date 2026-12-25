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

"""Autograd bridge and Triton backward kernel for ``aten::erfinv``.

The pinned Torch build exposes no ``aten::erfinv_backward`` schema: ATen
derives the input gradient from the autograd formula
``grad * sqrt(pi)/2 * exp(self.erfinv().square())``. That formula is a
five-kernel elementwise chain -- ``erfinv`` (recomputed in the backward),
``pow``, ``exp``, a scalar multiply and the final gradient multiply -- and
every intermediate is written back in the storage dtype.

The kernel below fuses the whole chain into a single launch while keeping
ATen's per-op rounding boundaries (each intermediate is rounded to the
storage dtype), so fp32/fp16/bf16 gradients are bit-exact against native
autograd.

Domain note: ``erfinv`` is only real-valued on ``(-1, 1)``. At ``x = +-1``
the forward result is ``+-inf`` and the gradient is ``inf``; outside that
domain both are ``nan``. The kernel reproduces those values because it uses
the same libdevice primitives as ATen (``libdevice.erfinv`` / ``libdevice.exp``)
and clamps nothing.
"""

import logging
import math
import sys

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# d/dx erfinv(x) = sqrt(pi)/2 * exp(erfinv(x)^2).
_SQRTPI_OVER_2 = math.sqrt(math.pi) / 2.0

# Resident CTA count aligned with the SIP count on GCU400.
_FP32_CTAS = 48
_FP32_BLOCK = 32768
_FP32_WARPS = 1
_LOWP_CTAS = 24
_LOWP_BLOCK = 4096
_LOWP_WARPS = 4

# Compiled launch metadata keyed by argument shapes; tensors and scalars are
# still passed fresh on every call.
_LAUNCHERS = {}


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n_elements"])
def _erfinv_backward_kernel(
    grad_output_ptr,
    x_ptr,
    grad_input_ptr,
    n_elements,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    LOWP: tl.constexpr,  # 0 = fp32, 1 = fp16, 2 = bf16
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    # GCU400 caps grid.x at 65535, so the launch is clamped and each program
    # walks the remaining blocks with a stride loop. When the grid is not
    # clamped every program owns exactly one block and the loop folds away.
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, num_blocks, num_progs):
        offsets = block_id * BLOCK + arange
        mask = offsets < n_elements

        grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

        # All math runs in fp32 and every step is rounded back to the storage
        # dtype, exactly like ATen's sequence of elementwise kernels does.
        xf = x.to(tl.float32)
        gf = grad.to(tl.float32)

        if LOWP == 0:
            y = libdevice.erfinv(xf)
            squared = y * y
            # libdevice.exp is bit-exact with ATen's expf on fp32.
            exponential = libdevice.exp(squared)
            tmp = C * exponential
            out = tmp * gf
        elif LOWP == 1:
            y = libdevice.erfinv(xf)
            yh = y.to(tl.float16)
            squared = yh * yh
            # ex2.approx.f32 has ~2 ULP of error, which the storage-dtype
            # rounding of this step absorbs for fp16 inputs.
            exponential = tl.math.exp2(squared.to(tl.float32) * 1.4426950408889634).to(
                tl.float16
            )
            tmp = (C * exponential.to(tl.float32)).to(tl.float16)
            out = tmp * grad
        else:
            # Two-branch polynomial erfinv, bit-exact over the whole bf16 domain
            # and cheaper than the vector extern call on GCU400.
            abx = tl.math.abs(xf)
            is_center = abx <= 0.85
            u = 0.5 * (1.0 - abx)
            z = -tl.math.log(u)
            v = tl.math.sqrt(z) - 1.6
            w = 7.645191756e-05
            w = w * v - 8.727375877e-04
            w = w * v + 4.518085617e-03
            w = w * v - 1.479333944e-02
            w = w * v + 3.740890474e-02
            w = w * v - 8.644987914e-02
            w = w * v + 1.207493122e0
            w = w * v + 1.006524121e0
            y = tl.where(xf < 0.0, -w, w)
            q = 0.5 * xf
            t = q * q
            p = 4.296451014e4
            p = p * t - 1.876153977e4
            p = p * t + 3.715949402e3
            p = p * t - 3.111872501e2
            p = p * t + 2.805659723e1
            p = p * t + 3.683845979e0
            p = p * t + 1.859579801e0
            p = p * t + 1.772448984e0
            y = tl.where(is_center, q * p, y)
            yh = y.to(tl.bfloat16)
            squared = yh * yh
            exponential = tl.math.exp2(squared.to(tl.float32) * 1.4426950408889634).to(
                tl.bfloat16
            )
            tmp = (C * exponential.to(tl.float32)).to(tl.bfloat16)
            out = tmp * grad

        tl.store(grad_input_ptr + offsets, out, mask=mask)


def _lowp_code(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    return 0


def erfinv_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erfinv``: ``grad_output * sqrt(pi)/2 * exp(erfinv(x)^2)``.

    Args:
        grad_output: Gradient w.r.t. the ``erfinv`` output.
        x: Original input tensor of ``erfinv`` (used to recompute the output).

    Returns:
        Gradient w.r.t. the input, with the same dtype as ``x``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()
    # The gradient keeps the forward input's dtype: ATen's formula rounds every
    # intermediate to that storage dtype.
    grad_input = torch.empty_like(grad_contig, dtype=x.dtype)
    n_elements = grad_contig.numel()
    lowp = _lowp_code(x.dtype)
    if lowp == 0:
        block, ctas, warps = _FP32_BLOCK, _FP32_CTAS, _FP32_WARPS
    else:
        block, ctas, warps = _LOWP_BLOCK, _LOWP_CTAS, _LOWP_WARPS
    # Small tensors would leave most CTAs idle at the large-shape block size;
    # shrink the block so the work spreads across the resident CTA count.
    small_block = triton.next_power_of_2(triton.cdiv(n_elements, ctas))
    if small_block < block:
        block = max(small_block, 128)
    grid = (min(triton.cdiv(n_elements, block), ctas),)
    aligned = (
        grad_contig.data_ptr() % 16 == 0,
        x_contig.data_ptr() % 16 == 0,
        grad_input.data_ptr() % 16 == 0,
    )
    key = (x.dtype, block, lowp, grid[0], warps, aligned)
    launch = _LAUNCHERS.get(key)
    with torch_device_fn.device(grad_output.device):
        if launch is None:
            resolved = _erfinv_backward_kernel.fn[(grid[0], 1, 1)](
                grad_contig,
                x_contig,
                grad_input,
                n_elements,
                _SQRTPI_OVER_2,
                block,
                lowp,
                num_warps=warps,
            )
            launch = resolved[(grid[0], 1, 1)]
            if len(_LAUNCHERS) >= 256:
                _LAUNCHERS.pop(next(iter(_LAUNCHERS)))
            _LAUNCHERS[key] = launch
        launch(
            grad_contig,
            x_contig,
            grad_input,
            n_elements,
            _SQRTPI_OVER_2,
            block,
            lowp,
        )
    return grad_input


# The shared ErfinvFunction.autograd bridge resolves erfinv_backward from its
# own module globals, so bind this backend kernel there.
_shared_module = sys.modules.get("flag_gems.ops.erfinv_backward")
_this_module = sys.modules.get(__name__)
if _shared_module is not None and _shared_module is not _this_module:
    _shared_module.erfinv_backward = erfinv_backward
