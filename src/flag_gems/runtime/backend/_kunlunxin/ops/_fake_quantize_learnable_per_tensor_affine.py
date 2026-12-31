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

"""Kunlunxin (XPU) implementation of
``_fake_quantize_learnable_per_tensor_affine``.

The generic kernel rounds with ``libdevice.nearbyint(x * inv)``, which fails to
compile on XPU with ``triton_xpu.unpack reached lowering without a bufPtr``
(ConvertTritonXPUToLLVM).  This override keeps the generic semantics and uses
the extern-free floor-based round-half-even already used by the other fake
quantize kernels on this backend (``fake_quantize_per_tensor_affine`` and
``fused_moving_avg_obs_fake_quant``).

The product is pre-clamped to the translated quant window ``[qmin - zp,
qmax - zp]`` before rounding.  Rounding is monotone and both bounds are
integers, so pre-clamping is exact, and the min/max also keeps the backend
from contracting the multiply into the following subtraction (an FMA would
round the product only once and flip exact half-way ties).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# out = (clamp(rint(x / scale) + zero_point, qmin, qmax) - zero_point) * scale
#
# * scale / zero_point are single-element device tensors read inside the
#   kernel, so there is no host synchronisation per call.
# * rint is round-to-nearest, ties-to-even, exactly like std::nearbyint in the
#   aten reference.
# * The hot loop walks whole tiles only, so it carries no bounds mask; a single
#   partial tail tile is handled once by program 0.
# * The tile is capped at 131072 elements on XPU.  The generic heuristic can
#   raise it to 262144 once the grid exceeds 256 programs, which is untested on
#   this backend; larger tensors are finished by a bounded grid-stride loop.
# * All arithmetic happens in fp32; the result is stored back in the input
#   dtype.

_BLOCK_MAX = 131072
_MAX_GRID_X = 65535


@triton.jit
def _round_half_even(x):
    """Round to nearest, ties to even, without a libdevice extern call.

    XPU lowers extern roundings into a vector-layout value whose use in a
    ``tl.minimum``/``tl.maximum`` chain emits a ``triton_xpu.unpack`` that
    cannot be legalized ("reached lowering without a bufPtr").  Rounding
    through ``floor`` is exact for every finite float (values at or above
    2**23 are already integers) and reproduces round-half-to-even; the
    non-finite inputs are passed through because this backend's ``floor``
    saturates them to 2**31.
    """
    f = tl.floor(x)
    frac = x - f
    up = frac > 0.5
    tie_odd = (frac == 0.5) & ((f * 0.5) != tl.floor(f * 0.5))
    r = tl.where(up | tie_odd, f + 1.0, f)
    r = tl.where(tl.abs(x) == float("inf"), x, r)
    return tl.where(x != x, x, r)


def _pick_block(n):
    block = 1 << max(10, (n - 1).bit_length())
    return min(block, _BLOCK_MAX)


def _pick_warps(block, nblocks):
    if block <= 16384:
        return 2
    if block <= 32768:
        return 4
    if nblocks <= 2:
        return 8
    if nblocks <= 4:
        return 4
    return 2


@triton.jit
def _fake_quantize_learnable_per_tensor_affine_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    zp_ptr,
    n_elements,
    qmin_val,
    qmax_val,
    BLOCK: tl.constexpr,
    PERSIST: tl.constexpr,
):
    pid = tl.program_id(0)

    s = tl.load(scale_ptr).to(tl.float32)
    # aten rounds the zero point to nearest-even, then clamps it.
    zpf = _round_half_even(tl.load(zp_ptr).to(tl.float32))
    zpf = tl.minimum(tl.maximum(zpf, qmin_val), qmax_val)
    # aten computes x * (1.0f / scale) with a correctly-rounded reciprocal;
    # the plain Triton '/' is approximate and flips values near a .5 tie.
    inv = tl.math.div_rn(1.0, s)
    lo = qmin_val - zpf
    hi = qmax_val - zpf

    offs = tl.arange(0, BLOCK)
    n_full = n_elements // BLOCK
    # grid is min(ceil(n/BLOCK), PERSIST), so PERSIST is the exact program stride
    for tile in range(pid, n_full, PERSIST):
        offsets = tile * BLOCK + offs
        x = tl.load(x_ptr + offsets).to(tl.float32)
        q = _round_half_even(tl.minimum(tl.maximum(x * inv, lo), hi))
        q = q + zpf
        q = tl.minimum(tl.maximum(q, qmin_val), qmax_val)
        y = (q - zpf) * s
        tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty))

    if (pid == 0) & (n_full * BLOCK != n_elements):
        offsets = n_full * BLOCK + offs
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        q = _round_half_even(tl.minimum(tl.maximum(x * inv, lo), hi))
        q = q + zpf
        q = tl.minimum(tl.maximum(q, qmin_val), qmax_val)
        y = (q - zpf) * s
        tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=mask)


def _fake_quantize_learnable_per_tensor_affine(
    self, scale, zero_point, quant_min, quant_max, grad_factor=1.0
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_LEARNABLE_PER_TENSOR_AFFINE")

    x = self
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out

    if not isinstance(scale, torch.Tensor):
        scale = torch.as_tensor([float(scale)], dtype=torch.float32, device=x.device)
    if not isinstance(zero_point, torch.Tensor):
        zero_point = torch.as_tensor(
            [float(zero_point)], dtype=torch.float32, device=x.device
        )
    qmin = (
        int(quant_min)
        if not isinstance(quant_min, torch.Tensor)
        else int(quant_min.item())
    )
    qmax = (
        int(quant_max)
        if not isinstance(quant_max, torch.Tensor)
        else int(quant_max.item())
    )

    block = _pick_block(n)
    nblocks = (n + block - 1) // block
    grid = min(nblocks, _MAX_GRID_X)
    with torch_device_fn.device(x.device):
        _fake_quantize_learnable_per_tensor_affine_kernel[(grid,)](
            x,
            out,
            scale,
            zero_point,
            n,
            float(qmin),
            float(qmax),
            BLOCK=block,
            PERSIST=grid,
            num_warps=_pick_warps(block, grid),
        )
    return out
