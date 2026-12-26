# Copyright 2026, The FlagOS Contributors.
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

from flag_gems.ops.quantize_per_channel import _QRANGE, _validate_qparams
from flag_gems.ops.quantize_per_channel import quantize_per_channel as _generic_channel
from flag_gems.ops.quantize_per_tensor import _int_view
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _quantize_checked(
    X,
    S,
    Z,
    SD,
    ZL,
    STATUS,
    OUT,
    N,
    CHANNELS: tl.constexpr,
    LOW: tl.constexpr,
    HIGH: tl.constexpr,
    PARAM_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    # The metadata and the output operate on the original qparams
    # independently. Their writes target separate allocations.
    if pid == 0:
        col = tl.arange(0, PARAM_BLOCK)
        valid = col < CHANNELS
        param_scale = tl.load(S + col, valid, other=1.0)
        z = tl.load(Z + col, valid, other=0).to(tl.int64)
        code = tl.where(z < LOW, 2, tl.where(z > HIGH, 1, 0))
        tl.store(STATUS, tl.max(code, 0))
        tl.store(SD + col, param_scale.to(tl.float64), valid)
        tl.store(ZL + col, z, valid)
    else:
        i = (pid - 1) * TILE + tl.arange(0, TILE)
        x = tl.load(X + i, i < N, other=0)
        channel = i % CHANNELS
        scale = tl.load(S + channel).to(tl.float32)
        zp = tl.load(Z + channel).to(tl.float32)
        q = tl_extra_shim.nearbyint(x * tl.math.div_rn(1.0, scale)) + zp
        tl.store(OUT + i, tl.clamp(q, LOW, HIGH).to(OUT.dtype.element_ty), i < N)


def quantize_per_channel(input, scales, zero_points, axis, dtype):
    if (
        axis != input.ndim - 1
        or input.ndim == 0
        or not input.is_contiguous()
        or not scales.is_contiguous()
        or not zero_points.is_contiguous()
        or scales.dtype not in (torch.float32, torch.float64)
        or zero_points.dtype not in (torch.int32, torch.int64)
        or not 1 <= scales.numel() <= 8192
        or not 0 < input.numel() < 2**31
    ):
        return _generic_channel(input, scales, zero_points, axis, dtype)
    logger.debug("GEMS_HYGON QUANTIZE_PER_CHANNEL")
    _validate_qparams(input, scales, zero_points, axis, dtype)
    _, lo, hi = _QRANGE[dtype]
    c = scales.numel()
    device = input.device
    scale64 = torch.empty(c, device=device, dtype=torch.float64)
    zero64 = torch.empty(c, device=device, dtype=torch.int64)
    flag = torch.empty((), device=device, dtype=torch.int32)
    with torch_device_fn.device(device):
        result = torch._empty_per_channel_affine_quantized(
            input.shape,
            scales=scale64,
            zero_points=zero64,
            axis=axis,
            dtype=dtype,
            device=device,
        )
        tile = 1024
        _quantize_checked[(triton.cdiv(input.numel(), tile) + 1,)](
            input,
            scales,
            zero_points,
            scale64,
            zero64,
            flag,
            _int_view(result),
            input.numel(),
            c,
            lo,
            hi,
            triton.next_power_of_2(c),
            tile,
            num_warps=4,
        )
        # All int32 zero points fit qint32. Avoid a host synchronization
        # when the source dtype already proves the requested bounds.
        status = (
            0
            if dtype == torch.qint32 and zero_points.dtype == torch.int32
            else flag.item()
        )
        if status:
            reason = "below lower" if status == 2 else "above upper"
            raise RuntimeError(
                f"quantize_tensor_per_channel_affine_cudazero_point is {reason} bound."
            )
    return result
