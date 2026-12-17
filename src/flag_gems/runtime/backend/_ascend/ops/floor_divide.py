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

"""Floor division on Ascend vector cores."""

from dataclasses import replace
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.div import floor_divide as _generic_floor_divide
from flag_gems.ops.div import floor_divide_ as _generic_floor_divide_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.kernel_utils import PreparedLaunch


@triton.jit
def _sub_mul(x, q, y):
    # Vector-core FMA can round the product before subtraction. Split the
    # FP32 significands so the low bits survive near integer quotients.
    qh = (q.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    yh = (y.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    ql = q - qh
    yl = y - yh
    return x - qh * yh - qh * yl - ql * yh - ql * yl


@triton.jit
def _float_remainder(x, y):
    # CANN fmod lowers to an unsupported linalg.map on 910B/910C. Reduce twice
    # to account for quotients that cannot represent every integer in FP32.
    q = x / y
    r = _sub_mul(x, tl.where(q >= 0, tl.floor(q), tl.ceil(q)), y)
    correction = r / y
    whole = tl.where(correction >= 0, tl.floor(correction), tl.ceil(correction))
    r = _sub_mul(r, whole, y)
    step = tl.where(x >= 0, tl.abs(y), -tl.abs(y))
    r = tl.where((r != 0) & ((r < 0) != (x < 0)), r + step, r)
    r = tl.where(tl.abs(r) >= tl.abs(y), r - step, r)
    return tl.where(tl.abs(y) == float("inf"), x, r)


@triton.jit
def _float_floor_divide(a, b):
    rem = _float_remainder(a, b)
    numerator = a - rem
    q = numerator / b
    # Correct vector division before applying ATen's floor-division rounding.
    corrected = q + _sub_mul(numerator, q, b) / b
    q = tl.where((q != 0) & (tl.abs(q) < float("inf")), corrected, q)
    opposite = (a < 0) ^ (b < 0)
    q = tl.where((rem != 0) & opposite, q - 1.0, q)
    result = tl.floor(q)
    result = tl.where(q - result > 0.5, result + 1.0, result)
    division = a / b
    result = tl.where(q == 0, division * 0.0, result)
    overflow = (tl.abs(division) == float("inf")) & (tl.abs(a) < float("inf"))
    return tl.where((b == 0) | overflow, division, result)


@triton.jit
def _int_floor_divide(x, y):
    # The vector divider may round an int32 quotient near an integer.
    # Recover the low bits from the integer residual before rounding down.
    a = x.to(tl.int32)
    b = y.to(tl.int32)
    q = a // b
    q += (a - q * b) // b
    r = a - q * b
    return tl.where((r != 0) & ((r < 0) ^ (b < 0)), q - 1, q)


# The flat tile overflows the 910C unified buffer for this kernel.
_CONFIG = replace(get_codegen_config(), prefer_1d_tile=False)


@triton.jit
def _divide(x, y):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floor_divide(x, y)
    else:
        return _float_floor_divide(x.to(tl.float32), y.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=_CONFIG)
@triton.jit
def _floor_divide_tensor(x, y):
    return _divide(x, y)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_CONFIG,
)
@triton.jit
def _floor_divide_scalar(x, y):
    # Splat without arithmetic to preserve infinities and signed zeros.
    return _divide(x, tl.where(x == x, y, y))


@pointwise_dynamic(
    is_tensor=[False, True],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_CONFIG,
)
@triton.jit
def _scalar_floor_divide(x, y):
    return _divide(tl.where(y == y, x, x), y)


@triton.jit
def _dense_float_floor(x, y):
    # Keep floor(q) when the quotient is more than two FP32 rounding
    # errors from either integer boundary. Recompute the whole tile for
    # ambiguous quotients, including zeros, infinities and NaNs.
    q = x / y
    result = tl.floor(q)
    margin = tl.abs(q) * 2.384185791015625e-7
    interior = tl.abs((q - result) - 0.5) < 0.5 - margin
    if tl.max((~interior).to(tl.int32), 0):
        result = _float_floor_divide(x, y)
    return result


@triton.jit
def _dense_kernel(A, B, Out, N, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            x = tl.load(A + offsets)
            y = tl.load(B + offsets)
        else:
            x = tl.load(A + offsets, offsets < N, 1)
            y = tl.load(B + offsets, offsets < N, 2)
        if x.dtype == tl.float32:
            result = _dense_float_floor(x, y)
        else:
            result = _int_floor_divide(x, y)
        if EVEN:
            tl.store(Out + offsets, result)
        else:
            tl.store(Out + offsets, result, offsets < N)


@lru_cache(maxsize=64)
def _dense_launch(device, dtype, n):
    # Device and dtype specialize the cached kernel. Pass fresh pointers
    # at each launch and keep enough tiles to occupy the vector cores.
    cores = _CONFIG.max_grid_size[0]
    block = 2048 if n >= 1024 * cores else 512
    grid = min(cores, triton.cdiv(n, block))
    return PreparedLaunch(_dense_kernel, grid, (block, n % block == 0))


def _dense_eligible(x, y):
    return (
        x.dtype == y.dtype
        and x.dtype in (torch.float32, torch.int32)
        and x.device == y.device
        and x.device.type == "npu"
        and x.shape == y.shape
        and x.is_contiguous()
        and y.is_contiguous()
        and not x.is_neg()
        and not y.is_neg()
        # Keep tile offsets in int32 and reuse only aligned specializations.
        and 0 < x.numel() < 2**31 - 2048
        and not ((x.data_ptr() | y.data_ptr()) & 15)
    )


_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32)


def _supported_scalar(value):
    return isinstance(value, float) or (
        isinstance(value, int) and -(2**31) <= value < 2**31
    )


def _kernel(a, b):
    if isinstance(a, torch.Tensor) and a.dtype in _DTYPES:
        if isinstance(b, torch.Tensor) and b.dtype in _DTYPES:
            return _floor_divide_tensor
        if _supported_scalar(b):
            return _floor_divide_scalar
    elif isinstance(b, torch.Tensor) and b.dtype in _DTYPES and _supported_scalar(a):
        return _scalar_floor_divide
    return None


def floor_divide(A, B):
    kernel = _kernel(A, B)
    if kernel is None:
        return _generic_floor_divide(A, B)
    if kernel is _floor_divide_tensor and _dense_eligible(A, B):
        out = torch.empty_like(A)
        n = A.numel()
        device = A.device
        launch = _dense_launch(device, A.dtype, n)
        if torch_device_fn.current_device() == device.index:
            launch(A, B, out, n)
        else:
            with torch_device_fn.device(device):
                launch(A, B, out, n)
        return out
    return kernel(A, B)


def floor_divide_(A, B):
    kernel = _kernel(A, B)
    if kernel is None:
        return _generic_floor_divide_(A, B)
    return kernel(A, B, out0=A)
