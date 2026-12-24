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

from flag_gems.ops.special_round import special_round as default_special_round
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

_BLOCK_MAX = 8192
_SMALL_N = 65536
# Small tensors use a fixed tile to avoid autotuner dispatch overhead.
_SMALL_BLOCK = 512

_CONFIGS = [
    triton.Config({"BLOCK": 512}, num_warps=4),
    triton.Config({"BLOCK": 1024}, num_warps=4),
    triton.Config({"BLOCK": 1024}, num_warps=8),
    triton.Config({"BLOCK": 2048}, num_warps=4),
    triton.Config({"BLOCK": 2048}, num_warps=8),
    triton.Config({"BLOCK": 4096}, num_warps=4),
    triton.Config({"BLOCK": 4096}, num_warps=8),
    triton.Config({"BLOCK": 8192}, num_warps=8),
]


# MODE: 0 = fp16/bf16/fp32, decimals == 0 (rint only)
#       1 = fp16/bf16/fp32, decimals != 0 (rint(x*S)*M)
#       2 = integer/bool identity copy
#       3 = fp64, decimals == 0
#       4 = fp64, decimals != 0
@triton.jit
def _round_kernel_impl(
    x_ptr,
    o_ptr,
    S,
    M,
    n_elements,
    MODE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offsets)
    else:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)

    if MODE == 5:
        y = x.to(tl.float32) * S
    elif MODE == 2:
        y = x
    elif MODE == 0:
        y = tl_extra_shim.rint(x.to(tl.float32))
    elif MODE == 1:
        y = tl_extra_shim.rint(x.to(tl.float32) * S) * M
    elif MODE == 3:
        y = tl_extra_shim.rint(x.to(tl.float64))
    else:
        y = tl_extra_shim.rint(x.to(tl.float64) * S) * M

    y = y.to(o_ptr.dtype.element_ty)
    if EVEN:
        tl.store(o_ptr + offsets, y)
    else:
        tl.store(o_ptr + offsets, y, mask=mask)


_round_kernel = libentry()(
    triton.autotune(configs=_CONFIGS, key=["n_elements", "MODE"])(_round_kernel_impl)
)


@libentry()
@triton.jit
def _round_strided_kernel(
    x_ptr,
    o_ptr,
    S,
    M,
    n_elements,
    sz0,
    sz1,
    sz2,
    sz3,
    sz4,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    os0,
    os1,
    os2,
    os3,
    os4,
    MODE: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    li = offsets.to(tl.int64)
    src = tl.zeros([BLOCK], dtype=tl.int64)
    dst = tl.zeros([BLOCK], dtype=tl.int64)
    rem = li
    # reversed dims: sizes/strides tuples are (last .. first), padded past NDIM
    sizes = (sz0, sz1, sz2, sz3, sz4)
    xs = (xs0, xs1, xs2, xs3, xs4)
    os = (os0, os1, os2, os3, os4)
    for k in tl.static_range(0, NDIM):
        idx = rem % sizes[k]
        rem = rem // sizes[k]
        src += idx * xs[k]
        dst += idx * os[k]

    x = tl.load(x_ptr + src, mask=mask)
    if MODE == 5:
        y = x.to(tl.float32) * S
    elif MODE == 2:
        y = x
    elif MODE == 0:
        y = tl_extra_shim.rint(x.to(tl.float32))
    elif MODE == 1:
        y = tl_extra_shim.rint(x.to(tl.float32) * S) * M
    elif MODE == 3:
        y = tl_extra_shim.rint(x.to(tl.float64))
    else:
        y = tl_extra_shim.rint(x.to(tl.float64) * S) * M
    tl.store(o_ptr + dst, y.to(o_ptr.dtype.element_ty), mask=mask)


def _specialized_special_round(self, *args, out=None, decimals=0):
    x = self
    if args:
        for a in args:
            if torch.is_tensor(a):
                out = a
            elif isinstance(a, int):
                decimals = a
    if out is None:
        out = torch.empty_like(x)

    n = x.numel()
    if n == 0:
        return out

    dtype = x.dtype
    if dtype.is_floating_point:
        if dtype == torch.float64:
            mode = 3 if decimals == 0 else 4
        else:
            mode = 0 if decimals == 0 else 1
    else:
        mode = 2

    if mode == 1 or mode == 4:
        scale = float(10.0**decimals)
        inv = float(10.0 ** (-decimals))
    else:
        scale = 1.0
        inv = 1.0

    if decimals != 0 and dtype in (torch.float16, torch.bfloat16):
        # MUSA materializes the scaled operand in the input dtype before rint.
        # A scratch tensor preserves that rounding across compiler optimizations.
        scaled = torch.empty_like(x)
        _launch_round(x, scaled, scale, 1.0, 5)
        return _launch_round(scaled, out, 1.0, inv, 1)
    return _launch_round(x, out, scale, inv, mode)


def _launch_round(x, out, scale, inv, mode):
    n = x.numel()
    if x.is_contiguous() and out.is_contiguous():
        if n <= _SMALL_N:
            # launch-bound: lean path, tensors used directly as base pointers
            block = _SMALL_BLOCK
            grid = ((n + block - 1) // block,)
            _round_kernel_impl[grid](
                x,
                out,
                scale,
                inv,
                n,
                MODE=mode,
                EVEN=(n % block == 0),
                BLOCK=block,
                num_warps=4,
            )
        else:
            grid = lambda meta: ((n + meta["BLOCK"] - 1) // meta["BLOCK"],)
            _round_kernel[grid](
                x,
                out,
                scale,
                inv,
                n,
                MODE=mode,
                EVEN=(n % _BLOCK_MAX) == 0,
            )
        return out

    block = 1024
    grid = ((n + block - 1) // block,)

    def _rev(vals, pad):
        vals = list(vals)[::-1]
        return vals + [pad] * (5 - len(vals))

    sizes = _rev(x.shape, 1)
    xs = _rev([x.stride(i) for i in range(x.dim())], 0)
    os = _rev([out.stride(i) for i in range(out.dim())], 0)
    _round_strided_kernel[grid](
        x,
        out,
        scale,
        inv,
        n,
        *sizes,
        *xs,
        *os,
        MODE=mode,
        NDIM=min(x.dim(), 5),
        BLOCK=block,
        num_warps=4,
    )
    return out


def special_round(A, *, decimals=0):
    logger.debug("GEMS_MTHREADS SPECIAL_ROUND")
    if (
        A.device.type != "musa"
        or A.dtype not in _SUPPORTED_DTYPES
        or A.numel() == 0
        or A.ndim > 5
    ):
        return default_special_round(A, decimals=decimals)
    with torch_device_fn.device(A.device):
        return _specialized_special_round(A, decimals=decimals)
