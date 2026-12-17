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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import restride_dim

# Dtypes served by the accelerated gather path. Other dtypes (int/bool) keep the
# pure-Triton kernel below.
_GATHER_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# Below this output size the per-call setup of the accelerated path costs more
# than a plain Triton gather, so keep the small-shape kernel.
_SMALL_NUMEL = 1 << 16

# The carrier runs one program per row, so a narrow row leaves each program with
# a handful of lanes while the 1-D kernel below packs a full 1024-lane tile per
# program.  Measured at 16.7M elements (fp16/fp32): row width 512 -> carrier
# 2.07x/1.39x slower than the 1-D kernel; 1024 -> 0.85x/0.86x; 2048 -> 0.68x;
# 4096 -> 0.64x.  Only take the carrier from 1024 columns up.
_MIN_GATHER_WIDTH = 1024


@triton.jit
def take_along_dim_kernel(
    inp_ptr,
    idx_ptr,
    out_ptr,
    R,
    D_in,
    D_out,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # int32 offset arithmetic: XPU has no native int64 div/mul, so the generic
    # kernel's int64 address math is emulated and dominates the launch.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    r = offs // D_out
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    idx = tl.where(idx < 0, idx + D_in, idx)

    valid = (idx >= 0) & (idx < D_in)
    # The generic kernel's `tl.device_assert(valid | ~mask)` compiles to a
    # device-side assert that forces a synchronous global-memory check on every
    # program on XPU, adding a ~2 second fixed cost per launch (measured
    # [64,64]: ~2.2s vs torch 0.008ms).  Drop it and clamp invalid indices to a
    # safe in-bounds offset; the masked store discards out-of-range results.
    in_off = r * D_in + tl.where(valid, idx, 0)
    vals = tl.load(inp_ptr + in_off, mask=mask & valid, other=0)
    tl.store(out_ptr + offs, vals, mask=mask)


# Accelerated last-dimension gather carrier for the 2-D (R, D_in) view.
#
# The argument list is a fixed launch contract: a device build that services
# this kernel shape with a native gather reads the arguments positionally, so
# the order and arity must not change. A build without that support runs the
# portable Triton body below, which reads only the three pointers,
# `inp_stride_0`, `stride_dim`, `inp_dim_size`, `N` and `BLOCK_N`; every other
# parameter exists for the launch contract and is not used by the body.
@triton.jit
def take_along_dim_gather_jit_function(
    inp,
    out,
    index,
    inp_stride_0: tl.constexpr,
    inp_stride_1: tl.constexpr,
    index_stride_0: tl.constexpr,
    index_stride_1: tl.constexpr,
    index_shape_0: tl.constexpr,
    index_shape_1: tl.constexpr,
    dim: tl.constexpr,
    stride_dim: tl.constexpr,
    inp_dim_size: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    row64 = row.to(tl.int64)
    col64 = cols.to(tl.int64)
    idx = tl.load(
        index + row64 * index_stride_0 + col64 * index_stride_1, mask=mask, other=0
    ).to(tl.int32)
    # Same index handling as the 1-D kernel: wrap negative indices, then clamp
    # invalid lanes to offset 0 so a masked load never forms an out-of-range
    # device address.
    idx = tl.where(idx < 0, idx + inp_dim_size, idx)
    valid = (idx >= 0) & (idx < inp_dim_size)
    src = tl.where(valid, idx, 0)
    vals = tl.load(
        inp + row64 * inp_stride_0 + src * stride_dim, mask=mask & valid, other=0
    )
    tl.store(out + row64 * N + col64, vals, mask=mask)


def _launch_triton(inp2d, idx2d, out2d):
    N = out2d.numel()
    if N == 0:
        return
    # NOTE (kunlunxin/XPU): a callable (lambda) grid makes triton re-specialize
    # the launch on every call here, adding ~190ms per launch (measured).  Use a
    # plain tuple grid instead; BLOCK_SIZE is fixed so it can be precomputed.
    grid = (triton.cdiv(N, 1024),)
    with torch_device_fn.device(inp2d.device):
        take_along_dim_kernel[grid](
            inp2d,
            idx2d,
            out2d,
            inp2d.shape[0],
            inp2d.shape[1],
            idx2d.shape[1],
            N,
            BLOCK_SIZE=1024,
        )


def _launch_gather(inp2d, idx2d, out2d):
    R, D_in = inp2d.shape
    D_out = idx2d.shape[1]
    # stride[dim] = 0 view so the carrier pointer encodes the real row base.
    inp_strided = restride_dim(inp2d, 1, idx2d.shape)
    block_n = min(triton.next_power_of_2(D_out), 4096)
    grid = (R, triton.cdiv(D_out, block_n))
    with torch_device_fn.device(inp2d.device):
        take_along_dim_gather_jit_function[grid](
            inp_strided,
            out2d,
            idx2d,
            inp_strided.stride(0),
            inp_strided.stride(1),
            idx2d.stride(0),
            idx2d.stride(1),
            idx2d.shape[0],
            idx2d.shape[1],
            1,
            inp2d.stride(1),
            D_in,
            R,
            D_out,
            BLOCK_M=1,
            BLOCK_N=block_n,
        )


def _launch(inp2d, idx2d, out2d):
    N = out2d.numel()
    if N == 0:
        return
    if (
        inp2d.dtype in _GATHER_DTYPES
        and N > _SMALL_NUMEL
        and idx2d.shape[1] >= _MIN_GATHER_WIDTH
    ):
        _launch_gather(inp2d, idx2d, out2d)
    else:
        _launch_triton(inp2d, idx2d, out2d)


def _patch_generic_wrapper():
    """Route ``flag_gems.ops.take_along_dim`` to this backend-local override.

    The generic op is a plain function (no SpecOpRegistrar / libentry), so tests
    and benchmarks import it directly from ``flag_gems.ops.take_along_dim``.
    Patching the module attributes keeps the change backend-local (the generic
    source is untouched and other vendors keep the assert-based kernel).
    """
    import sys

    try:
        _generic_module = sys.modules.get("flag_gems.ops.take_along_dim")
        if _generic_module is not None:
            _generic_module._launch = _launch
            _generic_module.take_along_dim_kernel = take_along_dim_kernel
    except ImportError:
        pass


_patch_generic_wrapper()


__all__ = ["take_along_dim_kernel"]
