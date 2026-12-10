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

"""Small layout and launch primitives shared by operator implementations."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    remaining = index.to(tl.int64)
    result = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        result += remaining % shape[axis] * strides[axis]
        remaining //= shape[axis]
    return result


@triton.jit
def _copy_kernel(
    source,
    destination,
    count,
    shape: tl.constexpr,
    strides: tl.constexpr,
    contiguous: tl.constexpr,
    zero: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    if zero:
        value = tl.full((block,), 0, destination.dtype.element_ty)
    else:
        offset = index if contiguous else strided_offset(index, shape, strides)
        value = tl.load(source + offset, index < count, other=0)
    tl.store(destination + index, value, index < count)


def copy_tensor(tensor, shape=None, zero=False, dtype=None):
    """Copy logical elements to independent dense storage, optionally reshaped.

    No input values are read for a zero fill. The tensor's data pointer already
    includes its storage offset; only its logical strides enter the kernel.
    """
    shape = tuple(tensor.shape) if shape is None else tuple(shape)
    if math.prod(shape) != tensor.numel():
        raise RuntimeError("incompatible gradient reshape")
    out = torch.empty(shape, dtype=dtype or tensor.dtype, device=tensor.device)
    if out.numel():
        with torch_device_fn.device(tensor.device):
            # A modest fixed tile keeps the common copy/fill primitive portable.
            _copy_kernel[(triton.cdiv(out.numel(), 256),)](
                tensor,
                out,
                out.numel(),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.is_contiguous(),
                zero,
                256,
            )
    return out


class PreparedLaunch:
    """Reuse compiled code through Triton's public, current-stream launcher.

    Constants/options belong to one prepared plan. Tensor arguments are supplied
    afresh on every call; this object never caches tensor values or pointers.
    The caller owns the device guard, just as for a normal Triton kernel call.
    """

    def __init__(self, kernel, grid, constants=(), options=()):
        grid = (grid,) if isinstance(grid, int) else tuple(grid)
        if not 1 <= len(grid) <= 3:
            raise ValueError("a Triton grid must have one to three dimensions")
        self.grid = grid + (1,) * (3 - len(grid))
        self.kernel = kernel
        self.constants = tuple(constants)
        self.options = {"num_warps": 4, **dict(options)}
        self.compiled = None

    def __call__(self, *arguments):
        if self.compiled is None:
            self.compiled = self.kernel[self.grid](
                *arguments, *self.constants, **self.options
            )
        else:
            self.compiled[self.grid](*arguments, *self.constants)
