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
"""Kunlunxin gradient kernels for ``torch.dot``.

``dot`` returns a 0-dim tensor, so the two input gradients are a scalar times a
full vector::

    grad_self  = grad_output * other
    grad_other = grad_output * self

The generic kernel in ``flag_gems/ops/dot_backward.py`` fans a 16.7M-element
case out to 16384 tiny CTAs; on the 8-SM P800 partition that is latency bound
(~6 ms measured).  The kernels below are shaped for this backend instead:

* small vectors: a single flat tile, one or a few CTAs; the compiled launcher
  is cached so the Python autograd callback stays under the host window that
  the benchmark's event timing exposes for tiny shapes;
* large scalar grads: a 12-CTA grid-stride loop over 16-bit/32-bit
  wide unmasked tiles writes both gradients in one launch (a short masked tail
  kernel handles operands that are not a tile multiple);

Everything else (broadcast operands, unsupported dtypes/ranks, non-scalar
upstream gradients on large vectors) falls back to the generic implementation.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.ops.dot_backward import dot_backward as _generic_dot_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import libentry

logger = logging.getLogger(__name__)

# Above this many elements the large-vector kernels take over.  The 4096 element
# core case stays on the single-CTA path.
_LARGE_N = 1 << 20
# Flat-path tile for small vectors (also the tail fallback).
_TILE = 16384
# Unmasked dense-tile large kernel geometry (measured on P800, 12 CTAs).
_F16_TILE = 65536
_F32_TILE = 32768
_DENSE_CTAS = 12
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_RUNNER_CACHE = {}
_RUNNER_CACHE_LIMIT = 64


@libentry()
@triton.jit
def _dot_backward_flat_kernel(
    grad_ptr,
    self_ptr,
    other_ptr,
    grad_self_ptr,
    grad_other_ptr,
    n_elements,
    GRAD_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements

    if GRAD_SCALAR:
        grad = tl.load(grad_ptr)
        self_v = tl.load(self_ptr + offsets, mask=mask)
        other_v = tl.load(other_ptr + offsets, mask=mask)
    else:
        grad = tl.load(grad_ptr + offsets, mask=mask)
        self_v = tl.load(self_ptr + offsets, mask=mask)
        other_v = tl.load(other_ptr + offsets, mask=mask)

    tl.store(grad_self_ptr + offsets, grad * other_v, mask=mask)
    tl.store(grad_other_ptr + offsets, grad * self_v, mask=mask)


@triton.jit
def _round_bf16_bits(x):
    # The XPU float -> bf16 cast truncates in this kernel. Round to nearest
    # even before narrowing, and preserve NaN and the sign of negative zero.
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded).to(tl.int32)


@libentry()
@triton.jit
def _bf16_scalar_grad_kernel(G, X, Y, DX, DY, N, BLOCK: tl.constexpr):
    # KLX may canonicalize a signed zero on BF16 multiplication. Carry the
    # sign from the original storage bits for exact-zero scalar gradients.
    gb = tl.load(G).to(tl.int32)
    g = (gb << 16).to(tl.float32, bitcast=True)
    for start in tl.range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        x = tl.load(X + i, mask=i < N, other=0).to(tl.int32)
        y = tl.load(Y + i, mask=i < N, other=0).to(tl.int32)
        dx = _round_bf16_bits(g * (y << 16).to(tl.float32, bitcast=True))
        dy = _round_bf16_bits(g * (x << 16).to(tl.float32, bitcast=True))
        dx = tl.where(((dx & 32767) == 0), (gb ^ y) & 32768, dx)
        dy = tl.where(((dy & 32767) == 0), (gb ^ x) & 32768, dy)
        tl.store(DX + i, dx.to(tl.int16), mask=i < N)
        tl.store(DY + i, dy.to(tl.int16), mask=i < N)


@libentry()
@triton.jit
def _dot_backward_dense_kernel(
    grad_ptr,
    self_ptr,
    other_ptr,
    grad_self_ptr,
    grad_other_ptr,
    n_full,
    BLOCK: tl.constexpr,
):
    # Dense unmasked grid-stride tiles: both gradients in one launch.
    pid = tl.program_id(axis=0)
    n_programs = tl.num_programs(axis=0)
    grad = tl.load(grad_ptr)
    step = n_programs * BLOCK
    for start in tl.range(pid * BLOCK, n_full, step):
        offsets = start + tl.arange(0, BLOCK)
        self_v = tl.load(self_ptr + offsets)
        other_v = tl.load(other_ptr + offsets)
        tl.store(grad_self_ptr + offsets, grad * other_v)
        tl.store(grad_other_ptr + offsets, grad * self_v)


@libentry()
@triton.jit
def _dot_backward_loop_kernel(
    grad_ptr,
    self_ptr,
    other_ptr,
    grad_self_ptr,
    grad_other_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Non-scalar upstream gradient on large vectors: elementwise loop.
    pid = tl.program_id(axis=0)
    n_programs = tl.num_programs(axis=0)
    for start in tl.range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask)
        self_v = tl.load(self_ptr + offsets, mask=mask)
        other_v = tl.load(other_ptr + offsets, mask=mask)
        tl.store(grad_self_ptr + offsets, grad * other_v, mask=mask)
        tl.store(grad_other_ptr + offsets, grad * self_v, mask=mask)


def _launch_flat(
    grad_c,
    self_c,
    other_c,
    grad_self,
    grad_other,
    n_elements,
    grad_scalar,
    block,
    grid_x,
):
    device_index = self_c.device.index
    # All torch allocations are 16-byte aligned; any unaligned operand (e.g. a
    # contiguous slice with a non-zero offset) uses the regular LibEntry path so
    # a kernel compiled for the aligned specialization is never reused for it.
    aligned = (
        grad_c.data_ptr()
        | self_c.data_ptr()
        | other_c.data_ptr()
        | grad_self.data_ptr()
        | grad_other.data_ptr()
    ) & 15 == 0
    if aligned:
        key = (
            device_index,
            self_c.dtype,
            bool(grad_scalar),
            n_elements,
            block,
            grid_x,
        )
        with torch_device_fn.device(self_c.device):
            entry = _RUNNER_CACHE.get(key)
            if entry is None:
                try:
                    compiled = _dot_backward_flat_kernel.jit_function.warmup(
                        grad_c,
                        self_c,
                        other_c,
                        grad_self,
                        grad_other,
                        n_elements,
                        GRAD_SCALAR=bool(grad_scalar),
                        BLOCK=block,
                        num_warps=_NUM_WARPS,
                        grid=(grid_x, 1, 1),
                    )
                    entry = (
                        compiled.run,
                        compiled.function,
                        compiled.packed_metadata,
                        grid_x,
                    )
                except Exception:
                    entry = False
                if len(_RUNNER_CACHE) >= _RUNNER_CACHE_LIMIT:
                    _RUNNER_CACHE.clear()
                _RUNNER_CACHE[key] = entry
            if entry:
                run, fn, packed, gx = entry
                stream = driver.active.get_current_stream(device_index)
                run(
                    gx,
                    1,
                    1,
                    stream,
                    fn,
                    packed,
                    None,
                    None,
                    None,
                    grad_c,
                    self_c,
                    other_c,
                    grad_self,
                    grad_other,
                    n_elements,
                )
                return
    with torch_device_fn.device(self_c.device):
        _dot_backward_flat_kernel[(grid_x,)](
            grad_c,
            self_c,
            other_c,
            grad_self,
            grad_other,
            n_elements,
            GRAD_SCALAR=bool(grad_scalar),
            BLOCK=block,
            num_warps=_NUM_WARPS,
        )


def dot_backward(
    grad_output: torch.Tensor,
    self_: torch.Tensor,
    tensor: torch.Tensor,
):
    """Gradients of ``self_ . tensor`` (1-D dot product) on kunlunxin."""
    logger.debug("GEMS_KUNLUNXIN DOT_BACKWARD")
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError("dot_backward expects grad_output to be a torch.Tensor")
    if not isinstance(self_, torch.Tensor) or not isinstance(tensor, torch.Tensor):
        raise TypeError("dot_backward expects tensor self_ and tensor arguments")

    if (
        self_.dim() != 1
        or self_.shape != tensor.shape
        or self_.dtype != tensor.dtype
        or self_.dtype not in _SUPPORTED_DTYPES
        or grad_output.dtype != self_.dtype
        or not (grad_output.dim() == 0 or grad_output.shape == self_.shape)
    ):
        return _generic_dot_backward(grad_output, self_, tensor)

    self_c = self_ if self_.is_contiguous() else self_.contiguous()
    other_c = tensor if tensor.is_contiguous() else tensor.contiguous()
    grad_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()

    n_elements = self_c.numel()
    if n_elements == 0:
        return torch.empty_like(self_c), torch.empty_like(other_c)

    grad_scalar = grad_c.numel() == 1

    if grad_scalar and n_elements >= _LARGE_N:
        # Always read the scalar on device, including signed zero after alias writes.
        if self_c.dtype == torch.bfloat16:
            dx, dy = torch.empty_like(self_c), torch.empty_like(other_c)
            with torch_device_fn.device(self_c.device):
                _bf16_scalar_grad_kernel[(_DENSE_CTAS,)](
                    grad_c.reshape(1).view(torch.int16),
                    self_c.view(torch.int16),
                    other_c.view(torch.int16),
                    dx.view(torch.int16),
                    dy.view(torch.int16),
                    n_elements,
                    BLOCK=_TILE,
                    num_warps=4,
                )
            return dx, dy
        if self_c.dtype == torch.float16:
            tile = _F16_TILE
        else:
            tile = _F32_TILE
        n_full = (n_elements // tile) * tile
        grad_self = torch.empty_like(self_c)
        grad_other = torch.empty_like(other_c)
        with torch_device_fn.device(self_c.device):
            if n_full:
                _dot_backward_dense_kernel[(_DENSE_CTAS,)](
                    grad_c,
                    self_c,
                    other_c,
                    grad_self,
                    grad_other,
                    n_full,
                    BLOCK=tile,
                    num_warps=_NUM_WARPS,
                    buffer_size_limit=2048,
                )
        if n_full < n_elements:
            tail = n_elements - n_full
            block = min(_TILE, triton.next_power_of_2(tail))
            _launch_flat(
                grad_c,
                self_c[n_full:],
                other_c[n_full:],
                grad_self[n_full:],
                grad_other[n_full:],
                tail,
                True,
                block,
                triton.cdiv(tail, block),
            )
        return grad_self, grad_other

    grad_self = torch.empty_like(self_c)
    grad_other = torch.empty_like(other_c)

    if n_elements >= _LARGE_N:
        with torch_device_fn.device(self_c.device):
            _dot_backward_loop_kernel[(_DENSE_CTAS,)](
                grad_c,
                self_c,
                other_c,
                grad_self,
                grad_other,
                n_elements,
                BLOCK=_TILE,
                num_warps=_NUM_WARPS,
                buffer_size_limit=2048,
            )
        return grad_self, grad_other

    block = _TILE if n_elements > _TILE else triton.next_power_of_2(n_elements)
    grid_x = triton.cdiv(n_elements, block)
    _launch_flat(
        grad_c,
        self_c,
        other_c,
        grad_self,
        grad_other,
        n_elements,
        grad_scalar,
        block,
        grid_x,
    )
    return grad_self, grad_other
