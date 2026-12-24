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

from flag_gems.ops.max_unpool2d import max_unpool2d_kernel as _forward_kernel
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def max_unpool2d(pooled: torch.Tensor, indices: torch.Tensor, output_size: list):
    logger.debug("GEMS_KUNLUNXIN MAX_UNPOOL2D")
    if torch.is_grad_enabled() and pooled.requires_grad:
        return MaxUnpool2dFunction.apply(pooled, indices, output_size)
    if indices.shape != pooled.shape:
        raise RuntimeError(
            "max_unpool2d expects indices and pooled input to have the same shape"
        )
    if pooled.ndim == 3:
        return max_unpool2d(
            pooled.unsqueeze(0), indices.unsqueeze(0), output_size
        ).squeeze(0)

    pooled = pooled.contiguous()
    indices = indices.contiguous()

    n, c, pooled_h, pooled_w = pooled.shape
    out_h, out_w = output_size[0], output_size[1]

    output = torch.zeros((n, c, out_h, out_w), device=pooled.device, dtype=pooled.dtype)

    if output.numel() == 0:
        return output

    grid = lambda meta: (
        n * c,
        triton.cdiv(pooled_h, meta["BLOCK_H"]) * triton.cdiv(pooled_w, meta["BLOCK_W"]),
    )

    _forward_kernel[grid](
        pooled,
        indices,
        output,
        pooled.stride(0),
        pooled.stride(1),
        pooled.stride(2),
        pooled.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        n,
        c,
        pooled_h,
        pooled_w,
        out_h,
        out_w,
    )
    return output


@libentry()
@triton.jit
def _max_unpool2d_backward_flat_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    out_plane,
    pooled_plane,
    total_out,
    numel,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    POW2: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Flat gather over the (n, c) planes with adaptive block sizing.

    One program covers BLOCK consecutive elements of the flattened pooled
    tensor; the source plane is decoded with a shift (power-of-two pooled
    plane) or an integer division. The gathered address is clamped inside
    the grad_output allocation instead of relying on a compound memory mask,
    which this backend does not honour reliably, and the range check is
    applied as a register select.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offsets < numel
        flat_idx = tl.load(indices_ptr + offsets, mask=mask, other=-1)
    else:
        flat_idx = tl.load(indices_ptr + offsets)
    if POW2:
        plane = offsets >> SHIFT
    else:
        plane = offsets // pooled_plane
    if NEED_MASK:
        in_range = mask & (flat_idx >= 0) & (flat_idx < out_plane)
    else:
        in_range = (flat_idx >= 0) & (flat_idx < out_plane)
    idx = flat_idx.to(tl.int32)
    src = plane * out_plane + idx
    src_safe = tl.minimum(tl.maximum(src, 0), total_out - 1)
    values = tl.load(grad_output_ptr + src_safe)
    values = tl.where(in_range, values, 0.0)
    if NEED_MASK:
        tl.store(grad_input_ptr + offsets, values, mask=mask)
    else:
        tl.store(grad_input_ptr + offsets, values)


_BACKWARD_GEOM_CACHE = {}


def _backward_geometry(grad_shape, indices_shape, indices_dtype):
    out_plane = grad_shape[-2] * grad_shape[-1]
    pooled_plane = indices_shape[-2] * indices_shape[-1]
    numel = indices_shape[0] * indices_shape[1] * pooled_plane
    total_out = grad_shape[0] * grad_shape[1] * out_plane
    fast = (
        indices_dtype is torch.int64
        and len(grad_shape) == 4
        and len(indices_shape) == 4
        and total_out > 0
        and total_out + 8 * out_plane < 2**31
        and numel < 2**31
    )
    if numel <= 8192:
        grid = max(1, min(8, (numel + 255) // 256))
        block = max(256, 1 << max(0, (numel + grid - 1) // grid - 1).bit_length())
    else:
        block = min(8192, max(2048, 1 << max(0, (numel + 7) // 8 - 1).bit_length()))
        grid = (numel + block - 1) // block
    pow2 = pooled_plane > 0 and (pooled_plane & (pooled_plane - 1)) == 0
    shift = pooled_plane.bit_length() - 1
    return (
        grid,
        block,
        (numel % block) != 0,
        pow2,
        shift,
        out_plane,
        pooled_plane,
        total_out,
        numel,
        fast,
    )


def _max_unpool2d_backward_impl(grad_output, indices, pooled_shape):
    """Gather the incoming gradient with the forward max-pool indices."""
    unbatched = len(pooled_shape) == 3
    grad4d = grad_output.unsqueeze(0) if unbatched else grad_output
    indices4d = indices.unsqueeze(0) if unbatched else indices
    if not grad4d.is_contiguous():
        grad4d = grad4d.contiguous()
    if not indices4d.is_contiguous():
        indices4d = indices4d.contiguous()
    grad_input4d = torch.empty_like(indices4d, dtype=grad4d.dtype)

    key = (grad4d.shape, indices4d.shape, indices4d.dtype)
    geo = _BACKWARD_GEOM_CACHE.get(key)
    if geo is None:
        geo = _backward_geometry(grad4d.shape, indices4d.shape, indices4d.dtype)
        if len(_BACKWARD_GEOM_CACHE) >= 128:
            _BACKWARD_GEOM_CACHE.clear()
        _BACKWARD_GEOM_CACHE[key] = geo
    (
        grid,
        block,
        need_mask,
        pow2,
        shift,
        out_plane,
        pooled_plane,
        total_out,
        numel,
        fast,
    ) = geo

    if total_out == 0:
        # Empty grad_output: the masked gather returns zeros, but launching
        # with a zero-sized source buffer can still trip the device.
        grad_input4d.zero_()
        return grad_input4d.squeeze(0) if unbatched else grad_input4d

    if numel:
        if fast:
            _max_unpool2d_backward_flat_kernel[(grid,)](
                grad4d,
                indices4d,
                grad_input4d,
                out_plane,
                pooled_plane,
                total_out,
                numel,
                BLOCK=block,
                NEED_MASK=need_mask,
                POW2=pow2,
                SHIFT=shift,
                num_warps=4,
                buffer_size_limit=2048,
            )
        else:
            # Fallback for layouts outside the flat fast path (non-int64
            # indices, oversized tensors, zero-spatial output): per-plane
            # gather.
            if indices4d.dtype != torch.int64:
                indices4d = indices4d.to(torch.int64)
            if pooled_plane != 0:
                per_plane_grid = (
                    grad4d.shape[0] * grad4d.shape[1],
                    (pooled_plane + 255) // 256,
                )
                _max_unpool2d_backward_per_plane_kernel[per_plane_grid](
                    grad4d,
                    indices4d,
                    grad_input4d,
                    out_plane,
                    pooled_plane,
                    BLOCK=256,
                    num_warps=4,
                )
    return grad_input4d.squeeze(0) if unbatched else grad_input4d


@libentry()
@triton.jit
def _max_unpool2d_backward_per_plane_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    out_plane,
    pooled_plane,
    BLOCK: tl.constexpr,
):
    plane = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < pooled_plane
    in_base = plane.to(tl.int64) * pooled_plane
    out_base = plane.to(tl.int64) * out_plane
    flat_idx = tl.load(indices_ptr + in_base + offs, mask=mask, other=-1)
    valid = mask & (flat_idx >= 0) & (flat_idx < out_plane)
    vals = tl.load(grad_output_ptr + out_base + flat_idx, mask=valid, other=0.0)
    tl.store(grad_input_ptr + in_base + offs, vals, mask=mask)


class MaxUnpool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pooled, indices, output_size):
        output = max_unpool2d(pooled, indices, output_size)
        ctx.save_for_backward(indices)
        ctx.input_shape = pooled.shape
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        grad_pooled = None
        if ctx.needs_input_grad[0]:
            grad_pooled = _max_unpool2d_backward_impl(
                grad_output, indices, ctx.input_shape
            )
        return grad_pooled, None, None


def max_unpool2d_backward(grad_output, self, indices, output_size=None):
    logger.debug("GEMS_KUNLUNXIN MAX_UNPOOL2D_BACKWARD")
    if grad_output.dim() not in (3, 4):
        raise ValueError(
            "max_unpool2d_backward expects a 3D (C, H, W) or 4D (N, C, H, W) "
            f"grad_output, got {grad_output.dim()}D"
        )

    unbatched = grad_output.dim() == 3
    grad4d = grad_output.unsqueeze(0) if unbatched else grad_output
    self4d = self.unsqueeze(0) if self.dim() == 3 else self
    indices4d = indices.unsqueeze(0) if indices.dim() == 3 else indices

    if indices4d.shape != self4d.shape:
        raise ValueError(
            "max_unpool2d_backward expects indices to have the same shape as the "
            f"pooled input, got indices {tuple(indices4d.shape)} and self "
            f"{tuple(self4d.shape)}"
        )
    n, c = self4d.shape[0], self4d.shape[1]
    if grad4d.shape[0] != n or grad4d.shape[1] != c:
        raise ValueError(
            "max_unpool2d_backward expects grad_output and self to agree on the "
            f"(N, C) dimensions, got grad_output {tuple(grad4d.shape)} and self "
            f"{tuple(self4d.shape)}"
        )

    if output_size is not None:
        out_h, out_w = output_size
        if (out_h, out_w) != tuple(grad4d.shape[-2:]):
            raise ValueError(
                "max_unpool2d_backward expects output_size to match the unpooled "
                f"spatial size, got output_size {(out_h, out_w)} and grad_output "
                f"{tuple(grad4d.shape[-2:])}"
            )

    return _max_unpool2d_backward_impl(grad_output, indices, tuple(self.shape))
