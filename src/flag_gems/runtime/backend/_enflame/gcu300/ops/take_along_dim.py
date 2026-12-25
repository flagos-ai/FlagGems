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

"""GCU300 specialization of ``take_along_dim``.

The generic kernel widens the flat output offset to int64 and then loads the
index tensor as int64, so both the lane-varying offset and the gathered index
value are 64-bit.  This target miscompiles lane-varying int64 arithmetic once a
program covers 256 or more lanes, and with ``BLOCK_SIZE = 1024`` every launch is
in that regime: half of the output came from the wrong input row.

The index tensor is narrowed to int32 on the host (a whole-tensor ``.to`` cast,
which this backend performs correctly) and the kernel keeps both the offset and
the index value 32-bit.  Index values larger than int32 cannot address a tensor
this backend can allocate anyway, so they are reported as out-of-range, which is
what the generic kernel's own bounds check would do.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)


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
    # int32 flat offset: see the module docstring.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Decompose the flat output offset into (row, col) over the (R, D_out) grid.
    r = offs // D_out

    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    # take_along_dim does not wrap negative indices, but wrapping here is a
    # harmless no-op for the valid (already non-negative) case and keeps the
    # kernel address math well defined.
    idx = tl.where(idx < 0, idx + D_in, idx)

    valid = (idx >= 0) & (idx < D_in)
    tl.device_assert(valid | (~mask), "take_along_dim(): index out of range")

    in_off = r * D_in + idx
    vals = tl.load(inp_ptr + in_off, mask=mask & valid, other=0)
    tl.store(out_ptr + offs, vals, mask=mask)


def _narrow_indices(idx2d):
    """Bring the index tensor to int32, rejecting values int32 cannot hold.

    A valid index is bounded by the corresponding input dimension, which is far
    below ``2**31`` for any tensor this backend can allocate, so an index
    outside the int32 range is out of range for every input and is reported the
    way the kernel's own check reports it.
    """
    if idx2d.dtype != torch.int64:
        return idx2d
    if idx2d.numel() != 0:
        lo = int(idx2d.min().item())
        hi = int(idx2d.max().item())
        if lo < _INT32_MIN or hi > _INT32_MAX:
            raise IndexError("take_along_dim(): index out of range")
    return idx2d.to(torch.int32)


def _launch(inp2d, idx2d, out2d):
    R, D_in = inp2d.shape
    _, D_out = idx2d.shape
    N = out2d.numel()
    if N == 0:
        return
    idx2d = _narrow_indices(idx2d)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)  # noqa: E731
    with torch_device_fn.device(inp2d.device):
        take_along_dim_kernel[grid](
            inp2d, idx2d, out2d, R, D_in, D_out, N, BLOCK_SIZE=1024
        )


def _prepare(input, indices, dim):
    """Reduce take_along_dim to a 2D (R, D) gather.

    Returns (inp2d, idx2d, out_shape, restore) where ``restore`` maps the flat
    (R, D_out) output back to the final tensor layout.
    """
    if dim is None:
        # Flatten the input; the result has the shape of ``indices``.
        inp2d = input.reshape(1, -1).contiguous()
        idx2d = indices.reshape(1, -1).contiguous()
        # dim=None flattens both operands; the result is 1-D.
        out_shape = (indices.numel(),)

        def restore_flat(out2d):
            return out2d.reshape(out_shape)

        return inp2d, idx2d, out_shape, restore_flat

    if input.ndim != indices.ndim:
        raise RuntimeError(
            "take_along_dim: input and indices should have the same "
            f"number of dimensions, but got {input.ndim} dimensions for input, "
            f"and {indices.ndim} dimensions for indices"
        )

    dim = dim % input.ndim

    # Broadcast every non-``dim`` axis; the ``dim`` axis keeps each tensor's own
    # size (input provides the value space, indices the output extent).
    batch_shape = []
    for d in range(input.ndim):
        if d == dim:
            batch_shape.append(1)
        else:
            batch_shape.append(max(input.shape[d], indices.shape[d]))

    inp_shape = list(batch_shape)
    inp_shape[dim] = input.shape[dim]
    idx_shape = list(batch_shape)
    idx_shape[dim] = indices.shape[dim]

    inp_b = torch.broadcast_to(input, inp_shape)
    idx_b = torch.broadcast_to(indices, idx_shape)

    # Move ``dim`` to the last axis and collapse the batch dims into rows.
    inp_p = inp_b.movedim(dim, -1).contiguous()
    idx_p = idx_b.movedim(dim, -1).contiguous()

    D_in = input.shape[dim]
    D_out = indices.shape[dim]
    inp2d = inp_p.reshape(-1, D_in)
    idx2d = idx_p.reshape(-1, D_out)

    # Final output shape: broadcasted batch dims with the ``dim`` axis == D_out.
    out_shape = list(batch_shape)
    out_shape[dim] = D_out
    out_shape = tuple(out_shape)
    permuted_shape = tuple(idx_p.shape)

    def restore_nd(out2d):
        return out2d.reshape(permuted_shape).movedim(-1, dim).contiguous()

    return inp2d, idx2d, out_shape, restore_nd


def take_along_dim(input, indices, dim=None):
    logger.debug("GEMS_ENFLAME_GCU300 TAKE_ALONG_DIM")
    if input.device != indices.device:
        raise RuntimeError("input and indices must be on the same device")
    inp2d, idx2d, out_shape, restore = _prepare(input, indices, dim)
    out2d = torch.empty(idx2d.shape, device=input.device, dtype=input.dtype)
    _launch(inp2d, idx2d, out2d)
    return restore(out2d)


def take_along_dim_out(input, indices, dim=None, *, out):
    logger.debug("GEMS_ENFLAME_GCU300 TAKE_ALONG_DIM_OUT")
    if not (input.device == indices.device == out.device):
        raise RuntimeError("input, indices and out must be on the same device")
    if out.dtype != input.dtype:
        raise RuntimeError(f"out must have dtype {input.dtype}, but got {out.dtype}")
    inp2d, idx2d, out_shape, restore = _prepare(input, indices, dim)
    out2d = torch.empty(idx2d.shape, device=input.device, dtype=input.dtype)
    _launch(inp2d, idx2d, out2d)
    result = restore(out2d)
    if tuple(out.shape) != tuple(result.shape):
        out.resize_(result.shape)
    out.copy_(result)
    return out
