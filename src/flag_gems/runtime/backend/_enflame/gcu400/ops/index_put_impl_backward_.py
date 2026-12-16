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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Backward of ``_index_put_impl_`` (derivatives.yaml:886-899):
#   grad_self   = accumulate ? grad : grad.index_put(indices, zeros_like(values), False)
#   grad_values = grad.index(indices)
# i.e. with the indices preprocessed into broadcast-aligned tensor form, the
# covered subspace is the first ``n`` dims of ``grad`` and each covered
# sub-block (one flat position of the ``shp[:n]`` grid) is either written with
# zeros (indexed) or copied verbatim (not indexed).  Duplicate indices are
# idempotent for the zero-write, so no atomics are needed; ``grad_values``
# gathers independently (ATen does not scatter-accumulate duplicates here).
#
# The pinned Torch build exposes no ``aten::_index_put_impl_backward_`` schema,
# so this is exposed as an explicit ``flag_gems.index_put_impl_backward_``
# entry point plus an ``IndexPutImplBackwardFunction`` bridge on the FlagGems
# forward ops.

# The kernels take up to _MAX_NIDX index pointers; larger index lists fall
# back to the ATen formula.
_MAX_NIDX = 4

# A 1D grid dimension is capped at 2**31-1 programs on CUDA; the block count
# for the inner (slice) dimension must additionally respect int32 offsets in
# a few launch paths, so keep the blocks-per-grid mapping in int64 arithmetic.
_BLOCK_Q = 4
_BLOCK_C = 512
_BLOCK_I = 8
_MAX_INNER_BLOCK = 1024
_MAX_GRID_Y = 255


@libentry()
@triton.jit
def _mark_kernel(
    idx0,
    idx1,
    idx2,
    idx3,
    flag_ptr,
    idx_len,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    N_IDX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < idx_len
    i0 = tl.load(idx0 + offs, mask=m, other=0).to(tl.int64)
    i0 = tl.where(i0 < 0, i0 + d0, i0)
    s = i0 * s0
    if N_IDX >= 2:
        i1 = tl.load(idx1 + offs, mask=m, other=0).to(tl.int64)
        i1 = tl.where(i1 < 0, i1 + d1, i1)
        s += i1 * s1
    if N_IDX >= 3:
        i2 = tl.load(idx2 + offs, mask=m, other=0).to(tl.int64)
        i2 = tl.where(i2 < 0, i2 + d2, i2)
        s += i2 * s2
    if N_IDX >= 4:
        i3 = tl.load(idx3 + offs, mask=m, other=0).to(tl.int64)
        i3 = tl.where(i3 < 0, i3 + d3, i3)
        s += i3 * s3
    tl.store(flag_ptr + s, 1, mask=m)


@libentry()
@triton.jit
def _copy_zero_kernel(
    src_ptr,
    dst_ptr,
    flag_ptr,
    sub,
    inner,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_q = tl.program_id(axis=0)
    q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mq = q < sub
    f = tl.load(flag_ptr + q, mask=mq, other=1)
    num_c = (inner + BLOCK_C - 1) // BLOCK_C
    # grid.y is hardware-capped at 255, so sweep column blocks with a strided loop.
    for c_blk in tl.range(tl.program_id(axis=1), num_c, tl.num_programs(axis=1)):
        c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = c < inner
        m2 = mq[:, None] & mc[None, :]
        offs = q[:, None].to(tl.int64) * inner + c[None, :]
        # Indexed sub-blocks are masked out of the load (other=0.0), so they are
        # written as zeros; unindexed sub-blocks are copied verbatim.  One pass
        # replaces the reference's clone + index_put(zeros) pair.
        vals = tl.load(src_ptr + offs, mask=m2 & (f[:, None] == 0), other=0.0)
        tl.store(dst_ptr + offs, vals, mask=m2)


@libentry()
@triton.jit
def _gather_kernel(
    src_ptr,
    dst_ptr,
    idx0,
    idx1,
    idx2,
    idx3,
    idx_len,
    inner,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    N_IDX: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_i = tl.program_id(axis=0)
    i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mi = i < idx_len
    g0 = tl.load(idx0 + i, mask=mi, other=0).to(tl.int64)
    g0 = tl.where(g0 < 0, g0 + d0, g0)
    src = g0 * s0
    if N_IDX >= 2:
        g1 = tl.load(idx1 + i, mask=mi, other=0).to(tl.int64)
        g1 = tl.where(g1 < 0, g1 + d1, g1)
        src += g1 * s1
    if N_IDX >= 3:
        g2 = tl.load(idx2 + i, mask=mi, other=0).to(tl.int64)
        g2 = tl.where(g2 < 0, g2 + d2, g2)
        src += g2 * s2
    if N_IDX >= 4:
        g3 = tl.load(idx3 + i, mask=mi, other=0).to(tl.int64)
        g3 = tl.where(g3 < 0, g3 + d3, g3)
        src += g3 * s3
    num_c = (inner + BLOCK_C - 1) // BLOCK_C
    # grid.y is hardware-capped at 255, so sweep column blocks with a strided loop.
    for c_blk in tl.range(tl.program_id(axis=1), num_c, tl.num_programs(axis=1)):
        c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        m2 = mi[:, None] & (c[None, :] < inner)
        vals = tl.load(src_ptr + src[:, None] + c[None, :], mask=m2)
        dst_off = i[:, None].to(tl.int64) * inner + c[None, :]
        tl.store(dst_ptr + dst_off, vals, mask=m2)


def _prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r


def _at_large_nidx(grad, idxs, accumulate):
    """Fallback for index lists wider than the kernel specialization."""
    if accumulate:
        return grad
    zeros = torch.zeros(
        (idxs[0].numel(),) + tuple(grad.shape[len(idxs) :]),
        dtype=grad.dtype,
        device=grad.device,
    )
    return torch.ops.aten.index_put(grad, idxs, zeros, False)  # allow-torch-compute


def index_put_impl_backward_(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    indices,
    values: torch.Tensor,
    accumulate: bool = False,
    unsafe: bool = False,
):
    """Input gradients of ``_index_put_impl_``.

    Args:
        grad_output: Gradient w.r.t. the ``index_put`` output, same shape as
            ``self``.
        self: Forward operand (unused by the formula; kept for signature
            parity with the ATen autograd node).
        indices: Index list matching the forward op: tensor elements (int or
            bool) possibly with ``None`` slots, as accepted by
            ``aten::index_put``.
        values: Forward ``values`` operand.
        accumulate: Forward ``accumulate`` flag.  ``True`` forwards
            ``grad_output`` unchanged for ``grad_self``.
        unsafe: Forward bounds-check hint; backward semantics are identical,
            so the parameter is accepted and ignored.

    Returns:
        ``(grad_self, grad_values)`` where ``grad_self`` has the shape of
        ``self`` and ``grad_values`` has the shape of ``values``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_PUT_IMPL_BACKWARD_")

    indices = list(indices)
    grad_output = grad_output.contiguous()

    # Step 1: normalize indices exactly like the forward wrapper: bool masks
    # expand to nonzero tuples, ``None`` slots pad trailing dims.
    processed = []
    for idx in indices:
        if idx is None:
            processed.append(None)
        elif idx.dtype in (torch.bool, torch.int8):
            processed.extend(idx.nonzero(as_tuple=True))
        elif torch.is_tensor(idx):
            processed.append(idx.to(grad_output.device))
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )
    if len(processed) < grad_output.ndim:
        processed.extend([None] * (grad_output.ndim - len(processed)))
    tensor_pos = [i for i, x in enumerate(processed) if x is not None]
    if not tensor_pos:
        # No tensor index at all: the forward is an identity copy.
        grad_values = values.reshape(())
        return grad_output, grad_values.expand(values.shape)

    tensor_indices = [processed[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)  # allow-torch-compute
        tensor_indices = list(broadcasted)

    n = len(tensor_indices)
    if n > _MAX_NIDX:
        grad_self = _at_large_nidx(grad_output, tensor_indices, accumulate)
        grad_values = (
            grad_output[tuple(tensor_indices)]
            if n > 1
            else grad_output[tensor_indices[0]]
        )
        return grad_self, grad_values

    shp = grad_output.shape
    inner = _prod(shp[n:]) if n < len(shp) else 1
    sub = _prod(shp[:n])
    idx_len = tensor_indices[0].numel()

    # grad_values = grad_output[tuple(indices)]
    # ATen's ``grad.index(indices)`` returns the broadcast index shape plus
    # the un-indexed trailing dims; the kernel works on the flat idx view.
    grad_values = torch.empty(
        tuple(tensor_indices[0].shape) + tuple(shp[n:]),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    if idx_len > 0 and inner > 0:
        gstrides = [grad_output.stride(d) for d in range(n)]
        s_args = [gstrides[d] if d < n else 0 for d in range(_MAX_NIDX)]
        idxs = [
            tensor_indices[d] if d < n else tensor_indices[0] for d in range(_MAX_NIDX)
        ]
        dims = [shp[d] if d < n else 1 for d in range(_MAX_NIDX)]
        block_c = min(triton.next_power_of_2(max(inner, 1)), _MAX_INNER_BLOCK)
        block_i = max(1, min(4096 // block_c, 64))
        with torch_device_fn.device(grad_output.device):
            _gather_kernel[
                (
                    triton.cdiv(idx_len, block_i),
                    min(triton.cdiv(inner, block_c), _MAX_GRID_Y),
                )
            ](
                grad_output,
                grad_values,
                idxs[0],
                idxs[1],
                idxs[2],
                idxs[3],
                idx_len,
                inner,
                s_args[0],
                s_args[1],
                s_args[2],
                s_args[3],
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                N_IDX=n,
                BLOCK_I=block_i,
                BLOCK_C=block_c,
                num_warps=4,
            )

    # grad_self
    if accumulate:
        grad_self = grad_output
        return grad_self.contiguous(), grad_values

    grad_self = torch.empty_like(grad_output)
    if sub == 0 or inner == 0 or idx_len == 0:
        # Nothing is indexed: the whole gradient copies through.
        grad_self.copy_(grad_output)
        return grad_self, grad_values

    flags = torch.zeros(sub, dtype=torch.int32, device=grad_output.device)
    sub_strides = [0] * n
    acc = 1
    for d in range(n - 1, -1, -1):
        sub_strides[d] = acc
        acc *= shp[d]
    s_args = [sub_strides[d] if d < n else 0 for d in range(_MAX_NIDX)]
    idxs = [tensor_indices[d] if d < n else tensor_indices[0] for d in range(_MAX_NIDX)]
    block_c = min(triton.next_power_of_2(max(inner, 1)), _MAX_INNER_BLOCK)
    block_q = max(1, min(4096 // block_c, 64))
    with torch_device_fn.device(grad_output.device):
        dims = [shp[d] if d < n else 1 for d in range(_MAX_NIDX)]
        _mark_kernel[(triton.cdiv(idx_len, 1024),)](
            idxs[0],
            idxs[1],
            idxs[2],
            idxs[3],
            flags,
            idx_len,
            s_args[0],
            s_args[1],
            s_args[2],
            s_args[3],
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            N_IDX=n,
            BLOCK=1024,
            num_warps=4,
        )
        _copy_zero_kernel[
            (
                triton.cdiv(sub, block_q),
                min(triton.cdiv(inner, block_c), _MAX_GRID_Y),
            )
        ](
            grad_output,
            grad_self,
            flags,
            sub,
            inner,
            BLOCK_Q=block_q,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return grad_self, grad_values


def _sum_to_shape(grad, shape):
    """Reduce ``grad`` to ``shape`` by summing the broadcast dimensions."""
    shape = tuple(shape)
    if tuple(grad.shape) == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad.reshape(shape)


class IndexPutImplBackwardFunction(torch.autograd.Function):
    """Autograd bridge for ``index_put`` / ``index_put_``.

    This Torch build has no standalone ``aten::_index_put_impl_backward_``
    schema, so the input gradients are produced by the FlagGems kernel above
    instead of the native formula.  Only the differentiable forward path is
    routed through this bridge.

    The forward reuses the exact index/values normalization of ``index_put_``
    (bool-mask expansion, ``None`` padding, leading-``None`` transpose and
    values reorder), so the kernel sees tensor indices only in the leading
    dims.  The permutation is kept on ``ctx`` and inverted for both gradients
    in ``backward``.
    """

    @staticmethod
    def forward(ctx, inp, indices, values, accumulate):
        from .index_put import _index_put_func, _prepare_index_put

        inp_view, tensors, values_k, unique_writer, perm_order, values_inv_perm = (
            _prepare_index_put(inp, indices, values)
        )
        _index_put_func(inp_view, tensors, values_k, accumulate, unique_writer)
        ctx.accumulate = accumulate
        ctx.tensor_indices = tensors
        ctx.perm_order = perm_order
        ctx.values_inv_perm = values_inv_perm
        ctx.values_shape = tuple(values.shape)
        return inp

    @staticmethod
    def backward(ctx, grad_output):
        grad_self = grad_values = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            perm_order = ctx.perm_order
            if perm_order is not None:
                grad_view = grad_output.permute(perm_order).contiguous()
            else:
                grad_view = grad_output.contiguous()
            grad_self_view, grad_values = index_put_impl_backward_(
                grad_view, None, ctx.tensor_indices, None, ctx.accumulate
            )
            if perm_order is not None:
                inverse = [0] * len(perm_order)
                for i, position in enumerate(perm_order):
                    inverse[position] = i
                grad_self = grad_self_view.permute(inverse)
            else:
                grad_self = grad_self_view
            if ctx.values_inv_perm is not None:
                grad_values = grad_values.permute(ctx.values_inv_perm)
            grad_values = _sum_to_shape(grad_values, ctx.values_shape)
        if not ctx.needs_input_grad[2]:
            grad_values = None
        return grad_self, None, grad_values, None
