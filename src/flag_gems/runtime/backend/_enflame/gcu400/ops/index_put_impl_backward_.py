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
import os

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.indexing_kernels import clone_strided

logger = logging.getLogger(__name__)

# Per-process cache of CompiledKernel handles; direct launch skips LibEntry per-call argument bucketing.
_KERNEL_LAUNCH_CACHE = {}
_KERNEL_LAUNCH_CACHE_PID = None
_LAUNCH_NW4 = {"num_warps": 4}
_LAUNCH_NW2 = {"num_warps": 2}
_LAUNCH_NW1 = {"num_warps": 1}
_LAUNCH_COPY = {"num_warps": 4, "num_stages": 1}
_LAUNCH_NO_OPTS = {}


def _cdiv(x, y):
    return (x + y - 1) // y


def _next_pow2(x):
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _launch_cached(
    entry, grid, rt_args, const_names, const_vals, launch_opts, key=None
):
    """Launch ``entry`` via a cached CompiledKernel; rt_args and const_vals follow signature order."""
    global _KERNEL_LAUNCH_CACHE_PID
    pid = os.getpid()
    if pid != _KERNEL_LAUNCH_CACHE_PID:
        _KERNEL_LAUNCH_CACHE.clear()
        _KERNEL_LAUNCH_CACHE_PID = pid
    entry_id = id(entry)
    entry_cache = _KERNEL_LAUNCH_CACHE.get(entry_id)
    if entry_cache is None:
        entry_cache = {}
        _KERNEL_LAUNCH_CACHE[entry_id] = entry_cache
    if key is None:
        parts = []
        for arg in rt_args:
            if isinstance(arg, torch.Tensor):
                parts.append((arg.dtype, (arg.data_ptr() & 15) == 0))
            else:
                parts.append(arg)
        key = tuple(parts)
    cache_key = (key, const_vals, grid, id(launch_opts))
    plan = entry_cache.get(cache_key)
    if plan is None:
        kw = dict(zip(const_names, const_vals))
        kw.update(launch_opts)
        res = entry.run(*rt_args, grid=grid, warmup=False, **kw)
        kernel = res[0] if isinstance(res, tuple) else res
        if len(grid) == 1:
            grid3 = (grid[0], 1, 1)
        elif len(grid) == 2:
            grid3 = (grid[0], grid[1], 1)
        else:
            grid3 = grid
        entry_cache[cache_key] = (
            kernel.run,
            kernel.function,
            kernel.packed_metadata,
            grid3,
            kernel,
        )
    else:
        launcher, function, packed_metadata, grid3, kernel = plan
        if triton.knobs.runtime.launch_enter_hook is None:
            stream = torch.gcu.current_stream(torch.gcu.current_device()).gcu_stream
            launcher(
                grid3[0],
                grid3[1],
                grid3[2],
                stream,
                function,
                packed_metadata,
                None,
                None,
                None,
                *rt_args,
                *const_vals,
            )
        else:
            kernel[grid3](*rt_args, *const_vals)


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
def _scatter_rows_kernel(
    values_ptr,
    out_ptr,
    idx_ptr,
    idx_len,
    sub,
    inner,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_y * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = rows < idx_len
    mc = cols < inner
    idx = tl.load(idx_ptr + rows, mask=mr, other=0)
    idx = tl.where(idx < 0, idx + sub, idx)
    idx = tl.where(idx >= 0, tl.minimum(idx, sub - 1), 0)
    m2 = mr[:, None] & mc[None, :]
    v = tl.load(
        values_ptr + rows[:, None].to(tl.int64) * inner + cols[None, :], mask=m2
    )
    tl.store(out_ptr + idx[:, None].to(tl.int64) * inner + cols[None, :], v, mask=m2)


@libentry()
@triton.jit
def _copy_zero_kernel(
    src_ptr,
    dst_ptr,
    flag_ptr,
    sub,
    inner,
    COPY_ONLY: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_q = tl.program_id(axis=0)
    q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mq = q < sub
    num_c = (inner + BLOCK_C - 1) // BLOCK_C
    # grid.y is hardware-capped at 255, so sweep column blocks with a strided loop.
    for c_blk in tl.range(tl.program_id(axis=1), num_c, tl.num_programs(axis=1)):
        c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = c < inner
        m2 = mq[:, None] & mc[None, :]
        offs = q[:, None].to(tl.int64) * inner + c[None, :]
        if COPY_ONLY:
            vals = tl.load(src_ptr + offs, mask=m2)
        else:
            # Indexed sub-blocks are masked out of the load (other=0.0), so they are
            # written as zeros; unindexed sub-blocks are copied verbatim.
            f = tl.load(flag_ptr + q, mask=mq, other=1)
            vals = tl.load(src_ptr + offs, mask=m2 & (f[:, None] == 0), other=0.0)
        tl.store(dst_ptr + offs, vals, mask=m2)


@libentry()
@triton.jit
def _gather_kernel(
    src_ptr,
    dst_ptr,
    zero_ptr,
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
    ZERO_SELF: tl.constexpr,
    I32_ADDR: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_i = tl.program_id(axis=0)
    i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mi = i < idx_len
    g0 = tl.load(idx0 + i, mask=mi, other=0).to(tl.int64)
    g0 = tl.where(g0 < 0, g0 + d0, g0)
    g0 = tl.where(g0 >= 0, tl.minimum(g0, d0 - 1), 0)
    if I32_ADDR:
        g0 = g0.to(tl.int32)
    src = g0 * s0
    if N_IDX >= 2:
        g1 = tl.load(idx1 + i, mask=mi, other=0).to(tl.int64)
        g1 = tl.where(g1 < 0, g1 + d1, g1)
        g1 = tl.where(g1 >= 0, tl.minimum(g1, d1 - 1), 0)
        if I32_ADDR:
            g1 = g1.to(tl.int32)
        src += g1 * s1
    if N_IDX >= 3:
        g2 = tl.load(idx2 + i, mask=mi, other=0).to(tl.int64)
        g2 = tl.where(g2 < 0, g2 + d2, g2)
        g2 = tl.where(g2 >= 0, tl.minimum(g2, d2 - 1), 0)
        if I32_ADDR:
            g2 = g2.to(tl.int32)
        src += g2 * s2
    if N_IDX >= 4:
        g3 = tl.load(idx3 + i, mask=mi, other=0).to(tl.int64)
        g3 = tl.where(g3 < 0, g3 + d3, g3)
        g3 = tl.where(g3 >= 0, tl.minimum(g3, d3 - 1), 0)
        if I32_ADDR:
            g3 = g3.to(tl.int32)
        src += g3 * s3
    num_c = (inner + BLOCK_C - 1) // BLOCK_C
    # grid.y is hardware-capped at 255, so sweep column blocks with a strided loop.
    for c_blk in tl.range(tl.program_id(axis=1), num_c, tl.num_programs(axis=1)):
        c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        m2 = mi[:, None] & (c[None, :] < inner)
        vals = tl.load(src_ptr + src[:, None] + c[None, :], mask=m2)
        if I32_ADDR:
            dst_off = i[:, None] * inner + c[None, :]
        else:
            dst_off = i[:, None].to(tl.int64) * inner + c[None, :]
        tl.store(dst_ptr + dst_off, vals, mask=m2)
        if ZERO_SELF:
            tl.store(zero_ptr + src[:, None] + c[None, :], 0.0, mask=m2)


def _gather_block_c(inner):
    return min(_next_pow2(max(inner, 1)), _MAX_INNER_BLOCK)


def _gather_block_i(idx_len, block_c):
    bi = _next_pow2(_cdiv(idx_len, 32))
    bi = max(16, min(64, bi))
    return max(1, min(bi, 16384 // max(block_c, 1)))


def _gather_num_warps(block_i, block_c):
    # Narrow row tiles are dispatch-bound on gcu400 and run faster with one warp.
    return 4 if block_c >= 512 else 1


def _gather_i32_addr(src_offsets, dst_numel):
    # The kernel clamps every index into [0, dim-1] before narrowing, so int32
    # addressing is safe whenever the worst-case source and destination offsets
    # still fit in the signed 32-bit range.
    return src_offsets < 2**31 and dst_numel < 2**31


def _scatter_plan(idx_len, inner):
    # 2D scatter tile capped at 4096 lanes for the gcu400 DSM budget.
    block_c = min(256, _next_pow2(max(inner, 1)))
    block_r = max(16, min(64, _next_pow2(_cdiv(idx_len, 32))))
    block_r = max(1, min(block_r, 4096 // max(block_c, 1)))
    return block_r, block_c


def _copy_zero_plan(sub, inner):
    # Keep each tile within 16384 lanes (DSM budget) and spread ~32 column
    # programs across grid.x so large row counts do not add launch overhead.
    block_c = min(_MAX_INNER_BLOCK, _next_pow2(max(inner, 1)))
    grid_y = min(_cdiv(inner, block_c), _MAX_GRID_Y)
    lanes = max(1, 16384 // max(block_c, 1))
    target_x = max(1, 32 // max(grid_y, 1))
    block_q = _next_pow2(_cdiv(sub, target_x))
    block_q = max(1, min(block_q, lanes))
    return block_q, block_c, (_cdiv(sub, block_q), grid_y)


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

    if (
        isinstance(grad_output, torch.Tensor)
        and grad_output.ndim >= 1
        and grad_output.shape[0] > 0
        and grad_output.is_contiguous()
        and not grad_output.is_complex()
        and isinstance(indices, (list, tuple))
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
    ):
        idx = indices[0]
        if (
            idx.dtype in (torch.int64, torch.int32)
            and idx.ndim == 1
            and idx.is_contiguous()
            and idx.device == grad_output.device
            and (grad_output.data_ptr() & 15) == 0
            and (idx.data_ptr() & 15) == 0
        ):
            M = idx.numel()
            sub = grad_output.shape[0]
            inner = grad_output.numel() // sub
            grad_values = torch.empty(
                (M,) + tuple(grad_output.shape[1:]),
                dtype=grad_output.dtype,
                device=grad_output.device,
            )
            zero_self = False
            if accumulate:
                grad_self = grad_output
            else:
                grad_self = torch.empty_like(grad_output)
                if M > 0 and inner > 0:
                    block_q, block_c, grid_c = _copy_zero_plan(sub, inner)
                    _launch_cached(
                        _copy_zero_kernel,
                        grid_c,
                        (grad_output, grad_self, grad_self, sub, inner),
                        ("COPY_ONLY", "BLOCK_Q", "BLOCK_C"),
                        (True, block_q, block_c),
                        _LAUNCH_NW1,
                        key=(
                            grad_output.dtype,
                            grad_self.dtype,
                            sub,
                            inner,
                            block_q,
                            block_c,
                        ),
                    )
                    zero_self = True
                else:
                    grad_self.copy_(grad_output)
            if M > 0 and inner > 0:
                block_c = _gather_block_c(inner)
                block_i = _gather_block_i(M, block_c)
                grid_g = (
                    _cdiv(M, block_i),
                    min(_cdiv(inner, block_c), _MAX_GRID_Y),
                )
                stride0 = grad_output.stride(0)
                i32_addr = _gather_i32_addr((sub - 1) * stride0 + inner, M * inner)
                _launch_cached(
                    _gather_kernel,
                    grid_g,
                    (
                        grad_output,
                        grad_values,
                        grad_self,
                        idx,
                        idx,
                        idx,
                        idx,
                        M,
                        inner,
                        stride0,
                        0,
                        0,
                        0,
                        sub,
                        1,
                        1,
                        1,
                    ),
                    ("N_IDX", "ZERO_SELF", "I32_ADDR", "BLOCK_I", "BLOCK_C"),
                    (1, zero_self, i32_addr, block_i, block_c),
                    (
                        _LAUNCH_NW1
                        if _gather_num_warps(block_i, block_c) == 1
                        else _LAUNCH_NW4
                    ),
                    key=(
                        grad_output.dtype,
                        idx.dtype,
                        M,
                        inner,
                        stride0,
                        sub,
                        block_c,
                        block_i,
                        i32_addr,
                    ),
                )
            return grad_self, grad_values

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
        # No tensor index at all: the gradient w.r.t. values is zero.
        if values is None:
            return grad_output, None
        return grad_output, torch.zeros_like(values)

    tensor_indices = [processed[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)  # allow-torch-compute
        tensor_indices = list(broadcasted)
    tensor_indices = [
        tensor if tensor.is_contiguous() else clone_strided(tensor)
        for tensor in tensor_indices
    ]

    n = len(tensor_indices)
    if n > _MAX_NIDX:
        grad_self = _at_large_nidx(grad_output, tensor_indices, accumulate)
        grad_values = (
            grad_output[tuple(tensor_indices)]
            if n > 1
            else grad_output[tensor_indices[0]]
        )
        if values is not None:
            grad_values = grad_values.sum_to_size(values.shape).to(
                device=values.device, dtype=values.dtype
            )
        return grad_self, grad_values

    # Transpose indexed dims to the front; ATen places broadcast dims at the
    # first advanced axis only when the advanced axes are adjacent.
    perm_order = None
    post_order = None
    if tensor_pos == list(range(n)):
        grad_view = grad_output
    else:
        perm_order = tensor_pos + [
            i for i in range(grad_output.ndim) if i not in tensor_pos
        ]
        grad_view = grad_output.permute(perm_order).contiguous()
        if tensor_pos == list(range(tensor_pos[0], tensor_pos[0] + n)):
            k = tensor_indices[0].ndim
            lead = tensor_pos[0]
            out_rank = k + grad_output.ndim - n
            post_order = (
                list(range(k, k + lead))
                + list(range(k))
                + list(range(k + lead, out_rank))
            )

    shp = grad_view.shape
    inner = _prod(shp[n:]) if n < len(shp) else 1
    sub = _prod(shp[:n])
    idx_len = tensor_indices[0].numel()
    flat_indices = [idx.reshape(-1).contiguous() for idx in tensor_indices]

    # grad_values = grad_output[tuple(indices)]
    # ATen's ``grad.index(indices)`` returns the broadcast index shape plus
    # the un-indexed trailing dims; the kernel works on the flat idx view.
    grad_values = torch.empty(
        tuple(tensor_indices[0].shape) + tuple(shp[n:]),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )

    zero_self = False
    if accumulate:
        grad_self_view = grad_view
        grad_self = grad_output.contiguous()
    else:
        grad_self_view = torch.empty_like(grad_view)
        if sub > 0 and inner > 0 and idx_len > 0:
            block_q, block_c, grid_c = _copy_zero_plan(sub, inner)
            _launch_cached(
                _copy_zero_kernel,
                grid_c,
                (grad_view, grad_self_view, grad_self_view, sub, inner),
                ("COPY_ONLY", "BLOCK_Q", "BLOCK_C"),
                (True, block_q, block_c),
                _LAUNCH_NW1,
            )
            zero_self = True
        else:
            # Nothing is indexed: the whole gradient copies through.
            grad_self_view.copy_(grad_view)
        if perm_order is None:
            grad_self = grad_self_view
        else:
            inverse = [0] * len(perm_order)
            for i, position in enumerate(perm_order):
                inverse[position] = i
            grad_self = grad_self_view.permute(inverse)

    if idx_len > 0 and inner > 0 and sub > 0:
        gstrides = [grad_view.stride(d) for d in range(n)]
        s_args = [gstrides[d] if d < n else 0 for d in range(_MAX_NIDX)]
        idxs = [flat_indices[d] if d < n else flat_indices[0] for d in range(_MAX_NIDX)]
        dims = [shp[d] if d < n else 1 for d in range(_MAX_NIDX)]
        block_c = _gather_block_c(inner)
        block_i = _gather_block_i(idx_len, block_c)
        grid_g = (
            _cdiv(idx_len, block_i),
            min(_cdiv(inner, block_c), _MAX_GRID_Y),
        )
        src_offsets = sum((dims[d] - 1) * s_args[d] for d in range(n)) + inner
        i32_addr = _gather_i32_addr(src_offsets, idx_len * inner)
        _launch_cached(
            _gather_kernel,
            grid_g,
            (
                grad_view,
                grad_values,
                grad_self_view,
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
            ),
            ("N_IDX", "ZERO_SELF", "I32_ADDR", "BLOCK_I", "BLOCK_C"),
            (n, zero_self, i32_addr, block_i, block_c),
            _LAUNCH_NW1 if _gather_num_warps(block_i, block_c) == 1 else _LAUNCH_NW4,
        )

    if post_order is not None:
        grad_values = grad_values.permute(post_order)
    if values is not None:
        grad_values = grad_values.sum_to_size(values.shape).to(
            device=values.device, dtype=values.dtype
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
            _prepare_index_put(inp, indices, values, accumulate)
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
