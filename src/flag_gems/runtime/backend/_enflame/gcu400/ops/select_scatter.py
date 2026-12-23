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
import math
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.ops.select_scatter import (
    _dense_select_forward,
    assign_kernel,
    copy_storage_kernel,
    stripe,
    stripe_kernel,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing import contiguous_strides
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

_LASTDIM_W_TARGET_BYTES = 131072  # 2R1W flat streaming sweet spot: ~128KB per tile
_DSM_BUDGET_BYTES = 229376  # DSM window: tiles above it lose 2-programs/SP
_NUM_PROGS = 48
_INT32_MAX = 2**31 - 1

_CODE = OrderedDict()
_MAX_CACHED_SELECT_PLANS = 128


@triton.jit
def select_scatter_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    total_elements,
    dim_size,
    dim_prod_post,
    index,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = block_start + offsets < total_elements
    idx = block_start + offsets

    pre_idx = idx // (dim_size * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size
    post_idx = idx % dim_prod_post

    select_mask = dim_idx == index

    inp_data = tl.load(inp_ptr + idx, mask=mask)

    src_idx = pre_idx * dim_prod_post + post_idx
    src_data = tl.load(src_ptr + src_idx, mask=mask & select_mask)
    result = tl.where(select_mask, src_data, inp_data)
    tl.store(out_ptr + idx, result, mask=mask)


@triton.jit
def _select_scatter_lastdim_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    num_lines,
    line_len,
    index,
    K: tl.constexpr,
    W: tl.constexpr,
):
    # Fast path for dim_prod_post == 1: the tensor is num_lines rows of
    # line_len elements; row r takes src[r] at column `index`. Each block is a
    # flat maskless copy of K consecutive rows followed by a K-lane scatter
    # that patches the selected column, so the select costs O(1/line_len)
    # per element instead of a per-element where/div-mod chain. The tail block
    # is anchored with a scalar clamp (idempotent re-write of the overlap),
    # keeping every load/store maskless. The patch store overlaps the copy
    # store's address range; a debug_barrier (store buffer flush) between them
    # is required for ordering — see compiler_traps 2026-11-11 WAW entry.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_blocks = tl.cdiv(num_lines, K)
    for block_id in tl.range(pid, total_blocks, num_progs):
        line0 = tl.minimum(block_id * K, num_lines - K)
        offs = line0 * line_len + tl.arange(0, W)
        if K == 1:
            # width-1 vectors are pathological on this backend; patch via scalars
            src_val = tl.load(src_ptr + line0)
            inp_data = tl.load(inp_ptr + offs)
            tl.store(out_ptr + offs, inp_data)
            # scalar stores do not queue on the vector/DMA store path: without
            # a barrier the wide copy store may land after the patch and
            # clobber it (observed ~50% wrong values on (1024, 65536)).
            tl.debug_barrier()
            tl.store(out_ptr + line0 * line_len + index, src_val)
        else:
            lines = line0 + tl.arange(0, K)
            src_vec = tl.load(src_ptr + lines)
            inp_data = tl.load(inp_ptr + offs)
            tl.store(out_ptr + offs, inp_data)
            tl.debug_barrier()
            tl.store(out_ptr + lines * line_len + index, src_vec)


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _select_scatter_chunk_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    num_lines,
    index,
    L: tl.constexpr,
    LB: tl.constexpr,
):
    # For rows wider than the per-program DSM concurrency window (only
    # reachable when the row tile exceeds ~224KB, e.g. fp32 x 65536 where the
    # K=1 tile is 256KB): split each row into pow2 chunks of LB lanes and fold
    # the select into the copy stream — one load, one where, one store. The
    # chunk partition is exact (no tail, no clamp) and every lane stores
    # exactly once, so there is no patch store, no WAW window and no barrier;
    # tiles stay inside the DSM window so the scheduler keeps two programs
    # per SP (measured 2.86 -> 3.08 TB/s on (1024, 65536) fp32).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    CPR: tl.constexpr = L // LB
    total_chunks = num_lines * CPR
    for chunk_id in tl.range(pid, total_chunks, num_progs):
        row = chunk_id // CPR
        c0 = (chunk_id % CPR) * LB
        offs = row * L + c0 + tl.arange(0, LB)
        cols = c0 + tl.arange(0, LB)
        inp_data = tl.load(inp_ptr + offs)
        src_val = tl.load(src_ptr + row)
        sel = cols == index
        result = tl.where(sel, src_val, inp_data)
        tl.store(out_ptr + offs, result)


def _launch_lastdim(out, inp, src, dim_size, index, total_elements):
    line_len = dim_size
    num_lines = total_elements // line_len
    itemsize = inp.element_size()
    # Rows whose minimum tile (K=1, one full row) exceeds the DSM concurrency
    # window must be chunked; the plain path would run at half the SP
    # concurrency. LB is a power of two <= 224KB/itemsize, and line_len is a
    # power of two (fast-path guard), so L % LB == 0 always holds.
    lb_cap = _DSM_BUDGET_BYTES // itemsize
    if lb_cap < line_len:
        lb = 1 << (lb_cap.bit_length() - 1)
        total_chunks = num_lines * (line_len // lb)
        _select_scatter_chunk_kernel[(min(_NUM_PROGS, total_chunks),)](
            out,
            inp,
            src,
            num_lines,
            index,
            L=line_len,
            LB=lb,
            num_warps=2,
        )
        return
    w_target = _LASTDIM_W_TARGET_BYTES // itemsize
    k_cap = w_target // line_len
    if k_cap < 1:
        k_cap = 1
    if k_cap > num_lines:
        k_cap = num_lines
    # Below ~1 MB of traffic a single program is bandwidth-starved; bias
    # towards >= 16 blocks so small-to-mid shapes keep CTA parallelism.
    # Launch-bound tiny tensors (<= 64 KB) skip the bias: fewer, fatter
    # blocks win there.
    if total_elements * itemsize >= 65536:
        k_grid = num_lines // 16
        if k_grid < 1:
            k_grid = 1
        if k_cap > k_grid:
            k_cap = k_grid
    k = 1 << (k_cap.bit_length() - 1)
    total_blocks = (num_lines + k - 1) // k
    grid = (min(_NUM_PROGS, total_blocks),)
    _select_scatter_lastdim_kernel[grid](
        out,
        inp,
        src,
        num_lines,
        line_len,
        index,
        K=k,
        W=k * line_len,
        num_warps=2,
    )


def _dense_forward_gcu(out, inp, src, dim, index):
    total_elements = inp.numel()
    dim_size = inp.shape[dim]
    dim_prod_post = math.prod(inp.shape[dim + 1 :])
    if src.is_contiguous() and total_elements < _INT32_MAX:
        if dim_prod_post == 1 and _is_pow2(dim_size) and 2 <= dim_size <= 65536:
            _launch_lastdim(out, inp, src, dim_size, index, total_elements)
            return
        BLOCK_SIZE = 4096
        if total_elements // BLOCK_SIZE > 65535:
            BLOCK_SIZE = 16384
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        select_scatter_kernel[grid](
            out,
            inp,
            src,
            total_elements,
            dim_size,
            dim_prod_post,
            index,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return
    grid = (triton.cdiv(total_elements, 1024),)
    _dense_select_forward[grid](
        inp,
        src,
        out,
        total_elements,
        dim_size,
        dim_prod_post,
        index,
        tuple(src.shape),
        tuple(src.stride()),
        1024,
    )


def stripe_forward(self, src, dim, start, stop, step, select=False):
    dim %= self.ndim
    if src.device != self.device:
        raise RuntimeError("select_scatter expects self and src on the same device")
    if (
        select
        and self.is_contiguous()
        and self.storage_offset() == 0
        and tuple(self.stride()) == contiguous_strides(self.shape)
        and self.untyped_storage().nbytes() == self.numel() * self.element_size()
    ):
        out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        if self.numel():
            with torch_device_fn.device(self.device):
                _dense_forward_gcu(out, self, src, dim, start)
        return out
    with torch_device_fn.device(self.device):
        if has_internal_overlapping(self) == MemOverlap.Yes:
            out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
            if self.numel():
                assign_kernel[(triton.cdiv(self.numel(), 256),)](
                    self,
                    out,
                    self.numel(),
                    tuple(self.shape),
                    self.stride(),
                    out.stride(),
                    256,
                )
        else:
            n = self.untyped_storage().nbytes() // self.element_size()
            storage = torch.empty((n,), dtype=self.dtype, device=self.device)
            out = storage.as_strided_(self.shape, self.stride(), self.storage_offset())
            if n:
                copy_storage_kernel[(triton.cdiv(n, 256),)](
                    self,
                    out,
                    n,
                    self.storage_offset(),
                    256,
                )
        strides = list(out.stride())
        if select:
            strides.pop(dim)
        else:
            strides[dim] *= step
        target = torch.as_strided(
            out,
            tuple(src.shape),
            tuple(strides),
            out.storage_offset() + start * out.stride(dim),
        )
        if src.numel():
            assign_kernel[(triton.cdiv(src.numel(), 256),)](
                src,
                target,
                src.numel(),
                tuple(src.shape),
                src.stride(),
                target.stride(),
                256,
            )
    return out


def select_scatter_backward(grad_output, self, src, dim, index):
    if not -self.ndim <= dim < self.ndim:
        raise IndexError("dimension out of range")
    dim %= self.ndim
    if not -self.shape[dim] <= index < self.shape[dim]:
        raise IndexError("select index out of bounds")
    index %= self.shape[dim]
    with torch_device_fn.device(grad_output.device):
        return stripe(grad_output, src, dim, index, index + 1, 1, select=True)


def _make_select_backward(x, src, dim, index):
    shape, dtype, device, n = (tuple(x.shape), x.dtype, x.device, x.numel())
    dim %= x.ndim
    start = index % shape[dim]
    strides = list(contiguous_strides(shape))
    view_offset = start * strides[dim]
    strides.pop(dim)
    srcshape, view_strides = tuple(src.shape), tuple(strides)
    constants = (
        n,
        shape,
        contiguous_strides(shape),
        dim,
        math.prod(shape[dim + 1 :]),
        start,
        start + 1,
        1,
        256,
    )
    grid = (triton.cdiv(n, 256), 1, 1)
    key = (device, dtype, constants)
    launch = _CODE.get(key)

    def compute(grad, out):
        nonlocal launch
        if launch is None:
            compiled = stripe_kernel[grid](grad, out, *constants)
            launch = compiled[grid]
            _CODE[key] = launch
            _CODE.move_to_end(key)
            while len(_CODE) > _MAX_CACHED_SELECT_PLANS:
                _CODE.popitem(last=False)
        else:
            launch(grad, out, *constants)

    def backward(grad):
        if not grad.is_contiguous() or grad.data_ptr() & 15:
            with torch_device_fn.device(device):
                return stripe(grad, srcshape, dim, start, start + 1, 1, True)
        out = torch.empty_like(grad, memory_format=torch.contiguous_format)
        if n:
            if torch_device_fn.current_device() == device.index:
                compute(grad, out)
            else:
                with torch_device_fn.device(device):
                    compute(grad, out)
        selected = torch.as_strided(
            grad, srcshape, view_strides, grad.storage_offset() + view_offset
        )
        return out, selected

    return backward


def _select_forward(inp, src, dim, index):
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("dimension out of range")
    dim %= inp.ndim
    if not -inp.shape[dim] <= index < inp.shape[dim]:
        raise IndexError("select index out of range")
    index %= inp.shape[dim]
    expected = list(inp.shape)
    expected.pop(dim)
    if tuple(src.shape) != tuple(expected):
        raise RuntimeError("source shape does not match selection")
    return stripe_forward(inp, src, dim, index, index + 1, 1, True)


def _select_forward_hook(ctx, inp, src, dim, index):
    result = _select_forward(inp, src, dim, index)
    ctx.prepared = _make_select_backward(inp, src, dim, index)
    return result


def _select_backward_hook(ctx, grad):
    if torch.is_grad_enabled():
        return _once_backward(ctx, grad)
    dx, ds = ctx.prepared(grad)
    return dx, ds, None, None


class IndexBackwardFunction(torch.autograd.Function):
    forward = staticmethod(_select_forward_hook)
    backward = staticmethod(_select_backward_hook)


def _once_backward(ctx, grad):
    return _select_backward_hook(ctx, grad)


_once_backward = torch.autograd.function.once_differentiable(  # allow-torch-compute
    _once_backward
)


def select_scatter(inp, src, dim, index):
    logger.debug("GEMS_ENFLAME_GCU400 SELECT_SCATTER")
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexBackwardFunction.apply(inp, src, dim, index)
    return _select_forward(inp, src, dim, index)


__all__ = ["select_scatter", "select_scatter_backward"]
