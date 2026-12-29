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

# from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .amax_backward import amax_backward
from .copy import copy_

logger = logging.getLogger(__name__)


@triton.jit
def _max_key(x):
    # Order floating values as signed integers. Positive NaNs already rank
    # above +inf; map negative NaNs there as well so one max propagates both.
    if x.dtype == tl.float64:
        bits = x.to(tl.int64, bitcast=True)
        sign = bits >> 63
        mask: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        inf: tl.constexpr = 0x7FF0000000000000
    else:
        bits = x.to(tl.float32).to(tl.int32, bitcast=True)
        sign = bits >> 31
        mask: tl.constexpr = 0x7FFFFFFF
        inf: tl.constexpr = 0x7F800000
    key = bits ^ (sign & mask)
    return tl.where((bits & mask) > inf, mask, key)


@triton.jit
def _max_value(key):
    if key.dtype == tl.int64:
        return (key ^ ((key >> 63) & 0x7FFFFFFFFFFFFFFF)).to(tl.float64, bitcast=True)
    return (key ^ ((key >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)


@libentry()
@triton.jit
def amax_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = ext.program_id(0)

    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    if NEED_MASK:
        mask = offset < M
        inp_val = tl.load(inp_ptrs, mask=mask, other=-float("inf"))
    else:
        inp_val = tl.load(inp_ptrs)
    if inp_val.dtype.is_floating():
        amax_val = _max_value(tl.max(_max_key(inp_val)))
    else:
        amax_val = tl.max(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, amax_val)


@libentry()
@triton.jit
def amax_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    mid_val = tl.load(mid_ptrs, mask=mask, other=-float("inf"))
    if mid_val.dtype.is_floating():
        amax_val = _max_value(tl.max(_max_key(mid_val)))
    else:
        amax_val = tl.max(mid_val)
    tl.store(out, amax_val)


_FULL_REDUCTION_BLOCK_SIZE = 8192


# Batched row-reduction tile. BLOCK_M is pinned to 64 rows: P800's
# TritonXPULegalize aborts with "out of resource: uni_sram" /
# "'triton_xpu.convert_layout' op requires the same shape" for the
# [128, 256] and wider tiles (fp16/bf16), while [64, <=512] compiles.
# BLOCK_N is capped at 512 for the same reason (the fp32 1024-wide tile
# also fails). Shapes that do not divide fall back to the masked form.
# A small BLOCK_N (<=16) with a long loop is catastrophic (gather
# addressing), but the cap keeps BLOCK_N at least 64 unless N itself is
# tiny, where a single short tile is fine.
def _pick_tile(M, N):
    """Return (BLOCK_M, BLOCK_N, NEED_MASK) for the row reduction."""
    bm = min(64, triton.next_power_of_2(M))
    bn = min(512, triton.next_power_of_2(N))
    return bm, bn, (M % bm != 0) or (N % bn != 0)


@libentry()
@triton.jit
def amax_kernel_2d(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Map the program id to the row of inp it should compute.
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + rows * N
    out = out + rows
    row_mask = rows < M

    # Keep only a [BLOCK_M, 1] running accumulator and reduce each [BLOCK_M,
    # BLOCK_N] block along N *inside* the loop (reduce-INSIDE). This is the ONLY
    # form that is numerically correct on this XPU: the reduce-OUTSIDE variant
    # (persist a [BLOCK_M, BLOCK_N] tile, tl.max once after the loop) miscompiles
    # for bf16 when full blocks are followed by a masked tail (verified: it fails
    # tests/test_amax.py bf16 with a 0.0625 mismatch, while this form passes).
    # NEED_MASK=False compiles to a mask-free kernel (all tiles full because M
    # and N both divide by the block sizes), avoiding the XPU masked-memory
    # slow path entirely.
    acc = tl.full([BLOCK_M, 1], -2139095041, tl.int32)  # key of -inf
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        if NEED_MASK:
            col_mask = cols < N
            mask = row_mask & col_mask
            a = tl.load(inp + cols, mask, other=-float("inf")).to(tl.float32)
            a = tl.where(mask, a, -float("inf"))
        else:
            a = tl.load(inp + cols).to(tl.float32)
        blk = tl.max(_max_key(a), axis=1)[:, None]
        acc = tl.maximum(acc, blk)
    acc = _max_value(acc)
    if NEED_MASK:
        tl.store(out, acc, row_mask)
    else:
        tl.store(out, acc)


def _reduce_to_scalar(src, out):
    """Repeatedly reduce `src` with 8192-wide blocks until a scalar remains."""
    block = _FULL_REDUCTION_BLOCK_SIZE
    n = src.numel()
    data = src
    while n > block:
        mid_size = triton.cdiv(n, block)
        mid = torch.empty((mid_size,), dtype=data.dtype, device=data.device)
        amax_kernel_1[(mid_size, 1)](
            data,
            mid,
            n,
            block,
            n % block != 0,
            buffer_size_limit=2048,
        )
        data = mid
        n = mid_size
    amax_kernel_1[(1, 1)](
        data,
        out,
        n,
        block,
        n % block != 0,
        buffer_size_limit=2048,
    )


def _amax_flat(inp, out, device):
    """Full (dim=None) reduction over `inp` (any numel)."""
    block = _FULL_REDUCTION_BLOCK_SIZE
    numel = inp.numel()
    if not inp.is_contiguous():
        src = torch.empty(inp.shape, dtype=inp.dtype, device=device)
        with torch_device_fn.device(device):
            copy_(src, inp)
        inp = src
    # The staging kernels index the buffer linearly and slice the tail, so they
    # need a genuine flat (1-D) view: slicing a multi-dim tensor with a flat
    # offset would produce an empty view and read out of bounds.
    flat = inp.reshape(-1)
    if numel <= block:
        amax_kernel_1[(1, 1)](
            flat, out, numel, block, numel % block != 0, buffer_size_limit=2048
        )
        return
    # Main pass: treat the flat buffer as rows of `block` elements and reduce
    # each row with the 2-D tile kernel (few wide programs instead of the old
    # one-program-per-row staging, which launch-bounds at big numel). Tiles
    # must divide both extents: a [128, 1024] tile aborts TritonXPULegalize
    # ("convert_layout requires the same shape"), and non-dividing tiles drop
    # (or mask) the last rows, so pick divisors and stay mask-free.
    rows = numel // block
    res = numel - rows * block
    bm = next((m for m in (64, 32, 16, 8, 4, 2, 1) if rows % m == 0), 1)
    bn = next((b for b in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if block % b == 0), 1)
    mid = torch.empty((rows + (1 if res else 0),), dtype=inp.dtype, device=device)
    amax_kernel_2d[(rows // bm, 1)](
        flat,
        mid,
        rows,
        block,
        bm,
        bn,
        False,
        buffer_size_limit=2048,
    )
    if res:
        # A single masked program handles the (< block) residue.
        amax_kernel_1[(1, 1)](
            flat[rows * block :],
            mid[rows:],
            res,
            block,
            True,
            buffer_size_limit=2048,
        )
    _reduce_to_scalar(mid, out)


class AmaxFunction(torch.autograd.Function):
    """Autograd bridge for the kunlunxin amax override.

    The vendor kernel replaces the generic forward but must keep the
    differentiable contract: without this wrapper ``flag_gems.amax`` on a
    requires_grad tensor returns a graph-free tensor, which breaks the
    tie-aware backward and the registered-dispatch path.
    """

    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        output = _amax_impl(inp, dim=dim, keepdim=keepdim)
        ctx.save_for_backward(inp, output)
        ctx.dim = dim
        ctx.keepdim = keepdim
        return output

    @staticmethod
    def backward(ctx, grad_output):
        inp, output = ctx.saved_tensors
        return (
            amax_backward(grad_output, inp, output, ctx.dim, ctx.keepdim),
            None,
            None,
        )


def amax(inp, dim=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN AMAX")
    if isinstance(dim, int):
        dim = (dim,)
    elif dim is not None:
        dim = tuple(dim)
    if torch.is_grad_enabled() and inp.requires_grad:
        return AmaxFunction.apply(inp, dim, keepdim)
    return _amax_impl(inp, dim=dim, keepdim=keepdim)


def _amax_impl(inp, dim=None, keepdim=False):
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        dtype = inp.dtype
        if not keepdim:
            out = torch.empty([], dtype=dtype, device=inp.device)
        else:
            shape = list(inp.shape)
            for i in range(0, inp.dim()):
                shape[i] = 1
            out = torch.empty(shape, dtype=dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            _amax_flat(inp, out, inp.device)
        return out
    else:
        if isinstance(dim, int):
            dim = [dim]
        assert ((i >= -inp.ndim and i < inp.ndim) for i in dim), "Invalid dim"
        dtype = inp.dtype

        shape = list(inp.shape)
        dim = [d % inp.ndim for d in dim]
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = inp.numel() // N

        if N == 1:
            # Every reduced dim has size 1: amax over it is the identity. Use the
            # native strided-copy engine (flag_gems does not override
            # `_copy_from`) instead of launching a reduction kernel at all.
            out = torch.empty(shape, dtype=dtype, device=inp.device)
            with torch_device_fn.device(inp.device):
                copy_(out, inp)
            if not keepdim:
                out = out.squeeze(dim=dim)
            return out

        # Reorder so the reduced dims are innermost (same order as
        # dim_compress), then make it contiguous with the native strided-copy
        # engine instead of the much slower gems `.contiguous()` override.
        dim_i = inp.dim()
        stride = inp.stride()
        batch_dim = [i for i in range(dim_i) if i not in dim]
        sorted_reduction_dim = sorted(dim, key=lambda x: stride[x], reverse=True)
        order = batch_dim + sorted_reduction_dim
        view = inp.permute(order)
        if view.is_contiguous():
            src = view
        else:
            src = torch.empty(list(view.shape), dtype=dtype, device=inp.device)
            with torch_device_fn.device(inp.device):
                copy_(src, view)

        out = torch.empty(shape, dtype=dtype, device=inp.device)

        block_m, block_n, need_mask = _pick_tile(M, N)
        with torch_device_fn.device(inp.device):
            amax_kernel_2d[(triton.cdiv(M, block_m),)](
                src,
                out,
                M,
                N,
                block_m,
                block_n,
                need_mask,
                buffer_size_limit=2048,
            )
        if not keepdim:
            out = out.squeeze(dim=dim)
        return out
