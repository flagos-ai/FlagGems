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
#
# GCU400 enflame override for the nanmedian backward pass. The shared
# implementation keeps the dim/global backward kernels inside the forward
# module (src/flag_gems/ops/nanmedian.py); this copy is the dedicated
# backend source of truth so later tuning can improve the gradient path
# without touching the shared tree.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Launch shape for the global nanmedian backward split kernels. A large block
# keeps the per-element work in one vectorized program body, which measured
# fastest on GCU400 for the multi-megaelement reduction cases.
_LARGE_BLOCK = 65536
_LARGE_WARPS = 4
_SMALL_WARPS = 2


@triton.jit
def _decode_offsets(offs, in_sizes, in_strides, mapg, mapr, RANK: tl.constexpr):
    rem = offs.to(tl.int64)
    off_in = tl.zeros(offs.shape, dtype=tl.int64)
    off_g = tl.zeros(offs.shape, dtype=tl.int64)
    off_r = tl.zeros(offs.shape, dtype=tl.int64)
    for i in tl.static_range(RANK):
        d = RANK - 1 - i
        size = tl.load(in_sizes + d).to(tl.int64)
        coord = rem % size
        rem = rem // size
        off_in += coord * tl.load(in_strides + d).to(tl.int64)
        off_g += coord * tl.load(mapg + d).to(tl.int64)
        off_r += coord * tl.load(mapr + d).to(tl.int64)
    return (off_in, off_g, off_r)


@triton.jit
def nanmedian_zero_counts_kernel(tie_counts, count_numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < count_numel
    tl.store(tie_counts + offs, tl.zeros((BLOCK,), dtype=tl.int32), mask=mask)


@triton.jit
def nanmedian_identity_kernel(grad_out, grad_in, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    g = tl.load(grad_out + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(grad_in + offs, g.to(grad_in.dtype.element_ty), mask=mask)


@triton.jit
def nanmedian_tie_count_kernel(
    inp,
    in_sizes,
    in_strides,
    mapg,
    mapr,
    medians,
    tie_counts,
    numel,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    off_in, _, off_r = _decode_offsets(offs, in_sizes, in_strides, mapg, mapr, RANK)
    val = tl.load(inp + off_in, mask=mask, other=0.0).to(tl.float32)
    valid = val == val
    med = tl.load(medians + off_r, mask=mask, other=0.0).to(tl.float32)
    tie = valid & (val == med)
    tl.atomic_add(tie_counts + off_r, tie.to(tl.int32), mask=mask, sem="relaxed")


@triton.jit
def nanmedian_tie_scatter_kernel(
    grad_out,
    inp,
    in_sizes,
    in_strides,
    mapg,
    mapr,
    medians,
    tie_counts,
    grad_in,
    numel,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    off_in, off_g, off_r = _decode_offsets(offs, in_sizes, in_strides, mapg, mapr, RANK)
    val = tl.load(inp + off_in, mask=mask, other=0.0).to(tl.float32)
    valid = val == val
    med = tl.load(medians + off_r, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_out + off_g, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(tie_counts + off_r, mask=mask, other=0).to(tl.float32)
    w = tl.where(valid & (val == med) & (c > 0.0), 1.0 / c, 0.0)
    out = g * w
    tl.store(grad_in + offs, out.to(grad_in.dtype.element_ty), mask=mask)


@triton.jit
def nanmedian_dim_scatter_kernel(
    grad_out,
    indices,
    in_sizes,
    in_strides,
    mapg,
    mapr,
    grad_in,
    numel,
    DIM: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    rem = offs.to(tl.int64)
    off_in = tl.zeros(offs.shape, dtype=tl.int64)
    off_g = tl.zeros(offs.shape, dtype=tl.int64)
    off_r = tl.zeros(offs.shape, dtype=tl.int64)
    coord_dim = tl.zeros(offs.shape, dtype=tl.int64)
    for i in tl.static_range(RANK):
        d = RANK - 1 - i
        size = tl.load(in_sizes + d).to(tl.int64)
        coord = rem % size
        rem = rem // size
        off_in += coord * tl.load(in_strides + d).to(tl.int64)
        off_g += coord * tl.load(mapg + d).to(tl.int64)
        off_r += coord * tl.load(mapr + d).to(tl.int64)
        if d == DIM:
            coord_dim = coord
    idx = tl.load(indices + off_r, mask=mask, other=0).to(tl.int64)
    g = tl.load(grad_out + off_g, mask=mask, other=0.0).to(tl.float32)
    out = g * (coord_dim == idx).to(tl.float32)
    tl.store(grad_in + offs, out.to(grad_in.dtype.element_ty), mask=mask)


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return strides


def _device_tensor(values, device):
    return torch.tensor(list(values), dtype=torch.int64, device=device)


def _tie_backward(grad_out, values, indices, inp, input_shape, dim, keepdim):
    shape = list(input_shape)
    rank = len(shape)
    numel = 1
    for s in shape:
        numel *= s
    grad_input = torch.empty(shape, dtype=inp.dtype, device=values.device)
    if numel == 0 or grad_out is None:
        return grad_input
    if rank == 0:
        with torch_device_fn.device(values.device):
            nanmedian_identity_kernel[1,](grad_out, grad_input, 1, 1, num_warps=1)
        return grad_input
    if dim is None:
        mapg = [0] * rank
        mapr = [0] * rank
        medians = values.reshape(())
    else:
        go_strides = list(grad_out.stride())
        vstr = _contiguous_strides(list(values.shape))
        mapg = [0] * rank
        mapr = [0] * rank
        for d in range(rank):
            if d == dim:
                continue
            pos = d if keepdim or d < dim else d - 1
            mapg[d] = go_strides[pos]
            mapr[d] = vstr[pos]
    dev = values.device
    sizes_t = _device_tensor(shape, dev)
    in_strides_t = _device_tensor(list(inp.stride()), dev)
    mapg_t = _device_tensor(mapg, dev)
    mapr_t = _device_tensor(mapr, dev)
    block = 1024
    grid = (triton.cdiv(numel, block),)
    with torch_device_fn.device(dev):
        if dim is None:
            medians = values.reshape(())
            tie_counts = torch.empty((1,), dtype=torch.int32, device=dev)
            nanmedian_zero_counts_kernel[1,](tie_counts, 1, 256, num_warps=4)
            nanmedian_tie_count_kernel[grid](
                inp,
                sizes_t,
                in_strides_t,
                mapg_t,
                mapr_t,
                medians,
                tie_counts,
                numel,
                rank,
                block,
                num_warps=4,
            )
            nanmedian_tie_scatter_kernel[grid](
                grad_out,
                inp,
                sizes_t,
                in_strides_t,
                mapg_t,
                mapr_t,
                medians,
                tie_counts,
                grad_input,
                numel,
                rank,
                block,
                num_warps=4,
            )
        else:
            indices_flat = indices.reshape(-1).contiguous()
            nanmedian_dim_scatter_kernel[grid](
                grad_out,
                indices_flat,
                sizes_t,
                in_strides_t,
                mapg_t,
                mapr_t,
                grad_input,
                numel,
                dim,
                rank,
                block,
                num_warps=4,
            )
    return grad_input


def nanmedian_dim_backward(grad_out, values, indices, inp, dim, keepdim, input_shape):
    if not input_shape:
        return _tie_backward(grad_out, values, indices, inp, (), None, False)
    return _tie_backward(grad_out, values, indices, inp, input_shape, dim, keepdim)


def nanmedian_backward(
    grad_out, values, indices, inp, dim=None, keepdim=False, input_shape=None
):
    logger.debug("GEMS_ENFLAME_GCU400 NANMEDIAN_BACKWARD")
    if input_shape is None:
        input_shape = tuple(inp.shape)
    if dim is None:
        return make_median_plan(inp)(inp, grad_out, values)
    rank = len(input_shape)
    if rank:
        dim %= rank
    return nanmedian_dim_backward(
        grad_out, values, indices, inp, dim, keepdim, input_shape
    )


@triton.jit
def linear_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    remaining = index.to(tl.int64)
    result = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        result = result + coordinate * strides[axis]
        remaining = remaining // shape[axis]
    return result


_CODE = {}


@triton.jit
def _mask(x, median):
    return (x == median) | (x != x) & (median != median)


@triton.jit
def _select(
    X,
    Y,
    O,
    C,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    B: tl.constexpr,
):
    # GCU codegen hazard: a kernel that contains BOTH a NaN-aware float
    # comparison and a float division silently miscompiles the comparison
    # (x != x collapses so NaN is misclassified in either direction). This
    # kernel only computes the 0/1 selection mask + per-block count and
    # stores the mask into O; the divide lives in _scale, a separate kernel.
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    selected = _mask(x, median) & (i < N)
    tl.store(O + i, selected.to(O.dtype.element_ty), i < N)
    tl.store(C + pid, tl.sum(selected.to(tl.int32), 0))


@triton.jit
def _scale(
    O,
    G,
    C,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    BC: tl.constexpr,
    B: tl.constexpr,
):
    # Reads the 0/1 mask left in O by _select and scales it by grad/count.
    # No NaN comparison here, so the divide cannot trigger the miscompile.
    ci = tl.arange(0, BC)
    count = tl.sum(tl.load(C + ci, ci < CHUNKS, other=0), 0)
    i = tl.program_id(0) * B + tl.arange(0, B)
    maskval = tl.load(O + i, i < N, other=0.0)
    dtype: tl.constexpr = tl.float64 if G.dtype.element_ty == tl.float64 else tl.float32
    g = tl.load(G).to(dtype)
    value = g / count * maskval.to(dtype)
    tl.store(O + i, value.to(O.dtype.element_ty), i < N)


@triton.jit
def _count_inv(C, INV, CHUNKS: tl.constexpr, BC: tl.constexpr):
    # Reduce the per-block selection counts once and precompute the reciprocal.
    # Doing the divide here (no NaN comparison in this kernel) keeps it out of
    # the GCU hazard kernel and spares every scale program from re-summing the
    # whole counts array.
    ci = tl.arange(0, BC)
    count = tl.sum(tl.load(C + ci, ci < CHUNKS, other=0), 0).to(tl.float32)
    inv = tl.where(count > 0.0, 1.0 / count, 0.0)
    tl.store(INV, inv)


@triton.jit
def _count_blocks(
    X,
    Y,
    C,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    B: tl.constexpr,
):
    # Pass 1 of the mask-free path: only the per-block selection count is
    # materialized; the selection mask is recomputed in _apply.
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    selected = _mask(x, median) & (i < N)
    tl.store(C + pid, tl.sum(selected.to(tl.int32), 0))


@triton.jit
def _apply(
    X,
    Y,
    G,
    I,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    B: tl.constexpr,
):
    # Pass 2 of the mask-free path: recompute the selection from X and scale by
    # grad * inv (a multiply, not a divide, so the NaN comparison here cannot
    # trigger the GCU compare/divide miscompile).
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    selected = _mask(x, median) & (i < N)
    dtype: tl.constexpr = tl.float64 if G.dtype.element_ty == tl.float64 else tl.float32
    g = tl.load(G).to(dtype)
    inv = tl.load(I)
    value = g * inv * selected.to(dtype)
    tl.store(O + i, value.to(O.dtype.element_ty), i < N)


def _execute(kernel, grid, key, args, num_warps=4):
    launch = _CODE.get(key)
    if launch is None:
        compiled = kernel[grid,](*args, num_warps=num_warps)
        _CODE[key] = compiled[grid, 1, 1]
    else:
        launch(*args)


def make_median_plan(inp):
    shape, dtype, device, n = (tuple(inp.shape), inp.dtype, inp.device, inp.numel())

    def backward(x, grad, value):
        out = torch.empty(shape, dtype=dtype, device=device)
        if not n:
            return out
        xc = x.is_contiguous()
        xs = () if xc else tuple(x.stride())
        base = (
            device,
            dtype,
            grad.dtype,
            shape,
            xs,
            x.data_ptr() & 15,
            grad.data_ptr() & 15,
            value.data_ptr() & 15,
        )
        with torch_device_fn.device(device):
            if n <= 8192:
                block = triton.next_power_of_2(n)
                counts = torch.empty((1,), dtype=torch.int32, device=device)
                _execute(
                    _select,
                    1,
                    (base, "select", block),
                    (x, value, out, counts, n, shape, xs, xc, block),
                    _SMALL_WARPS,
                )
                _execute(
                    _scale,
                    1,
                    (base, "scale", block),
                    (out, grad, counts, n, 1, 1, block),
                    _SMALL_WARPS,
                )
            else:
                block = min(_LARGE_BLOCK, triton.next_power_of_2(n))
                chunks = triton.cdiv(n, block)
                counts = torch.empty((chunks,), dtype=torch.int32, device=device)
                inv = torch.empty((1,), dtype=torch.float32, device=device)
                _execute(
                    _count_blocks,
                    chunks,
                    (base, "count_blocks", block),
                    (x, value, counts, n, shape, xs, xc, block),
                    _LARGE_WARPS,
                )
                _execute(
                    _count_inv,
                    1,
                    (base, "inv", chunks),
                    (counts, inv, chunks, triton.next_power_of_2(chunks)),
                    4,
                )
                _execute(
                    _apply,
                    chunks,
                    (base, "apply", block),
                    (x, value, grad, inv, out, n, shape, xs, xc, block),
                    _LARGE_WARPS,
                )
        return out

    return backward
