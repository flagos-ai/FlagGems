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
# GCU400 nanmedian backward: Triton tie-gradient kernel plus the autograd
# contract for nanmedian / nanmedian.dim. Ported out of the common
# ``flag_gems/ops/nanmedian.py`` backward subsystem; the forward kernels keep
# living in the sibling ``nanmedian`` module and are imported lazily here to
# avoid an import cycle.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_CODE = {}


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
    tied = valid & (val == med) & (c > 0.0)
    # Select so a NaN/Inf upstream gradient does not leak through 0 * NaN.
    out = tl.where(tied, g / c, 0.0)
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
    # Select so a NaN/Inf upstream gradient does not leak through 0 * NaN.
    out = tl.where(coord_dim == idx, g, 0.0)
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
    logger.debug("GEMS_ENFLAME NANMEDIAN_DIM_BACKWARD")
    if not input_shape:
        return _tie_backward(grad_out, values, indices, inp, (), None, False)
    return _tie_backward(grad_out, values, indices, inp, input_shape, dim, keepdim)


@triton.jit
def linear_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    remaining = index.to(tl.int64)
    result = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        result = result + coordinate * strides[axis]
        remaining = remaining // shape[axis]
    return result


@triton.jit
def _mask(x, median):
    # Written with explicit per-operand boolean temporaries: the compact
    # ``(x == median) | (x != x) & (median != median)`` form is miscompiled on
    # GCU once the kernel also loads a scalar gradient (the NaN lane is wrongly
    # counted as a tie). The component form below stays correct.
    x_valid = x == x
    median_valid = median == median
    return (x_valid & (x == median)) | ((~x_valid) & (~median_valid))


@triton.jit
def _single(
    X,
    G,
    Y,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    selected = _mask(x, median) & (i < N)
    count = tl.sum(selected.to(tl.int32), 0)
    dtype: tl.constexpr = tl.float64 if G.dtype.element_ty == tl.float64 else tl.float32
    g = tl.load(G).to(dtype)
    tl.store(O + i, g / count * selected.to(dtype), i < N)


@triton.jit
def _count(
    X,
    Y,
    C,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    selected = _mask(x, median) & (i < N)
    tl.store(C + tl.program_id(0), tl.sum(selected.to(tl.int32), 0))


@triton.jit
def _apply(
    X,
    G,
    Y,
    C,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    CHUNKS: tl.constexpr,
    BC: tl.constexpr,
    B: tl.constexpr,
):
    ci = tl.arange(0, BC)
    count = tl.sum(tl.load(C + ci, ci < CHUNKS, other=0), 0)
    i = tl.program_id(0) * B + tl.arange(0, B)
    offset = i if XC else linear_offset(i, SH, XS)
    x = tl.load(X + offset, i < N, other=0)
    median = tl.load(Y)
    dtype: tl.constexpr = tl.float64 if G.dtype.element_ty == tl.float64 else tl.float32
    g = tl.load(G).to(dtype)
    value = g / count * _mask(x, median).to(dtype)
    tl.store(O + i, value, i < N)


def _execute(kernel, grid, key, args):
    launch = _CODE.get(key)
    if launch is None:
        compiled = kernel[grid,](*args, num_warps=4)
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
                constants = (n, shape, xs, xc, triton.next_power_of_2(n))
                _execute(
                    _single, 1, (base, "single"), (x, grad, value, out, *constants)
                )
            else:
                chunks = triton.cdiv(n, 2048)
                counts = torch.empty((chunks,), dtype=torch.int32, device=device)
                _execute(
                    _count,
                    chunks,
                    (base, "count"),
                    (x, value, counts, n, shape, xs, xc, 2048),
                )
                _execute(
                    _apply,
                    triton.cdiv(n, 1024),
                    (base, "apply"),
                    (
                        x,
                        grad,
                        value,
                        counts,
                        out,
                        n,
                        shape,
                        xs,
                        xc,
                        chunks,
                        triton.next_power_of_2(chunks),
                        1024,
                    ),
                )
        return out

    return backward


def _nanmedian_flat_with_indices(inp):
    # Forward helpers stay in the sibling ``nanmedian`` module; importing them
    # here keeps this module importable on its own and avoids a cycle.
    from .nanmedian import _empty_flat_value, _nanmedian_dim_impl

    n = inp.numel()
    if n == 0:
        values = _empty_flat_value(inp)
        indices = torch.empty((), dtype=torch.long, device=inp.device)
        return values, indices
    result = _nanmedian_dim_impl(inp.reshape(-1), 0, False)
    return result.values, result.indices


class NanMedianFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, inp):
        values, indices = _nanmedian_flat_with_indices(inp)
        ctx.save_for_backward(values, indices, inp)
        ctx.input_shape = tuple(inp.shape)
        ctx.median_plan = make_median_plan(inp)
        return values

    @staticmethod
    def backward(ctx, grad_out):
        values, _, inp = ctx.saved_tensors
        if grad_out is None or not ctx.needs_input_grad[0]:
            return (None,)
        grad_input = ctx.median_plan(inp, grad_out, values)
        return (grad_input,)


class NanMedianDimFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        from .nanmedian import _nanmedian_dim_impl, _normalize_dim

        result = _nanmedian_dim_impl(inp, dim, keepdim)
        ctx.save_for_backward(result.values, result.indices, inp)
        ctx.input_shape = tuple(inp.shape)
        ctx.reduced_dim = _normalize_dim(dim, inp.ndim)
        ctx.keepdim = bool(keepdim)
        return result.values, result.indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        values, indices, inp = ctx.saved_tensors
        if grad_values is None or not ctx.needs_input_grad[0]:
            return None, None, None
        grad_input = nanmedian_dim_backward(
            grad_values,
            values,
            indices,
            inp,
            ctx.reduced_dim,
            ctx.keepdim,
            ctx.input_shape,
        )
        return grad_input, None, None


def nanmedian(inp):
    logger.debug("GEMS_ENFLAME NANMEDIAN")
    from .nanmedian import _check_supported_dtype, _nanmedian_flat_impl

    _check_supported_dtype(inp)
    if torch.is_grad_enabled() and inp.requires_grad and torch.is_floating_point(inp):
        return NanMedianFunction.apply(inp)
    return _nanmedian_flat_impl(inp)


def nanmedian_dim(inp, dim=-1, keepdim=False):
    logger.debug("GEMS_ENFLAME NANMEDIAN_DIM")
    from .nanmedian import _check_supported_dtype, _nanmedian_dim_impl

    _check_supported_dtype(inp)
    if torch.is_grad_enabled() and inp.requires_grad and torch.is_floating_point(inp):
        return NanMedianDimFunction.apply(inp, dim, keepdim)
    return _nanmedian_dim_impl(inp, dim, keepdim)
