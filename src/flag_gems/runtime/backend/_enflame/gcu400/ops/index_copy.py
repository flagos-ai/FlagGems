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

from flag_gems.runtime import torch_device_fn

from .index_fill import index_fill
from .index_select import index_select

logger = logging.getLogger(__name__)

# gcu400 caps grid.x at 65535.  The public codegen uses BLOCK_SIZE <= 512 and
# launches cdiv(N, BLOCK_SIZE) programs, so a (200, 40999, 3) source needs
# 96092 programs and raises OutOfResources.  A persistent grid keeps the
# launch size bounded while a strided loop covers every element.
_MAX_PROGRAMS = 2048
_BLOCK = 1024


@triton.jit
def _index_copy_kernel(
    src,
    index,
    out,
    N,
    inner,
    src_dim,
    out_dim,
    BLOCK: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    stride = NUM_PROGRAMS * BLOCK
    for base in tl.range(tl.program_id(0) * BLOCK, N, stride):
        offs = base + cols
        mask = offs < N
        outer = offs // (src_dim * inner)
        d = (offs // inner) % src_dim
        i = offs % inner
        # index is downcast to int32 on the host: gcu400 cannot issue a
        # 64-bit load from inside a Triton kernel.
        idx = tl.load(index + d, mask=mask, other=0).to(tl.int32)
        dst = outer * (out_dim * inner) + idx * inner + i
        val = tl.load(src + offs, mask=mask, other=0)
        tl.store(out + dst, val, mask=mask)


def _check(inp, dim, index, src):
    assert -inp.ndim <= dim < inp.ndim, "Invalid dim"
    dim %= inp.ndim
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert all(
        (inp.size(i) == src.size(i)) or i == dim for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"
    return dim


def _scatter(out, dim, index, src):
    N = src.numel()
    if N == 0:
        return
    inner = 1
    for i in range(dim + 1, src.ndim):
        inner *= src.size(i)
    src_dim = src.size(dim)
    out_dim = out.size(dim)
    num_programs = min(triton.cdiv(N, _BLOCK), _MAX_PROGRAMS)
    _index_copy_kernel[(num_programs,)](
        src.contiguous(),
        index.to(torch.int32).contiguous(),
        out,
        N,
        inner,
        src_dim,
        out_dim,
        BLOCK=_BLOCK,
        NUM_PROGRAMS=num_programs,
        num_warps=4,
    )


_ICB_MAX_GRID = 65535
_ICB_GRID_CAP = 48
_ICB_COPY_BLOCK_MIN = 1024
_ICB_COPY_BLOCK_MAX = 32768
_ICB_DSM_BUDGET_BYTES = 448 * 1024
_ICB_BLOCK_I_MAX = 4096
_ICB_BLOCK_J_MAX = 4096
_ICB_GATHER_FLAT_BLOCK_MIN = 2048


@triton.jit
def _icb_copy_flat_kernel(
    grad_out,
    grad_in,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = tl.cdiv(N, BLOCK)
    for tile in tl.range(pid, num_tiles, num_programs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        val = tl.load(grad_out + offs, mask=mask, other=0)
        tl.store(grad_in + offs, val, mask=mask)


@triton.jit
def _icb_gather_zero_flat_kernel(
    grad_out,
    grad_src,
    grad_in,
    index,
    N,
    index_len,
    total_src,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = tl.cdiv(total_src, BLOCK)
    for tile in tl.range(pid, num_tiles, num_programs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_src
        outer = offs // index_len
        j = offs % index_len
        raw = tl.load(index + j, mask=mask, other=0).to(tl.int32)
        idx = tl.where(raw < 0, raw + N, raw)
        valid = mask & (idx >= 0) & (idx < N)
        src = outer * N + idx
        val = tl.load(grad_out + src, mask=valid, other=0)
        tl.store(grad_src + offs, val, mask=valid)
        tl.store(grad_in + src, 0, mask=valid)


@triton.jit
def _icb_gather_zero_rows_kernel(
    grad_out,
    grad_src,
    grad_in,
    index,
    N,
    index_len,
    inner,
    total_rows,
    n_inner_blocks,
    BLOCK_R: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = tl.cdiv(total_rows, BLOCK_R) * n_inner_blocks
    for tile in tl.range(pid, num_tiles, num_programs):
        rb = tile // n_inner_blocks
        ibk = tile % n_inner_blocks
        rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < total_rows
        cols = ibk * BLOCK_I + tl.arange(0, BLOCK_I)
        col_mask = cols < inner
        outer = rows // index_len
        j = rows % index_len
        raw = tl.load(index + j, mask=row_mask, other=0).to(tl.int32)
        idx = tl.where(raw < 0, raw + N, raw)
        valid_row = row_mask & (idx >= 0) & (idx < N)
        src_row = outer * N + idx
        mask2d = valid_row[:, None] & col_mask[None, :]
        src_off = src_row[:, None] * inner + cols[None, :]
        dst_off = rows[:, None] * inner + cols[None, :]
        val = tl.load(grad_out + src_off, mask=mask2d, other=0)
        tl.store(grad_src + dst_off, val, mask=mask2d)
        tl.store(grad_in + src_off, 0, mask=mask2d)


_ICB_PLANS = {}
_ICB_PLANS_MAX = 256

try:
    _get_current_stream = torch._C._accelerator_getStream
except AttributeError:

    def _get_current_stream(device_index):
        return torch.cuda.current_stream(device_index)


def _icb_pick_block(n, block_min, block_max):
    block = triton.next_power_of_2(max(block_min, n // _ICB_GRID_CAP))
    return min(block, block_max)


def _icb_build_runner(
    kernel, grid, tensors, scalars, constexprs, ptr_order, num_warps, device
):
    layout = [(param.is_constexpr, param.name) for param in kernel.params]
    args = [
        tensors[name] if name in tensors else scalars[name]
        for is_constexpr, name in layout
        if not is_constexpr
    ]
    ambient_device = torch.cuda.current_device()
    with torch_device_fn.device(device):
        compiled = kernel[grid](*args, num_warps=num_warps, **constexprs)
    needs_device_guard = ambient_device != device.index
    tail = []
    pointer_seen = 0
    for is_constexpr, name in layout:
        if is_constexpr:
            tail.append(constexprs[name])
        elif name in tensors:
            if name != ptr_order[pointer_seen]:
                raise ValueError("pointer argument order mismatch")
            pointer_seen += 1
        else:
            if pointer_seen != len(ptr_order):
                raise ValueError("pointer arguments must precede scalars")
            tail.append(scalars[name])
    grid3 = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
    return (
        compiled.run,
        compiled.function,
        compiled.packed_metadata,
        needs_device_guard,
        *grid3,
        tuple(tail),
    )


def _icb_build_plan(
    grad_output,
    index,
    grad_input,
    grad_src,
    shape,
    dim,
    index_len,
    numel,
    key,
    device,
):
    N = shape[dim]
    inner = 1
    for s in shape[dim + 1 :]:
        inner *= s
    outer = numel // (N * inner)

    dsm_cap = _ICB_DSM_BUDGET_BYTES // (2 * grad_output.element_size())
    copy_block = min(
        _icb_pick_block(numel, _ICB_COPY_BLOCK_MIN, _ICB_COPY_BLOCK_MAX), dsm_cap
    )
    copy_grid = (min(triton.cdiv(numel, copy_block), _ICB_MAX_GRID),)
    copy_runner = _icb_build_runner(
        _icb_copy_flat_kernel,
        copy_grid,
        {"grad_out": grad_output, "grad_in": grad_input},
        {"N": numel},
        {"BLOCK": copy_block},
        ("grad_out", "grad_in"),
        4,
        device,
    )

    if inner == 1:
        total_src = outer * index_len
        g_block = _icb_pick_block(
            total_src, _ICB_GATHER_FLAT_BLOCK_MIN, _ICB_BLOCK_J_MAX
        )
        g_grid = (min(triton.cdiv(total_src, g_block), _ICB_MAX_GRID),)
        gather_runner = _icb_build_runner(
            _icb_gather_zero_flat_kernel,
            g_grid,
            {
                "grad_out": grad_output,
                "grad_src": grad_src,
                "grad_in": grad_input,
                "index": index,
            },
            {"N": N, "index_len": index_len, "total_src": total_src},
            {"BLOCK": g_block},
            ("grad_out", "grad_src", "grad_in", "index"),
            2,
            device,
        )
    else:
        block_i = min(triton.next_power_of_2(inner), _ICB_BLOCK_I_MAX)
        block_r = 64 if inner <= 16 else 2
        n_inner_blocks = triton.cdiv(inner, block_i)
        total_rows = outer * index_len
        grid_x = min(
            _ICB_GRID_CAP,
            triton.cdiv(total_rows, block_r) * n_inner_blocks,
        )
        gather_runner = _icb_build_runner(
            _icb_gather_zero_rows_kernel,
            (grid_x,),
            {
                "grad_out": grad_output,
                "grad_src": grad_src,
                "grad_in": grad_input,
                "index": index,
            },
            {
                "N": N,
                "index_len": index_len,
                "inner": inner,
                "total_rows": total_rows,
                "n_inner_blocks": n_inner_blocks,
            },
            {"BLOCK_R": block_r, "BLOCK_I": block_i},
            ("grad_out", "grad_src", "grad_in", "index"),
            1,
            device,
        )
    plan = (copy_runner, gather_runner)
    if len(_ICB_PLANS) >= _ICB_PLANS_MAX:
        _ICB_PLANS.clear()
    _ICB_PLANS[key] = plan
    return plan


def _fused_index_copy_backward(grad_output, dim, index, shape, index_len, numel):
    src_shape = shape[:dim] + (index_len,) + shape[dim + 1 :]
    grad_input = torch.empty_like(grad_output)
    grad_src = grad_input.new_empty(src_shape)
    device = grad_output.device
    dev_index = device.index
    go_ptr = grad_output.data_ptr()
    idx_ptr = index.data_ptr()
    gi_ptr = grad_input.data_ptr()
    gs_ptr = grad_src.data_ptr()
    key = (
        shape,
        dim,
        index_len,
        grad_output.dtype,
        index.dtype,
        dev_index,
        go_ptr & 15,
        idx_ptr & 15,
        gi_ptr & 15,
        gs_ptr & 15,
    )
    plan = _ICB_PLANS.get(key)
    if plan is None:
        plan = _icb_build_plan(
            grad_output,
            index,
            grad_input,
            grad_src,
            shape,
            dim,
            index_len,
            numel,
            key,
            device,
        )
    c_run, c_fn, c_packed, c_guard, c_gx, c_gy, c_gz, c_tail = plan[0]
    g_run, g_fn, g_packed, _, g_gx, g_gy, g_gz, g_tail = plan[1]
    stream = _get_current_stream(dev_index).native_handle
    if c_guard:
        with torch_device_fn.device(device):
            c_run(
                c_gx,
                c_gy,
                c_gz,
                stream,
                c_fn,
                c_packed,
                None,
                None,
                None,
                go_ptr,
                gi_ptr,
                *c_tail,
            )
            g_run(
                g_gx,
                g_gy,
                g_gz,
                stream,
                g_fn,
                g_packed,
                None,
                None,
                None,
                go_ptr,
                gs_ptr,
                gi_ptr,
                idx_ptr,
                *g_tail,
            )
    else:
        c_run(
            c_gx,
            c_gy,
            c_gz,
            stream,
            c_fn,
            c_packed,
            None,
            None,
            None,
            go_ptr,
            gi_ptr,
            *c_tail,
        )
        g_run(
            g_gx,
            g_gy,
            g_gz,
            stream,
            g_fn,
            g_packed,
            None,
            None,
            None,
            go_ptr,
            gs_ptr,
            gi_ptr,
            idx_ptr,
            *g_tail,
        )
    return grad_input, grad_src


def index_copy_backward(grad_output, dim, index):
    """Backward of ``index_copy``.

    The copied rows are removed from the ``inp`` gradient, and the ``src``
    gradient gathers the output gradient at ``index``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_COPY_BACKWARD")
    shape = grad_output.shape
    idx_dtype = index.dtype
    if (
        grad_output.is_contiguous()
        and index.ndim == 1
        and index.is_contiguous()
        and (idx_dtype is torch.int64 or idx_dtype is torch.int32)
        and not grad_output.requires_grad
        and index.device == grad_output.device
    ):
        numel = grad_output.numel()
        index_len = index.numel()
        if 0 < numel < (1 << 31) and 0 < index_len and numel * index_len < (1 << 31):
            return _fused_index_copy_backward(
                grad_output, dim % len(shape), index, shape, index_len, numel
            )

    grad_input = index_fill(grad_output, dim, index, 0)
    grad_src = index_select(grad_output, dim, index)
    return grad_input, grad_src


class IndexCopyOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, src):
        ctx.dim = _check(inp, dim, index, src)
        ctx.index = index
        out = inp.clone()
        _scatter(out, ctx.dim, index, src)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        grad_input, grad_src = index_copy_backward(grad_output, ctx.dim, ctx.index)
        return grad_input, None, None, grad_src


def index_copy(inp, dim, index, src):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_COPY")
    return IndexCopyOpFunction.apply(inp, dim, index, src)


def index_copy_(inp, dim, index, src):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_COPY_")
    dim = _check(inp, dim, index, src)
    _scatter(inp, dim, index, src)
    return inp
