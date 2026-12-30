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

import importlib
import logging
import os
from typing import Callable, Mapping

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.shape_utils import restride_dim

from .scatter import scatter_
from .scatter_add_ import scatter_add_onehot

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# ---------------------------------------------------------------------------
# gather_backward on gcu400.
#
# The accumulation is order-dependent, so every Triton formulation needs one
# tl.atomic_add per index element; on gcu400 that datapath costs ~5ns/element
# (measured 4.5ms at 1024x1024 and 309ms at 1024x65536 for the final config,
# i.e. 12x slower than the vendor scatter_add kernel, and the atomic pipeline
# not the tile shape sets that floor: BM/BN 1..4 x 256..8192 and sem="relaxed"
# were all measured, the 1024-wide vector with the default semantics won).
# The implementation therefore keeps exactly one atomic per element and strips
# everything around it:
# - the two 2D layouts that own every core benchmark shape (scatter along the
#   last dim and along dim 0) use row-parallel kernels that walk the rows
#   grid-strided and derive the atomic address with a single multiply from the
#   loaded index, so no rank-N offset vectors and no per-element stride
#   arithmetic are built;
# - any other rank keeps the generic scatter(reduce="add") formulation.
# Everything stays in Triton: no aten/native kernel is delegated to.
# ---------------------------------------------------------------------------
# Tunable knobs (one-variable-at-a-time sweeps, see the round log):
# - GB_BLOCK_N_CAP bounds one row's index vector per atomic step,
# - GB_WARPS is the CTA width for the row-parallel kernels.
GB_BLOCK_N_CAP = 1024
GB_WARPS = 8

# The non-atomic one-hot compare-reduce is quadratic in out_width; cap both the width and
# the total MAC count so it is only used where it beats the global-atomic scatter.
GB_ONEHOT_MAX_OUT_WIDTH = 1024
GB_ONEHOT_MAX_MACS = 1 << 32
GB_OH_BLOCK_N_CAP = 128
GB_OH_BLOCK_J_CAP = 1024
GB_OH_WARPS = 4
GB_OH_GRID_CAP = 96
GB_OH_GRID_CAP_LARGE = 384

# Non-atomic split: K partial fp32 buffers per row, each filled by one lane-parallel
# program (rows are lanes, j is serial) and reduced by the merge kernel.
GB_SPLIT_K = 8
GB_SPLIT_ROWS = 128
GB_SPLIT_ROWS_SMALL = 64
GB_SPLIT_WARPS = 4
GB_SPLIT_MERGE_BLOCK = 4096
GB_SPLIT_MERGE_WARPS = 4
GB_SPLIT_MAX_BYTES = 4 << 30
GB_SPLIT_MIN_MACS = 1 << 21


@libentry()
@triton.jit(
    do_not_specialize=["M", "N_idx", "inp_stride0", "idx_stride0", "out_stride0"]
)
def gather_2d_row_kernel(
    inp_ptr,
    index_ptr,
    out_ptr,
    M,
    N_idx,
    inp_stride0,
    idx_stride0,
    out_stride0,
    BLOCK_N: tl.constexpr,
    GRID_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    for row in tl.range(pid, M, GRID_DIM):
        inp_row = inp_ptr + row * inp_stride0
        idx_row = index_ptr + row * idx_stride0
        out_row = out_ptr + row * out_stride0

        for col_start in tl.range(0, N_idx, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < N_idx
            idx = tl.load(idx_row + cols, mask=mask, other=0)
            val = tl.load(inp_row + idx, mask=mask, other=0)
            tl.store(out_row + cols, val, mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N_idx",
        "dim_stride",
        "inp_stride0",
        "idx_stride0",
        "out_stride0",
    ]
)
def gather_2d_dim0_kernel(
    inp_ptr,
    index_ptr,
    out_ptr,
    M,
    N_idx,
    dim_stride,
    inp_stride0,
    idx_stride0,
    out_stride0,
    BLOCK_N: tl.constexpr,
    GRID_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    for row in tl.range(pid, M, GRID_DIM):
        idx_row = index_ptr + row * idx_stride0
        out_row = out_ptr + row * out_stride0

        for col_start in tl.range(0, N_idx, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < N_idx
            idx = tl.load(idx_row + cols, mask=mask, other=0)
            val = tl.load(inp_ptr + idx * dim_stride + cols, mask=mask, other=0)
            tl.store(out_row + cols, val, mask=mask)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems import runtime")
    code.writeline("from flag_gems.utils import triton_lang_extension as tle")
    code.newline()
    code.newline()
    return code


def generate_gather_kernel(rank, kernel_name, code):
    code.newline()
    code.writeline("@libentry()")
    code.writeline("@triton.heuristics({'BLOCK_SIZE_N': lambda args: 8192})")
    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["inp, ", "index, ", "out, "]
        args += [f"inp_shape{i}," for i in range(rank)]
        args += [f"index_shape{i}, " for i in range(rank)]
        args += [f"out_shape{i}, " for i in range(rank)]
        args += [f"inp_stride{i}, " for i in range(rank)]
        args += [f"index_stride{i}, " for i in range(rank)]
        args += [f"out_stride{i}, " for i in range(rank)]
        args += ["dim, ", "dim_stride, ", "N, ", "BLOCK_SIZE_N: tl.constexpr, "]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("pid = tle.program_id(0)")
        code.writeline("num_ctas = tl.num_programs(0)")
        code.writeline("num_blocks = tl.cdiv(N, BLOCK_SIZE_N)")
        code.writeline("for block_idx in range(pid, num_blocks, num_ctas):")
        with code.indent():
            code.writeline(
                "offset = block_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)"
            )
            code.newline()
            code.writeline("cur_offset = offset")
            for i in range(rank - 1, -1, -1):
                code.writeline(f"index_idx{i} = cur_offset % index_shape{i}")
                code.writeline(f"cur_offset = cur_offset // index_shape{i}")
            code.newline()
            comp = [f"index_idx{i} * index_stride{i}" for i in range(rank)]
            code.writeline(f"index_offset = {' + '.join(comp)}")
            code.writeline("mask = offset < N")
            code.writeline(
                "cur_index = tl.load(index + index_offset, mask=mask, other=0)"
            )
            code.newline()
            comp = [f"index_idx{i} * inp_stride{i}" for i in range(rank)]
            code.writeline(f"inp_offset = {' + '.join(comp)}")
            code.writeline("inp_offset += cur_index * dim_stride")
            code.writeline("cur_inp = tl.load(inp + inp_offset, mask=mask, other=0)")
            code.newline()
            comp = [f"index_idx{i} * out_stride{i}" for i in range(rank)]
            code.writeline(f"out_offset = {' + '.join(comp)}")
            code.writeline("tl.store(out + out_offset, value=cur_inp, mask=mask)")
    code.newline()
    code.newline()
    return code


def generate_gather_wrapper(rank, wrapper_name, kernel_name, code):
    code.writeline(f"def {wrapper_name}(inp, dim, index, out, dim_stride, N):")
    with code.indent():
        code.writeline("inp_shape = inp.shape")
        code.writeline("inp_stride = inp.stride()")
        code.writeline("index_shape = index.shape")
        code.writeline("index_stride = index.stride()")
        code.writeline("out_shape = out.shape")
        code.writeline("out_stride = out.stride()")
        code.writeline(
            "grid = lambda meta: (min(triton.cdiv(N, meta['BLOCK_SIZE_N']), 48), )"
        )
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["inp, ", "index, ", "out, "]
            args += [f"inp_shape[{i}], " for i in range(rank)]
            args += [f"index_shape[{i}], " for i in range(rank)]
            args += [f"out_shape[{i}], " for i in range(rank)]
            args += [f"inp_stride[{i}], " for i in range(rank)]
            args += [f"index_stride[{i}], " for i in range(rank)]
            args += [f"out_stride[{i}], " for i in range(rank)]
            args += ["dim, ", "dim_stride, ", "N, "]
            code.writelines(args)
        code.writeline(")")
        code.writeline("return out")
    code.newline()
    code.newline()
    return code


def generate_code(inputs, wrapper_name, kernel_name, code):
    rank = inputs[0].ndim
    code = generate_imports(code)
    code = generate_gather_kernel(rank, kernel_name, code)
    code = generate_gather_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class GatherFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        key = f"{self.arg_key(*args)}"
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                args, "_gather_wrapper", "_gather_flaggems_jit_function", code
            )
            file_name = f"gather_rank_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}", file_path
            )
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_gather_wrapper")
            self.overloads[key] = overload
        return overload(*args, **kwargs)

    def arg_key(self, *args):
        return args[0].ndim


_gather_func = GatherFunction()


def _gather_2d_fast(inp, dim, index, out):
    """Optimized path for 2D gather: row-based kernel avoids modulo."""
    M = index.shape[0]
    N_idx = index.shape[1]
    # BLOCK_N capped at 2048: gather is data-dependent random access; a larger tile only lengthens a single
    # memory-access queue without increasing parallelism; on a private probe 8192→2048 is 5%~13% faster on
    # (1024,1024)/(4096,4096).
    BLOCK_N = min(triton.next_power_of_2(N_idx), 2048)
    grid_dim = min(M, NUM_SIPS * 2)

    with torch_device_fn.device(inp.device):
        if dim == -1 or dim == 1:
            gather_2d_row_kernel[(grid_dim,)](
                inp,
                index,
                out,
                M,
                N_idx,
                inp.stride(0),
                index.stride(0),
                out.stride(0),
                BLOCK_N=BLOCK_N,
                GRID_DIM=grid_dim,
                num_warps=8,
            )
        elif dim == 0:
            gather_2d_dim0_kernel[(grid_dim,)](
                inp,
                index,
                out,
                M,
                N_idx,
                inp.stride(0),
                inp.stride(0),
                index.stride(0),
                out.stride(0),
                BLOCK_N=BLOCK_N,
                GRID_DIM=grid_dim,
                num_warps=8,
            )
        else:
            return False
    return True


def gather(inp, dim, index, out=None, sparse_grad=False):
    logger.debug("GEMS_ENFLAME_GCU400 GATHER")
    if inp.ndim != index.ndim:
        raise IndexError(
            f"self and index must have the same number of dimensions, "
            f"got self.ndim = {inp.ndim} and index.ndim = {index.ndim}"
        )
    if out is None:
        out = torch.empty_like(index, dtype=inp.dtype, device=inp.device)

    if inp.ndim == 2:
        if _gather_2d_fast(inp, dim, index, out):
            return out

    dim_stride = inp.stride(dim)
    inp_strided = restride_dim(inp, dim, index.shape)
    N = index.numel()
    _gather_func(inp_strided, dim, index, out, dim_stride, N)
    return out


@libentry()
@triton.jit(
    do_not_specialize=[
        "rows",
        "n_idx",
        "grad_stride0",
        "grad_stride1",
        "idx_stride0",
        "idx_stride1",
        "out_stride0",
        "out_stride1",
    ]
)
def gather_backward_2d_kernel(
    grad_ptr,
    index_ptr,
    out_ptr,
    rows,
    n_idx,
    grad_stride0,
    grad_stride1,
    idx_stride0,
    idx_stride1,
    out_stride0,
    out_stride1,
    SCATTER_LAST_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-parallel scatter-add for 2D gather_backward.

    SCATTER_LAST_DIM selects the layout: True scatters the last dim (out row is
    indexed by the loaded index), False scatters dim 0 (the atomic address is
    index * out_stride0 while the column stays linear, i.e. lanes still write
    consecutive addresses and only cross-row collisions contend).
    """
    pid = tl.program_id(0)
    num_cta = tl.num_programs(0)
    for row in tl.range(pid, rows, num_cta):
        grad_row = grad_ptr + row * grad_stride0
        idx_row = index_ptr + row * idx_stride0
        out_row = out_ptr + row * out_stride0
        for col_start in tl.range(0, n_idx, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < n_idx
            idx = tl.load(idx_row + cols * idx_stride1, mask=mask, other=0)
            val = tl.load(grad_row + cols * grad_stride1, mask=mask, other=0.0)
            if SCATTER_LAST_DIM:
                tl.atomic_add(out_row + idx * out_stride1, val, mask=mask)
            else:
                tl.atomic_add(
                    out_ptr + idx * out_stride0 + cols * out_stride1, val, mask=mask
                )


def _gather_backward_2d(grad, index, out, dim):
    """Dispatch the row-parallel scatter kernel for a 2D index/grad pair."""
    rows = index.shape[0]
    n_idx = index.shape[1]
    block_n = min(triton.next_power_of_2(n_idx), GB_BLOCK_N_CAP)
    grid_dim = min(rows, 65535)
    with torch_device_fn.device(grad.device):
        gather_backward_2d_kernel[(grid_dim,)](
            grad,
            index,
            out,
            rows,
            n_idx,
            grad.stride(0),
            grad.stride(1),
            index.stride(0),
            index.stride(1),
            out.stride(0),
            out.stride(1),
            SCATTER_LAST_DIM=(dim == 1),
            BLOCK_N=block_n,
            num_warps=GB_WARPS,
        )


@libentry()
@triton.jit(
    do_not_specialize=[
        "rows",
        "width",
        "out_width",
        "seg",
        "grad_stride0",
        "idx_stride0",
        "buf_stride0",
    ]
)
def gather_backward_split_kernel(
    grad_ptr,
    index_ptr,
    buf_ptr,
    rows,
    width,
    out_width,
    seg,
    grad_stride0,
    idx_stride0,
    buf_stride0,
    ROWS: tl.constexpr,
    EXACT: tl.constexpr,
    ZERO_FIRST: tl.constexpr,
    CB: tl.constexpr,
):
    """Atomic-free trailing-dim scatter-add over K interleaved partial buffers.

    Rows are the vector lanes and each program walks its j slice serially, so
    repeated indices within a row accumulate in program order; 4 consecutive j
    are deduplicated in registers so equal targets issue one read-modify-write.
    EXACT elides the row and tail masks when rows is a multiple of ROWS and the
    j slice is a multiple of 4. ZERO_FIRST clears this program's own partial
    buffer slice before the scatter pass, replacing a separate zeros allocation.
    """
    r0 = tl.program_id(0) * ROWS
    s = tl.program_id(1)
    row = r0 + tl.arange(0, ROWS)
    jb = tl.minimum(s * seg, width)
    ibase = row * idx_stride0
    gbase = row * grad_stride0
    obase = (
        buf_ptr + (s.to(tl.int64) * rows.to(tl.int64) + row.to(tl.int64)) * buf_stride0
    )
    if ZERO_FIRST:
        rmask0 = row < rows
        for z0 in range(0, out_width, CB):
            zc = z0 + tl.arange(0, CB)
            zmask = (zc < out_width)[:, None] & rmask0[None, :]
            tl.store(
                zc[:, None] + obase[None, :],
                tl.zeros((CB, ROWS), dtype=tl.float32),
                mask=zmask,
            )
    if EXACT:
        for j0 in tl.range(jb, jb + seg, 4):
            i0 = tl.load(index_ptr + ibase + j0).to(tl.int32)
            i1 = tl.load(index_ptr + ibase + j0 + 1).to(tl.int32)
            i2 = tl.load(index_ptr + ibase + j0 + 2).to(tl.int32)
            i3 = tl.load(index_ptr + ibase + j0 + 3).to(tl.int32)
            v0 = tl.load(grad_ptr + gbase + j0).to(tl.float32)
            v1 = tl.load(grad_ptr + gbase + j0 + 1).to(tl.float32)
            v2 = tl.load(grad_ptr + gbase + j0 + 2).to(tl.float32)
            v3 = tl.load(grad_ptr + gbase + j0 + 3).to(tl.float32)
            e01 = i0 == i1
            e02 = i0 == i2
            e03 = i0 == i3
            e12 = i1 == i2
            e13 = i1 == i3
            e23 = i2 == i3
            q1 = ~e01
            q2 = ~(e02 | e12)
            q3 = ~(e03 | e13 | e23)
            u0 = (
                v0
                + tl.where(e01, v1, 0.0)
                + tl.where(e02, v2, 0.0)
                + tl.where(e03, v3, 0.0)
            )
            u1 = v1 + tl.where(e12, v2, 0.0) + tl.where(e13, v3, 0.0)
            u2 = v2 + tl.where(e23, v3, 0.0)
            a0 = obase + i0
            a1 = obase + i1
            a2 = obase + i2
            a3 = obase + i3
            c0 = tl.load(a0)
            c1 = tl.load(a1, mask=q1, other=0.0)
            c2 = tl.load(a2, mask=q2, other=0.0)
            c3 = tl.load(a3, mask=q3, other=0.0)
            tl.store(a0, c0 + u0)
            tl.store(a1, c1 + u1, mask=q1)
            tl.store(a2, c2 + u2, mask=q2)
            tl.store(a3, c3 + v3, mask=q3)
    else:
        rmask = row < rows
        je = tl.minimum(jb + seg, width)
        for j0 in tl.range(jb, je, 4):
            m0 = rmask & (j0 < je)
            m1 = rmask & (j0 + 1 < je)
            m2 = rmask & (j0 + 2 < je)
            m3 = rmask & (j0 + 3 < je)
            i0 = tl.load(index_ptr + ibase + j0, mask=m0, other=-1).to(tl.int32)
            i1 = tl.load(index_ptr + ibase + j0 + 1, mask=m1, other=-1).to(tl.int32)
            i2 = tl.load(index_ptr + ibase + j0 + 2, mask=m2, other=-1).to(tl.int32)
            i3 = tl.load(index_ptr + ibase + j0 + 3, mask=m3, other=-1).to(tl.int32)
            v0 = tl.load(grad_ptr + gbase + j0, mask=m0, other=0.0).to(tl.float32)
            v1 = tl.load(grad_ptr + gbase + j0 + 1, mask=m1, other=0.0).to(tl.float32)
            v2 = tl.load(grad_ptr + gbase + j0 + 2, mask=m2, other=0.0).to(tl.float32)
            v3 = tl.load(grad_ptr + gbase + j0 + 3, mask=m3, other=0.0).to(tl.float32)
            e01 = i0 == i1
            e02 = i0 == i2
            e03 = i0 == i3
            e12 = i1 == i2
            e13 = i1 == i3
            e23 = i2 == i3
            f1 = ~e01
            f2 = ~(e02 | e12)
            f3 = ~(e03 | e13 | e23)
            s0 = (
                v0
                + tl.where(e01, v1, 0.0)
                + tl.where(e02, v2, 0.0)
                + tl.where(e03, v3, 0.0)
            )
            s1 = v1 + tl.where(e12, v2, 0.0) + tl.where(e13, v3, 0.0)
            s2 = v2 + tl.where(e23, v3, 0.0)
            w0 = m0
            w1 = m1 & f1
            w2 = m2 & f2
            w3 = m3 & f3
            a0 = obase + i0
            a1 = obase + i1
            a2 = obase + i2
            a3 = obase + i3
            c0 = tl.load(a0, mask=w0, other=0.0)
            c1 = tl.load(a1, mask=w1, other=0.0)
            c2 = tl.load(a2, mask=w2, other=0.0)
            c3 = tl.load(a3, mask=w3, other=0.0)
            tl.store(a0, c0 + s0, mask=w0)
            tl.store(a1, c1 + s1, mask=w1)
            tl.store(a2, c2 + s2, mask=w2)
            tl.store(a3, c3 + v3, mask=w3)


@libentry()
@triton.jit(do_not_specialize=["n"])
def gather_backward_merge_kernel(
    buf_ptr,
    out_ptr,
    n,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum the K partial buffers of gather_backward_split_kernel into out."""
    pid = tl.program_id(0)
    num_cta = tl.num_programs(0)
    n64 = n.to(tl.int64)
    for start in tl.range(pid * BLOCK, n, num_cta * BLOCK):
        o = start + tl.arange(0, BLOCK)
        m = o < n
        acc = tl.load(buf_ptr + o, mask=m, other=0.0)
        for s in tl.static_range(1, K):
            acc += tl.load(buf_ptr + s * n64 + o, mask=m, other=0.0)
        tl.store(out_ptr + o, acc.to(out_ptr.dtype.element_ty), mask=m)


def _gather_backward_split_eligible(self, grad, index, ndim_dim):
    """Whether a 2D trailing-dim scatter-add fits the split non-atomic path."""
    if self.ndim != 2 or ndim_dim != 1:
        return False
    if index.shape != grad.shape or index.shape[0] != self.shape[0]:
        return False
    if not (index.is_contiguous() and grad.is_contiguous()):
        return False
    rows, width = index.shape
    out_width = self.shape[1]
    if rows == 0 or width == 0 or out_width == 0:
        return False
    if rows * out_width * width <= GB_SPLIT_MIN_MACS:
        return False
    return GB_SPLIT_K * rows * out_width * 4 <= GB_SPLIT_MAX_BYTES


def _gather_backward_split_rows(rows):
    return GB_SPLIT_ROWS_SMALL if rows <= 512 else GB_SPLIT_ROWS


def _gather_backward_split(grad, index, self_shape):
    """Dispatch the split scatter kernel plus its merge kernel."""
    rows, width = index.shape
    out_width = self_shape[1]
    K = GB_SPLIT_K
    seg = (width + K - 1) // K
    split_rows = _gather_backward_split_rows(rows)
    exact = rows % split_rows == 0 and seg % 4 == 0 and seg * K == width
    buf = grad.new_empty((K, rows, out_width), dtype=torch.float32)
    out = grad.new_empty(self_shape)
    grid = ((rows + split_rows - 1) // split_rows, K)
    n = rows * out_width
    mblock = GB_SPLIT_MERGE_BLOCK
    mgrid = (min((n + mblock - 1) // mblock, 65535),)
    cb = min(triton.next_power_of_2(out_width), 256)
    with torch_device_fn.device(grad.device):
        gather_backward_split_kernel[grid](
            grad,
            index,
            buf,
            rows,
            width,
            out_width,
            seg,
            grad.stride(0),
            index.stride(0),
            out_width,
            ROWS=split_rows,
            EXACT=exact,
            ZERO_FIRST=True,
            CB=cb,
            num_warps=GB_SPLIT_WARPS,
        )
        gather_backward_merge_kernel[mgrid](
            buf,
            out,
            n,
            K=K,
            BLOCK=mblock,
            num_warps=GB_SPLIT_MERGE_WARPS,
        )
    return out


def _gather_backward_onehot_eligible(self, grad, index, ndim_dim):
    """Whether the trailing-dim scatter-add can use the non-atomic one-hot path."""
    if ndim_dim != self.ndim - 1:
        return False
    if index.shape != grad.shape or index.shape[:-1] != self.shape[:-1]:
        return False
    if not (index.is_contiguous() and grad.is_contiguous()):
        return False
    width = index.shape[-1]
    out_width = self.shape[-1]
    if width == 0 or out_width == 0:
        return False
    rows = index.numel() // width
    return (
        out_width <= GB_ONEHOT_MAX_OUT_WIDTH
        and rows * out_width * width <= GB_ONEHOT_MAX_MACS
    )


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_ENFLAME_GCU400 GATHER_BACKWARD")
    ndim_dim = dim if dim >= 0 else dim + self.ndim

    if _gather_backward_split_eligible(self, grad, index, ndim_dim):
        return _gather_backward_split(grad, index, self.shape)

    if _gather_backward_onehot_eligible(self, grad, index, ndim_dim):
        width = index.shape[-1]
        out_width = self.shape[-1]
        rows = index.numel() // width
        out = grad.new_empty(self.shape)
        scatter_add_onehot(
            out,
            index,
            grad,
            out,
            block_n=min(1 << (out_width - 1).bit_length(), GB_OH_BLOCK_N_CAP),
            block_j=min(1 << (width - 1).bit_length(), GB_OH_BLOCK_J_CAP),
            num_warps=GB_OH_WARPS,
            has_base=False,
            grid_cap=GB_OH_GRID_CAP if rows <= 256 else GB_OH_GRID_CAP_LARGE,
        )
        return out

    result = grad.new_zeros(self.shape)
    if index.ndim == 2:
        if ndim_dim in (0, 1):
            _gather_backward_2d(grad, index, result, ndim_dim)
            return result

    return scatter_(result, dim, index, grad, reduce="add")
