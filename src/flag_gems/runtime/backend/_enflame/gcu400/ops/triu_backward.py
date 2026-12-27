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

"""Backward kernel for ``triu`` (enflame GCU400 copy)."""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# GCU caps every grid axis at 65535, so the folded tile grid is clamped and
# strided across programs inside the kernel.
_MAX_GRID_X = 65535

_shared = importlib.import_module("flag_gems.ops.triu_backward")


def _pad7(seq, pad):
    out = list(seq)
    while len(out) < 7:
        out.append(pad)
    return out


_MAX_LEADING_DIMS = 7


@triton.jit
def _triu_bwd_rows_kernel(
    g_ptr,
    o_ptr,
    M,
    N,
    DIAG,
    R,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_C: tl.constexpr,
    I64: tl.constexpr,
):
    pid_start = tl.program_id(0)
    pid_step = tl.num_programs(0)
    total = NUM_C * ((R + ROWS - 1) // ROWS)
    for pid in range(pid_start, total, pid_step):
        pid_c = pid % NUM_C
        pid_r = pid // NUM_C

        c0 = pid_c * BLOCK_N
        c1 = c0 + BLOCK_N
        cols = c0 + tl.arange(0, BLOCK_N)
        if I64:
            cols = cols.to(tl.int64)
        cin = c1 <= N

        r0 = pid_r * ROWS
        for k in tl.static_range(ROWS):
            r = r0 + k
            if r < R:
                i = r % M
                lo = i + DIAG
                lo = tl.minimum(tl.maximum(lo, 0), N)
                if I64:
                    off = r.to(tl.int64) * N + cols
                else:
                    off = r * N + cols
                if c1 <= lo:
                    z = tl.zeros([BLOCK_N], dtype=o_ptr.dtype.element_ty)
                    if cin:
                        tl.store(o_ptr + off, z)
                    else:
                        tl.store(o_ptr + off, z, mask=cols < N)
                elif c0 >= lo:
                    if cin:
                        tl.store(o_ptr + off, tl.load(g_ptr + off))
                    else:
                        m = cols < N
                        tl.store(
                            o_ptr + off,
                            tl.load(g_ptr + off, mask=m, other=0),
                            mask=m,
                        )
                else:
                    m = cols < N
                    mm = m & (cols >= lo)
                    tl.store(
                        o_ptr + off,
                        tl.load(g_ptr + off, mask=mm, other=0),
                        mask=m,
                    )


@triton.jit
def _triu_bwd_strided_kernel(
    g_ptr,
    o_ptr,
    M,
    N,
    DIAG,
    R,
    SROW,
    SCOL,
    SH0,
    SH1,
    SH2,
    SH3,
    SH4,
    SH5,
    SH6,
    ST0,
    ST1,
    ST2,
    ST3,
    ST4,
    ST5,
    ST6,
    NDIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_C: tl.constexpr,
):
    pid_start = tl.program_id(0)
    pid_step = tl.num_programs(0)
    total = R * NUM_C
    sh = [SH0, SH1, SH2, SH3, SH4, SH5, SH6]
    st = [ST0, ST1, ST2, ST3, ST4, ST5, ST6]
    for pid in range(pid_start, total, pid_step):
        pid_r = (pid // NUM_C).to(tl.int64)
        pid_c = (pid % NUM_C).to(tl.int64)

        i = pid_r % M
        rem = pid_r // M
        base = i * SROW

        for d in tl.static_range(NDIM - 2, 0, -1):
            idx = rem % sh[d - 1]
            rem = rem // sh[d - 1]
            base = base + idx * st[d - 1]

        cols = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
        inb = cols < N
        m = inb & ((cols - i) >= DIAG)
        val = tl.load(g_ptr + base + cols * SCOL, mask=m, other=0)
        tl.store(o_ptr + pid_r * N + cols, val, mask=inb)


def _launch_rows(g, out, M, N, diag, R, n_elem, n_sm):
    block_n, rows, warps = _shared._plan(n_elem, N, R, n_sm)
    num_c = triton.cdiv(N, block_n)
    grid = (min(num_c * triton.cdiv(R, rows), _MAX_GRID_X),)
    with torch_device_fn.device(g.device):
        _shared._triu_bwd_rows_kernel[grid](
            g,
            out,
            M,
            N,
            diag,
            R,
            ROWS=rows,
            BLOCK_N=block_n,
            NUM_C=num_c,
            I64=n_elem > 2**31,
            num_warps=warps,
            num_stages=1,
        )


def triu_backward(
    grad_output: torch.Tensor, self: torch.Tensor, diagonal: int = 0
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 TRIU_BACKWARD")
    g = grad_output
    shape = tuple(g.shape)
    if len(shape) < 2:
        raise RuntimeError("triu: input tensor must have at least 2 dimensions")
    n_elem = g.numel()
    out = torch.empty(shape, dtype=g.dtype, device=g.device)
    if n_elem == 0:
        return out

    N = shape[-1]
    M = shape[-2]
    diag = int(diagonal)
    R = n_elem // N
    n_sm = _shared._num_sm(g.device)

    if g.is_contiguous():
        _launch_rows(g, out, M, N, diag, R, n_elem, n_sm)
        return out

    stride = g.stride()
    srow = stride[-2]
    scol = stride[-1]
    if len(shape) - 2 > _MAX_LEADING_DIMS:
        dense = g.contiguous()
        _launch_rows(dense, out, M, N, diag, R, n_elem, n_sm)
        return out

    shp = _pad7(shape[:-2], 1)
    std = _pad7(stride[:-2], 0)
    block_n, _, warps = _shared._plan(n_elem, N, R, n_sm)
    num_c = triton.cdiv(N, block_n)
    grid = (min(R * num_c, _MAX_GRID_X),)
    with torch_device_fn.device(g.device):
        _shared._triu_bwd_strided_kernel[grid](
            g,
            out,
            M,
            N,
            diag,
            R,
            srow,
            scol,
            *shp,
            *std,
            NDIM=len(shape),
            BLOCK_N=block_n,
            NUM_C=num_c,
            num_warps=warps,
            num_stages=1,
        )
    return out


# Keep the generic module attributes in sync so the direct
# ``flag_gems.ops.triu_backward`` entry resolves the gcu400 implementation and
# its kernels (tests spy on that module path).
_shared.triu_backward = triu_backward
_shared._triu_bwd_rows_kernel = _triu_bwd_rows_kernel
_shared._triu_bwd_strided_kernel = _triu_bwd_strided_kernel

import flag_gems.ops as _flag_gems_ops_module  # noqa: E402

_flag_gems_ops_module.triu_backward = triu_backward
del _flag_gems_ops_module
