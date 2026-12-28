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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import broadcasted_stride

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dense binary fast path (identical shape / dtype / contiguous).
#
# Measurements on GCU400 (48 SPs, torch-event) show the body is bandwidth
# bound: a pure copy kernel hits the same number for every dtype and for
# 48..384 CTAs, so the only lever is how much memory traffic each CTA keeps in
# flight. A 64KB-per-operand tile (16384 elements for fp32, 32768 for
# fp16/bf16) with num_warps=2 reaches the bandwidth ceiling on the 1G-element
# shapes, e.g. fp32 sub: 8.02ms (16KB tile, nw1) -> 4.57ms (64KB tile, nw2)
# with aten at 4.66ms; fp16: 4.28ms -> 2.28ms with aten at 2.31ms. The node's
# grid-stride loop absorbs the rounding, so the larger tile also stays at the
# ceiling on the 4.19M..16.7M element shapes (a 64KB tile never loses more than
# 1% there, and 128KB+ tiles do regress for fp32).
# ---------------------------------------------------------------------------
_DENSE_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID_SIZE = 48
# Per-tile byte budget (per operand). 64KB keeps enough outstanding loads to
# saturate the memory system with only 48 CTAs; 128KB regresses for fp32.
_TILE_BYTES = 65536
# The generic path stays balanced (and cheaper at the launch-latency floor) as
# long as its 65536-element tile fits in a single wave of 48 CTAs; only beyond
# that point does it round up to a duplicated grid-stride iteration.
_GENERIC_TILE_ELEMS = 65536
# Below this size one shape-matched tile (single CTA) beats the generic path
# at the launch-latency floor: (64,64) fp32 measures 4.9us with aten, 7.3us
# through the generic tile and 5.0us with the dense body.
_DENSE_FAST_MIN_NUMEL = 4096
# One wave of 48 generic tiles: from here on the dense grid-stride body wins on
# balance alone, so no shape-matched tile is used anymore.
_DENSE_WAVE_NUMEL = _MAX_GRID_SIZE * _GENERIC_TILE_ELEMS + 1
_DENSE_BWD_TILE_BYTES = 131072


@triton.jit
def _sub_dense_kernel(a_ptr, b_ptr, out_ptr, alpha, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Round-robin over tiles so that the last, possibly ragged, wave is at most
    # one tile per CTA instead of a full duplicated iteration.
    for block_start in range(pid * BLOCK, numel, num_progs * BLOCK):
        offsets = block_start + tl.arange(0, BLOCK)
        mask = offsets < numel
        lhs = tl.load(a_ptr + offsets, mask=mask)
        rhs = tl.load(b_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, lhs - rhs * alpha, mask=mask)


def _is_dense_pair(A, B):
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.dtype == B.dtype
        and A.dtype in _DENSE_FAST_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
        and _DENSE_FAST_MIN_NUMEL <= A.numel() < (1 << 31)
    )


def _launch_dense_sub(A, B, alpha, out):
    numel = A.numel()
    block = _TILE_BYTES // A.element_size()
    num_warps = 2
    if numel < _DENSE_WAVE_NUMEL:
        # Launch-floor sizes: one shape-matched tile is cheaper than a 64KB tile
        # with a nearly empty grid.
        block = max(256, min(block, triton.next_power_of_2(numel)))
        num_warps = 1 if block <= 4096 else 2
    num_tiles = triton.cdiv(numel, block)
    grid = (min(_MAX_GRID_SIZE, num_tiles),)
    with torch_device_fn.device(A.device.index):
        _sub_dense_kernel[grid](
            A, B, out, alpha, numel, BLOCK=block, num_warps=num_warps
        )
    return out


# Flat 1D generic path; GCU ND/block-pointer lowerings mis-handle broadcast transposed tiles.
_MAX_RANK = 5


def _pad_task_shape(shape, task_shape):
    if len(task_shape) > _MAX_RANK:
        raise NotImplementedError("sub supports up to rank 5")
    pad = _MAX_RANK - len(task_shape)
    return (1,) * pad + tuple(task_shape)


def _broadcast_strides(shape, stride, task_shape):
    bstride = broadcasted_stride(tuple(shape), tuple(stride), tuple(task_shape))
    pad = _MAX_RANK - len(task_shape)
    return (0,) * pad + tuple(bstride)


def _launch_grid(n_out, block):
    return (min(_MAX_GRID_SIZE, triton.cdiv(n_out, block)),)


def _choose_flat_block(n_out):
    return min(max(triton.next_power_of_2(n_out), 16), 4096)


@triton.jit(
    do_not_specialize=[
        "alpha",
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "as0",
        "as1",
        "as2",
        "as3",
        "as4",
        "bs0",
        "bs1",
        "bs2",
        "bs3",
        "bs4",
        "os0",
        "os1",
        "os2",
        "os3",
        "os4",
    ]
)
def _sub_generic_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    alpha,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    as0,
    as1,
    as2,
    as3,
    as4,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    os0,
    os1,
    os2,
    os3,
    os4,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        idx = offs
        c4 = idx % o4
        idx = idx // o4
        c3 = idx % o3
        idx = idx // o3
        c2 = idx % o2
        idx = idx // o2
        c1 = idx % o1
        idx = idx // o1
        c0 = idx
        aoff = c0 * as0 + c1 * as1 + c2 * as2 + c3 * as3 + c4 * as4
        boff = c0 * bs0 + c1 * bs1 + c2 * bs2 + c3 * bs3 + c4 * bs4
        ooff = c0 * os0 + c1 * os1 + c2 * os2 + c3 * os3 + c4 * os4
        a = tl.load(a_ptr + aoff, mask=mask)
        b = tl.load(b_ptr + boff, mask=mask)
        out = a - b * alpha
        tl.store(out_ptr + ooff, out.to(out_ptr.type.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "alpha",
        "scalar_val",
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "xs0",
        "xs1",
        "xs2",
        "xs3",
        "xs4",
        "os0",
        "os1",
        "os2",
        "os3",
        "os4",
    ]
)
def _sub_generic_scalar_kernel(
    x_ptr,
    out_ptr,
    alpha,
    scalar_val,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    os0,
    os1,
    os2,
    os3,
    os4,
    BLOCK: tl.constexpr,
    SCALAR_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        idx = offs
        c4 = idx % o4
        idx = idx // o4
        c3 = idx % o3
        idx = idx // o3
        c2 = idx % o2
        idx = idx // o2
        c1 = idx % o1
        idx = idx // o1
        c0 = idx
        xoff = c0 * xs0 + c1 * xs1 + c2 * xs2 + c3 * xs3 + c4 * xs4
        ooff = c0 * os0 + c1 * os1 + c2 * os2 + c3 * os3 + c4 * os4
        x = tl.load(x_ptr + xoff, mask=mask)
        if SCALAR_FIRST:
            out = scalar_val - x * alpha
        else:
            out = x - scalar_val * alpha
        tl.store(out_ptr + ooff, out.to(out_ptr.type.element_ty), mask=mask)


def _sub_tensor_tensor(A, B, alpha, out=None):
    task_shape = tuple(torch.broadcast_shapes(A.shape, B.shape))
    out_dtype = torch.result_type(A, B)
    if out is None:
        out = torch.empty(task_shape, dtype=out_dtype, device=A.device)
    n_out = out.numel()
    if n_out == 0:
        return out
    o_shape = _pad_task_shape(task_shape, task_shape)
    a_strides = _broadcast_strides(A.shape, A.stride(), task_shape)
    b_strides = _broadcast_strides(B.shape, B.stride(), task_shape)
    o_strides = _broadcast_strides(out.shape, out.stride(), task_shape)
    block = _choose_flat_block(n_out)
    grid = _launch_grid(n_out, block)
    with torch_device_fn.device(A.device):
        _sub_generic_kernel[grid](
            A,
            B,
            out,
            alpha,
            n_out,
            *o_shape,
            *a_strides,
            *b_strides,
            *o_strides,
            BLOCK=block,
            num_warps=4,
        )
    return out


def _sub_tensor_scalar(A, scalar, alpha, scalar_first, out=None):
    task_shape = tuple(A.shape)
    out_dtype = (
        torch.result_type(scalar, A) if scalar_first else torch.result_type(A, scalar)
    )
    if out is None:
        out = torch.empty(task_shape, dtype=out_dtype, device=A.device)
    n_out = out.numel()
    if n_out == 0:
        return out
    o_shape = _pad_task_shape(task_shape, task_shape)
    x_strides = _broadcast_strides(A.shape, A.stride(), task_shape)
    o_strides = _broadcast_strides(out.shape, out.stride(), task_shape)
    block = _choose_flat_block(n_out)
    grid = _launch_grid(n_out, block)
    with torch_device_fn.device(A.device):
        _sub_generic_scalar_kernel[grid](
            A,
            out,
            alpha,
            scalar,
            n_out,
            *o_shape,
            *x_strides,
            *o_strides,
            BLOCK=block,
            SCALAR_FIRST=scalar_first,
            num_warps=4,
        )
    return out


# Complex ops run in the float pair domain; GCU Triton and topsaten lack complex support.
_COMPLEX_REAL_DTYPES = {
    torch.complex32: torch.float16,
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
}


@triton.jit(
    do_not_specialize=[
        "alpha_r",
        "alpha_i",
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "as0",
        "as1",
        "as2",
        "as3",
        "as4",
        "bs0",
        "bs1",
        "bs2",
        "bs3",
        "bs4",
    ]
)
def _sub_complex_tt_kernel(
    ar_ptr,
    ai_ptr,
    br_ptr,
    bi_ptr,
    out_ptr,
    alpha_r,
    alpha_i,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    as0,
    as1,
    as2,
    as3,
    as4,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    BLOCK: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        idx = offs
        c4 = idx % o4
        idx = idx // o4
        c3 = idx % o3
        idx = idx // o3
        c2 = idx % o2
        idx = idx // o2
        c1 = idx % o1
        idx = idx // o1
        c0 = idx
        aoff = c0 * as0 + c1 * as1 + c2 * as2 + c3 * as3 + c4 * as4
        boff = c0 * bs0 + c1 * bs1 + c2 * bs2 + c3 * bs3 + c4 * bs4
        ar = tl.load(ar_ptr + aoff, mask=mask)
        ai = tl.load(ai_ptr + aoff, mask=mask)
        br = tl.load(br_ptr + boff, mask=mask)
        bi = tl.load(bi_ptr + boff, mask=mask)
        if HALF:
            pr = (br.to(tl.float32) * alpha_r - bi.to(tl.float32) * alpha_i).to(
                tl.float16
            )
            pi = (br.to(tl.float32) * alpha_i + bi.to(tl.float32) * alpha_r).to(
                tl.float16
            )
            real = ar - pr
            imag = ai - pi
        else:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
            real = ar - (br * alpha_r - bi * alpha_i)
            imag = ai - (br * alpha_i + bi * alpha_r)
        tl.store(out_ptr + offs * 2, real.to(out_ptr.type.element_ty), mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag.to(out_ptr.type.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "alpha_r",
        "alpha_i",
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "as0",
        "as1",
        "as2",
        "as3",
        "as4",
        "bs0",
        "bs1",
        "bs2",
        "bs3",
        "bs4",
    ]
)
def _sub_complex_rb_kernel(
    ar_ptr,
    ai_ptr,
    b_ptr,
    out_ptr,
    alpha_r,
    alpha_i,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    as0,
    as1,
    as2,
    as3,
    as4,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    BLOCK: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        idx = offs
        c4 = idx % o4
        idx = idx // o4
        c3 = idx % o3
        idx = idx // o3
        c2 = idx % o2
        idx = idx // o2
        c1 = idx % o1
        idx = idx // o1
        c0 = idx
        aoff = c0 * as0 + c1 * as1 + c2 * as2 + c3 * as3 + c4 * as4
        boff = c0 * bs0 + c1 * bs1 + c2 * bs2 + c3 * bs3 + c4 * bs4
        ar = tl.load(ar_ptr + aoff, mask=mask)
        ai = tl.load(ai_ptr + aoff, mask=mask)
        b = tl.load(b_ptr + boff, mask=mask)
        if HALF:
            pr = (b.to(tl.float32) * alpha_r).to(tl.float16)
            pi = (b.to(tl.float32) * alpha_i).to(tl.float16)
            real = ar - pr
            imag = ai - pi
        else:
            ar = ar.to(tl.float32)
            ai = ai.to(tl.float32)
            b = b.to(tl.float32)
            real = ar - b * alpha_r
            imag = ai - b * alpha_i
        tl.store(out_ptr + offs * 2, real.to(out_ptr.type.element_ty), mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag.to(out_ptr.type.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "alpha_r",
        "alpha_i",
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "as0",
        "as1",
        "as2",
        "as3",
        "as4",
        "bs0",
        "bs1",
        "bs2",
        "bs3",
        "bs4",
    ]
)
def _sub_complex_ra_kernel(
    a_ptr,
    br_ptr,
    bi_ptr,
    out_ptr,
    alpha_r,
    alpha_i,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    as0,
    as1,
    as2,
    as3,
    as4,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    BLOCK: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        idx = offs
        c4 = idx % o4
        idx = idx // o4
        c3 = idx % o3
        idx = idx // o3
        c2 = idx % o2
        idx = idx // o2
        c1 = idx % o1
        idx = idx // o1
        c0 = idx
        aoff = c0 * as0 + c1 * as1 + c2 * as2 + c3 * as3 + c4 * as4
        boff = c0 * bs0 + c1 * bs1 + c2 * bs2 + c3 * bs3 + c4 * bs4
        a = tl.load(a_ptr + aoff, mask=mask)
        br = tl.load(br_ptr + boff, mask=mask)
        bi = tl.load(bi_ptr + boff, mask=mask)
        if HALF:
            pr = (br.to(tl.float32) * alpha_r - bi.to(tl.float32) * alpha_i).to(
                tl.float16
            )
            pi = (br.to(tl.float32) * alpha_i + bi.to(tl.float32) * alpha_r).to(
                tl.float16
            )
            real = a - pr
            imag = -pi
        else:
            a = a.to(tl.float32)
            br = br.to(tl.float32)
            bi = bi.to(tl.float32)
            real = a - (br * alpha_r - bi * alpha_i)
            imag = -(br * alpha_i + bi * alpha_r)
        tl.store(out_ptr + offs * 2, real.to(out_ptr.type.element_ty), mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag.to(out_ptr.type.element_ty), mask=mask)


def _sub_complex_forward(A, B, alpha):
    result_dtype = torch.result_type(A, B)
    real_dtype = _COMPLEX_REAL_DTYPES.get(result_dtype)
    if real_dtype is None:
        real_dtype = torch.empty((), dtype=result_dtype).real.dtype
    device = A.device if isinstance(A, torch.Tensor) else B.device
    a_complex = (isinstance(A, torch.Tensor) and A.is_complex()) or isinstance(
        A, complex
    )
    b_complex = (isinstance(B, torch.Tensor) and B.is_complex()) or isinstance(
        B, complex
    )

    def as_operand(value, is_complex):
        if isinstance(value, torch.Tensor):
            if is_complex:
                if value.dtype != result_dtype:
                    value = value.to(result_dtype)
                return torch.view_as_real(value)
            if value.dtype != real_dtype:
                value = value.to(real_dtype)
            return value
        dtype = result_dtype if is_complex else real_dtype
        scalar = complex(value) if is_complex else value
        value = torch.tensor(scalar, dtype=dtype, device=device)
        return torch.view_as_real(value) if is_complex else value

    A = as_operand(A, a_complex)
    B = as_operand(B, b_complex)
    shape = torch.broadcast_shapes(
        A.shape[:-1] if a_complex else A.shape,
        B.shape[:-1] if b_complex else B.shape,
    )
    out = torch.empty((*shape, 2), dtype=real_dtype, device=device)
    n_out = math.prod(shape)
    if n_out == 0:
        return torch.view_as_complex(out)
    alpha = complex(alpha)
    o_shape = _pad_task_shape(shape, shape)
    block = _choose_flat_block(n_out)
    grid = _launch_grid(n_out, block)
    with torch_device_fn.device(device):
        if a_complex and b_complex:
            ar = A[..., 0]
            ai = A[..., 1]
            br = B[..., 0]
            bi = B[..., 1]
            a_strides = _broadcast_strides(ar.shape, ar.stride(), shape)
            b_strides = _broadcast_strides(br.shape, br.stride(), shape)
            _sub_complex_tt_kernel[grid](
                ar,
                ai,
                br,
                bi,
                out,
                alpha.real,
                alpha.imag,
                n_out,
                *o_shape,
                *a_strides,
                *b_strides,
                BLOCK=block,
                HALF=real_dtype == torch.float16,
                num_warps=4,
            )
        elif a_complex:
            ar = A[..., 0]
            ai = A[..., 1]
            a_strides = _broadcast_strides(ar.shape, ar.stride(), shape)
            b_strides = _broadcast_strides(B.shape, B.stride(), shape)
            _sub_complex_rb_kernel[grid](
                ar,
                ai,
                B,
                out,
                alpha.real,
                alpha.imag,
                n_out,
                *o_shape,
                *a_strides,
                *b_strides,
                BLOCK=block,
                HALF=real_dtype == torch.float16,
                num_warps=4,
            )
        else:
            br = B[..., 0]
            bi = B[..., 1]
            a_strides = _broadcast_strides(A.shape, A.stride(), shape)
            b_strides = _broadcast_strides(br.shape, br.stride(), shape)
            _sub_complex_ra_kernel[grid](
                A,
                br,
                bi,
                out,
                alpha.real,
                alpha.imag,
                n_out,
                *o_shape,
                *a_strides,
                *b_strides,
                BLOCK=block,
                HALF=real_dtype == torch.float16,
                num_warps=4,
            )
    return torch.view_as_complex(out)


@triton.jit(
    do_not_specialize=[
        "n_out",
        "o0",
        "o1",
        "o2",
        "o3",
        "o4",
        "e0",
        "e1",
        "e2",
        "e3",
        "e4",
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "mr",
        "mi",
    ]
)
def _sub_backward_reduce_kernel(
    grad_ptr,
    out_ptr,
    n_out,
    o0,
    o1,
    o2,
    o3,
    o4,
    e0,
    e1,
    e2,
    e3,
    e4,
    s0,
    s1,
    s2,
    s3,
    s4,
    mr,
    mi,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
    GRAD_COMPLEX: tl.constexpr,
    OUT_COMPLEX: tl.constexpr,
    DENSE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if DENSE:
        if EVEN:
            for base in range(pid * BLOCK, n_out, num_progs * BLOCK):
                offs = base + tl.arange(0, BLOCK)
                g = tl.load(grad_ptr + offs)
                if SCALE:
                    out = (g.to(tl.float32) * mr).to(out_ptr.type.element_ty)
                else:
                    out = g.to(out_ptr.type.element_ty)
                tl.store(out_ptr + offs, out)
        else:
            for base in range(pid * BLOCK, n_out, num_progs * BLOCK):
                offs = base + tl.arange(0, BLOCK)
                mask = offs < n_out
                g = tl.load(grad_ptr + offs, mask=mask, other=0.0)
                if SCALE:
                    out = (g.to(tl.float32) * mr).to(out_ptr.type.element_ty)
                else:
                    out = g.to(out_ptr.type.element_ty)
                tl.store(out_ptr + offs, out, mask=mask)
    else:
        for base in range(pid * BLOCK, n_out, num_progs * BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < n_out
            idx = offs
            c4 = idx % o4
            idx = idx // o4
            c3 = idx % o3
            idx = idx // o3
            c2 = idx % o2
            idx = idx // o2
            c1 = idx % o1
            idx = idx // o1
            c0 = idx
            r_total = e0 * e1 * e2 * e3 * e4
            acc_r = tl.zeros((BLOCK,), tl.float32)
            acc_i = tl.zeros((BLOCK,), tl.float32)
            for k in range(0, r_total):
                kk = k
                r4 = kk % e4
                kk = kk // e4
                r3 = kk % e3
                kk = kk // e3
                r2 = kk % e2
                kk = kk // e2
                r1 = kk % e1
                kk = kk // e1
                r0 = kk
                off = (
                    (c0 * e0 + r0) * s0
                    + (c1 * e1 + r1) * s1
                    + (c2 * e2 + r2) * s2
                    + (c3 * e3 + r3) * s3
                    + (c4 * e4 + r4) * s4
                )
                if GRAD_COMPLEX:
                    gr = tl.load(grad_ptr + off * 2, mask=mask, other=0.0)
                    gi = tl.load(grad_ptr + off * 2 + 1, mask=mask, other=0.0)
                else:
                    gr = tl.load(grad_ptr + off, mask=mask, other=0.0)
                    gi = tl.zeros((BLOCK,), tl.float32)
                acc_r += gr.to(tl.float32)
                acc_i += gi.to(tl.float32)
            if SCALE:
                out_r = acc_r * mr - acc_i * mi
                out_i = acc_r * mi + acc_i * mr
            else:
                out_r = acc_r
                out_i = acc_i
            if OUT_COMPLEX:
                tl.store(
                    out_ptr + offs * 2, out_r.to(out_ptr.type.element_ty), mask=mask
                )
                tl.store(
                    out_ptr + offs * 2 + 1, out_i.to(out_ptr.type.element_ty), mask=mask
                )
            else:
                tl.store(out_ptr + offs, out_r.to(out_ptr.type.element_ty), mask=mask)


def _choose_dense_bwd_launch(n_out, itemsize):
    block = _DENSE_BWD_TILE_BYTES // itemsize
    if n_out < _DENSE_WAVE_NUMEL:
        block = max(256, min(block, triton.next_power_of_2(n_out)))
    if block <= 4096 and n_out < _DENSE_WAVE_NUMEL:
        num_warps = 2
    else:
        num_warps = 4
    return block, num_warps


def _is_dense_bwd(grad_output, shape, out_dtype):
    return (
        not grad_output.is_complex()
        and not out_dtype.is_complex
        and grad_output.dtype == out_dtype
        and out_dtype in _DENSE_FAST_DTYPES
        and tuple(grad_output.shape) == tuple(shape)
        and grad_output.is_contiguous()
    )


def _reduce_sub_grad(grad_output, shape, out_dtype, alpha):
    grad_complex = grad_output.is_complex()
    out_complex = out_dtype.is_complex
    scale = alpha is not None
    alpha_value = complex(alpha) if scale else complex(1.0, 0.0)
    if scale:
        mr = -alpha_value.real
        mi = alpha_value.imag
    else:
        mr, mi = 1.0, 0.0
    if (
        not scale
        and not grad_complex
        and not out_complex
        and grad_output.dtype == out_dtype
        and tuple(grad_output.shape) == tuple(shape)
        and grad_output.is_contiguous()
    ):
        return grad_output
    out = torch.empty(shape, dtype=out_dtype, device=grad_output.device)
    n_out = out.numel()
    if n_out == 0:
        return out
    rank_g = len(grad_output.shape)
    rank_o = len(shape)
    if rank_g > _MAX_RANK or rank_o > _MAX_RANK:
        raise NotImplementedError("sub backward supports up to rank 5")
    dense = _is_dense_bwd(grad_output, shape, out_dtype)
    if dense:
        block, num_warps = _choose_dense_bwd_launch(n_out, out.element_size())
        grid = _launch_grid(n_out, block)
        with torch_device_fn.device(grad_output.device):
            _sub_backward_reduce_kernel[grid](
                grad_output,
                out,
                n_out,
                n_out,
                n_out,
                n_out,
                n_out,
                n_out,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                mr,
                mi,
                BLOCK=block,
                SCALE=scale,
                GRAD_COMPLEX=False,
                OUT_COMPLEX=False,
                DENSE=True,
                EVEN=(n_out % block) == 0,
                num_warps=num_warps,
            )
        return out
    grad_view = torch.view_as_real(grad_output) if grad_complex else grad_output
    out_view = torch.view_as_real(out) if out_complex else out
    pad_g = _MAX_RANK - rank_g
    pad_o = _MAX_RANK - rank_o
    g_shape = (1,) * pad_g + tuple(grad_output.shape)
    o_shape = (1,) * pad_o + tuple(shape)
    g_strides = (0,) * pad_g + tuple(grad_output.stride())
    e = tuple(g_shape[i] // o_shape[i] for i in range(_MAX_RANK))
    block = _choose_flat_block(n_out)
    grid = _launch_grid(n_out, block)
    with torch_device_fn.device(grad_output.device):
        _sub_backward_reduce_kernel[grid](
            grad_view,
            out_view,
            n_out,
            *o_shape,
            *e,
            *g_strides,
            mr,
            mi,
            BLOCK=block,
            SCALE=scale,
            GRAD_COMPLEX=grad_complex,
            OUT_COMPLEX=out_complex,
            DENSE=False,
            EVEN=False,
            num_warps=4,
        )
    return out


class _Sub(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, alpha):
        ctx.alpha = alpha
        ctx.a_is_tensor = isinstance(A, torch.Tensor)
        ctx.b_is_tensor = isinstance(B, torch.Tensor)
        if ctx.a_is_tensor:
            ctx.a_shape, ctx.a_dtype = A.shape, A.dtype
        if ctx.b_is_tensor:
            ctx.b_shape, ctx.b_dtype = B.shape, B.dtype
        return _sub_forward(A, B, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        grad_A = grad_B = None
        if ctx.a_is_tensor and ctx.needs_input_grad[0]:
            grad_A = _reduce_sub_grad(grad_output, ctx.a_shape, ctx.a_dtype, None)
        if ctx.b_is_tensor and ctx.needs_input_grad[1]:
            grad_B = _reduce_sub_grad(grad_output, ctx.b_shape, ctx.b_dtype, ctx.alpha)
        return grad_A, grad_B, None


_ALPHA_MUST_NOT_BE_FLOAT = (
    "For integral input tensors, argument alpha must not be a floating point number."
)


def _check_float_alpha(alpha, a, b):
    """Mirror aten's alpha contract for integral results.

    ``sub_check`` in aten rejects *any* floating point alpha once the result
    dtype is integral (``alpha=1.0``/``2.0`` included, not just fractional
    ones), using this exact wording; the shared ``validate_alpha`` reports a
    different message, so the backend restates the aten text here.  Bool is
    skipped on purpose: the bool-operand NotImplementedError wins in aten even
    when alpha is fractional, and ``validate_alpha`` raises it first.
    """
    if not isinstance(alpha, float):
        return
    dtype = torch.result_type(a, b)
    if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
        return
    raise RuntimeError(_ALPHA_MUST_NOT_BE_FLOAT)


def _sub_forward(A, B, alpha):
    a_tensor = isinstance(A, torch.Tensor)
    b_tensor = isinstance(B, torch.Tensor)
    a_complex = (a_tensor and A.is_complex()) or isinstance(A, complex)
    b_complex = (b_tensor and B.is_complex()) or isinstance(B, complex)
    if a_complex or b_complex:
        if not a_tensor and not b_tensor:
            return torch.tensor(A - B * alpha)
        return _sub_complex_forward(A, B, alpha)
    if a_tensor and b_tensor:
        if _is_dense_pair(A, B):
            return _launch_dense_sub(A, B, alpha, torch.empty_like(A))
        return _sub_tensor_tensor(A, B, alpha)
    if a_tensor:
        return _sub_tensor_scalar(A, B, alpha, scalar_first=False)
    if b_tensor:
        return _sub_tensor_scalar(B, A, alpha, scalar_first=True)
    return torch.tensor(A - B * alpha)


def sub(A, B, *, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 SUB")
    from flag_gems.utils.arithmetic_contracts import (
        normalize_binary_devices,
        validate_alpha,
    )

    _check_float_alpha(alpha, A, B)
    validate_alpha(A, B, alpha, subtract=True)
    A, B = normalize_binary_devices(A, B)
    if torch.is_grad_enabled() and (
        (isinstance(A, torch.Tensor) and A.requires_grad)
        or (isinstance(B, torch.Tensor) and B.requires_grad)
    ):
        return _Sub.apply(A, B, alpha)
    return _sub_forward(A, B, alpha)


def sub_(A, B, *, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 SUB_")
    from flag_gems.utils.arithmetic_contracts import (
        normalize_binary_devices,
        validate_alpha,
    )

    _check_float_alpha(alpha, A, B)
    validate_alpha(A, B, alpha, inplace=True, subtract=True)
    A, B = normalize_binary_devices(A, B, inplace=True)
    if isinstance(B, torch.Tensor):
        if A.is_complex() or B.is_complex():
            A.copy_(_sub_complex_forward(A, B, alpha))
            return A
        if _is_dense_pair(A, B):
            return _launch_dense_sub(A, B, alpha, A)
        return _sub_tensor_tensor(A, B, alpha, out=A)
    else:
        if A.is_complex() or isinstance(B, complex):
            A.copy_(_sub_complex_forward(A, B, alpha))
            return A
        return _sub_tensor_scalar(A, B, alpha, scalar_first=False, out=A)
