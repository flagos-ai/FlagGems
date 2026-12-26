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

"""GCU400-specific mv: two-arm dispatch of a row kernel (large N) + 1D row-stream kernel (small N), no autotune.

GCU400 measured tiers (L600/48 slot, DSM 917504B, each block <=448KB for 2 blocks/SPC residency):
- num_warps=1 (the nw1 watershed for in-tile axis=1 reduction, nw>=2 regresses 1.7~3.3x);
- NUM_M_ITERS constexpr static unrolling (dynamic range loop -19%);
- b addressed by direct index (LICM can hoist it out of the row-block loop, -19%), no fp32 pre-cast of a/b
  (native FMA into fp32 acc halves DSM traffic, -11%);
- BN*BM <= 32768 elem (nocast dsm ~196KB): exceeding it degrades concurrency (BN64*BM1024 measured 3.6x regression);
- small N (<=SMALL_N_MAX) has too few rows to fill the grid, so use the 1D row-stream kernel (N=1 measured 1.37x).
"""

import logging

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver as _triton_driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Compiled launcher handles keyed by every factor Triton specialises on; the
# tensors and scalars are still passed fresh on each call.
_MV_BACKWARD_LAUNCH_CACHE = {}
_MV_BACKWARD_LAUNCH_CACHE_MAX = 256


def _launch_cached(cache_key, build, grid_x, args):
    runtime = knobs.runtime
    if runtime.launch_enter_hook.calls or runtime.launch_exit_hook.calls:
        return False
    entry = _MV_BACKWARD_LAUNCH_CACHE.get(cache_key)
    if entry is None:
        entry = build()
        if entry is None:
            return False
        if len(_MV_BACKWARD_LAUNCH_CACHE) >= _MV_BACKWARD_LAUNCH_CACHE_MAX:
            _MV_BACKWARD_LAUNCH_CACHE.clear()
        _MV_BACKWARD_LAUNCH_CACHE[cache_key] = entry
    run, function, packed = entry
    driver = _triton_driver.active
    stream = driver.get_current_stream(driver.get_current_device())
    run(grid_x, 1, 1, stream, function, packed, None, None, None, *args)
    return True


def _inner_compiled(compiled):
    inner = compiled[0] if isinstance(compiled, tuple) else compiled
    if inner is None:
        return None
    return (inner.run, inner.function, inner.packed_metadata)


NUM_SIPS = 48
BLOCK_N = 32
BLOCK_M = 1024
SMALL_N_MAX = 128
# The row kernel unrolls every m-chunk statically, so its DSM demand grows with
# the chunk count (one [BLOCK_N, BLOCK_M] tile per chunk): 64 chunks (=K 65536)
# need 917632B and fail to compile against the 917504B limit, and a runtime loop
# instead measures 7979us vs 227us for aten. Above this chunk count the 1D
# row-stream kernel takes over with a 4096-wide chunk (measured 183us).
_ROW_STREAM_CHUNK_LIMIT = 8
_ROW_STREAM_BLOCK_M = 4096


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def mv_kernel(
    A,
    B,
    C,
    N,
    M,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_M: tl.constexpr,
    NUM_M_ITERS: tl.constexpr,
):
    num_programs = tl.num_programs(0)
    if EVEN_N:
        num_row_blocks = N // BLOCK_N
    else:
        num_row_blocks = (N + BLOCK_N - 1) // BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    for row_block in tl.range(tl.program_id(0), num_row_blocks, num_programs):
        row_index = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
        if EVEN_N and EVEN_M:
            A_ptrs = A + row_index[:, None] * stride_an + offs_m[None, :] * stride_am
            acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for it in tl.static_range(NUM_M_ITERS):
                a = tl.load(A_ptrs)
                b = tl.load(B + it * BLOCK_M * stride_bm + offs_m * stride_bm)
                acc += a * b
                A_ptrs += BLOCK_M * stride_am
            out = tl.sum(acc, axis=1)
            tl.store(C + row_index * stride_cn, out)
        else:
            offset_n = row_index[:, None]
            m_off = offs_m[None, :]
            n_mask = offset_n < N
            A_ptrs = A + offset_n * stride_an + m_off * stride_am
            acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for it in tl.static_range(NUM_M_ITERS):
                m_mask = it * BLOCK_M + m_off < M
                a = tl.load(A_ptrs, mask=n_mask & m_mask, other=0.0)
                b = tl.load(
                    B + it * BLOCK_M * stride_bm + offs_m * stride_bm,
                    mask=it * BLOCK_M + offs_m < M,
                    other=0.0,
                )
                acc += a * b
                A_ptrs += BLOCK_M * stride_am
            out = tl.sum(acc, axis=1)
            tl.store(C + row_index * stride_cn, out, mask=row_index < N)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def mv_kernel_small(
    A,
    B,
    C,
    N,
    M,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    NUM_M_ITERS: tl.constexpr,
):
    num_programs = tl.num_programs(0)
    offs_m = tl.arange(0, BLOCK_M)
    for row in tl.range(tl.program_id(0), N, num_programs):
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for it in tl.static_range(NUM_M_ITERS):
            m_mask = it * BLOCK_M + offs_m < M
            a = tl.load(
                A + row * stride_an + it * BLOCK_M * stride_am + offs_m * stride_am,
                mask=m_mask,
                other=0.0,
            )
            b = tl.load(
                B + it * BLOCK_M * stride_bm + offs_m * stride_bm,
                mask=m_mask,
                other=0.0,
            )
            acc += a * b
        out = tl.sum(acc, axis=0)
        tl.store(C + row * stride_cn, out)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def mv_kernel_trap(
    A,
    B,
    C,
    N,
    M,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_M: tl.constexpr,
    NUM_M_ITERS: tl.constexpr,
):
    num_programs = tl.num_programs(0)
    if EVEN_N:
        num_row_blocks = N // BLOCK_N
    else:
        num_row_blocks = (N + BLOCK_N - 1) // BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    for row_block in tl.range(tl.program_id(0), num_row_blocks, num_programs):
        row_index = row_block * BLOCK_N + tl.arange(0, BLOCK_N)
        if EVEN_N and EVEN_M:
            A_ptrs = A + row_index[:, None] * stride_an + offs_m[None, :] * stride_am
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for it in tl.static_range(NUM_M_ITERS):
                a = tl.load(A_ptrs)
                b = tl.load(B + it * BLOCK_M * stride_bm + offs_m * stride_bm)
                acc += tl.sum(a * b[None, :], axis=1)
                A_ptrs += BLOCK_M * stride_am
            tl.store(C + row_index * stride_cn, acc)
        else:
            offset_n = row_index[:, None]
            m_off = offs_m[None, :]
            n_mask = offset_n < N
            A_ptrs = A + offset_n * stride_an + m_off * stride_am
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for it in tl.static_range(NUM_M_ITERS):
                m_mask = it * BLOCK_M + m_off < M
                a = tl.load(A_ptrs, mask=n_mask & m_mask, other=0.0)
                b = tl.load(
                    B + it * BLOCK_M * stride_bm + offs_m * stride_bm,
                    mask=it * BLOCK_M + offs_m < M,
                    other=0.0,
                )
                acc += tl.sum(a * b[None, :], axis=1)
                A_ptrs += BLOCK_M * stride_am
            tl.store(C + row_index * stride_cn, acc, mask=row_index < N)


def _next_pow2(value):
    return int(triton.next_power_of_2(max(int(value), 1)))


def _mv_impl(inp, vec):
    logger.debug("GEMS_ENFLAME_GCU400 MV")
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    if N == 0 or M == 0:
        return out
    with torch_device_fn.device(inp.device):

        def _launch_row_stream(block_m_cap):
            """1D row-stream kernel: each program walks the rows, DSM keeps a single [BLOCK_M] tile."""
            block_m = min(block_m_cap, _next_pow2(M))
            mv_kernel_small[(min(NUM_SIPS, N),)](
                inp,
                vec,
                out,
                N,
                M,
                inp.stride(0),
                inp.stride(1),
                vec.stride(0),
                out.stride(0),
                BLOCK_M=block_m,
                NUM_M_ITERS=triton.cdiv(M, block_m),
                num_warps=1,
            )

        if N <= SMALL_N_MAX:
            _launch_row_stream(2048)
        elif triton.cdiv(M, BLOCK_M) > _ROW_STREAM_CHUNK_LIMIT:
            # Row-stream kernel fetches along M: row-major is contiguous (183us), while column-major with stride=M is
            # fully non-contiguous
            # (8831us). Materializing once into row-major (128MB @ ~700GB/s, about 366us) and then using
            # the row-stream kernel is an order of magnitude faster than running directly on column-major.
            if inp.stride(1) != 1:
                inp = inp.contiguous()
            _launch_row_stream(_ROW_STREAM_BLOCK_M)
        else:
            block_m = min(BLOCK_M, _next_pow2(M))
            num_m_iters = triton.cdiv(M, block_m)
            # fp32 trap arm (per-chunk on-the-fly tree + nw2): only for the levels that measurably win;
            # the 16-bit tree tax grows with the chunk count (measured 0.80× on (16384,4096)), so keep the original row
            # kernel.
            use_trap = inp.dtype == torch.float32 and (
                3 <= num_m_iters <= 4 or (num_m_iters == 2 and N <= 2048)
            )
            if use_trap:
                grid = (min(NUM_SIPS, triton.cdiv(N, BLOCK_N)),)
                mv_kernel_trap[grid](
                    inp,
                    vec,
                    out,
                    N,
                    M,
                    inp.stride(0),
                    inp.stride(1),
                    vec.stride(0),
                    out.stride(0),
                    BLOCK_N=BLOCK_N,
                    BLOCK_M=block_m,
                    EVEN_N=(N % BLOCK_N == 0),
                    EVEN_M=(M % block_m == 0),
                    NUM_M_ITERS=num_m_iters,
                    num_warps=2,
                )
            else:
                block_n = BLOCK_N if num_m_iters <= 4 else 16
                grid = (min(NUM_SIPS, triton.cdiv(N, block_n)),)
                mv_kernel[grid](
                    inp,
                    vec,
                    out,
                    N,
                    M,
                    inp.stride(0),
                    inp.stride(1),
                    vec.stride(0),
                    out.stride(0),
                    BLOCK_N=block_n,
                    BLOCK_M=block_m,
                    EVEN_N=(N % block_n == 0),
                    EVEN_M=(M % block_m == 0),
                    NUM_M_ITERS=num_m_iters,
                    num_warps=1,
                )
    return out


_MV_BACKWARD_NUM_SIPS = 48


def _mv_backward_plan(M, N, is_fp32, column_major):
    if is_fp32:
        if M >= 512 and N >= 16384:
            return 128, 512, 256, 64, 1
        if M >= 1024:
            return 128, 256, 1024, 32, 1
        if M >= 256:
            return 128, 128, 256, 64, 1
        return 64, 64, 64, 32, 1
    if M >= 512 and N >= 16384:
        return 32, 4096, 256, 128, 1
    if M >= 1024 and N >= 4096:
        if column_major:
            return 128, 512, 1024, 32, 1
        return 64, 1024, 256, 128, 2
    if M >= 1024:
        return 128, 256, 1024, 32, 2
    if M >= 256:
        return 128, 256, 256, 32, 2
    return 64, 64, 64, 32, 1


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def mv_backward_kernel(
    grad_output,
    inp,
    vec,
    grad_inp,
    grad_vec,
    M,
    N,
    grad_output_stride,
    inp_stride_m,
    inp_stride_n,
    vec_stride,
    grad_inp_stride_m,
    grad_inp_stride_n,
    grad_vec_stride,
    NEED_INP: tl.constexpr,
    NEED_VEC: tl.constexpr,
    ACC_FP64: tl.constexpr,
    BLOCK_MO: tl.constexpr,
    BLOCK_NO: tl.constexpr,
    BLOCK_MR: tl.constexpr,
    BLOCK_NR: tl.constexpr,
    EVEN_MO: tl.constexpr,
    EVEN_NO: tl.constexpr,
    EVEN_MR: tl.constexpr,
    EVEN_NR: tl.constexpr,
    NUM_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    if NEED_INP:
        num_no = (N + BLOCK_NO - 1) // BLOCK_NO
        num_mo = (M + BLOCK_MO - 1) // BLOCK_MO
        total_o = num_mo * num_no
        omo = tl.arange(0, BLOCK_MO)
        ono = tl.arange(0, BLOCK_NO)
        for t in tl.range(pid, total_o, num_programs):
            tile_m = t // num_no
            tile_n = t - tile_m * num_no
            m_off = tile_m * BLOCK_MO + omo
            n_off = tile_n * BLOCK_NO + ono
            if EVEN_NO:
                vec_values = tl.load(vec + n_off * vec_stride)
            else:
                n_mask = n_off < N
                vec_values = tl.load(vec + n_off * vec_stride, mask=n_mask, other=0.0)
            if EVEN_MO:
                grad_values = tl.load(grad_output + m_off * grad_output_stride)
            else:
                m_mask = m_off < M
                grad_values = tl.load(
                    grad_output + m_off * grad_output_stride, mask=m_mask, other=0.0
                )
            if EVEN_NO and EVEN_MO:
                tl.store(
                    grad_inp
                    + m_off[:, None] * grad_inp_stride_m
                    + n_off[None, :] * grad_inp_stride_n,
                    grad_values[:, None] * vec_values[None, :],
                )
            else:
                tl.store(
                    grad_inp
                    + m_off[:, None] * grad_inp_stride_m
                    + n_off[None, :] * grad_inp_stride_n,
                    grad_values[:, None] * vec_values[None, :],
                    mask=(m_off < M)[:, None] & (n_off < N)[None, :],
                )
    if NEED_VEC:
        num_nr = (N + BLOCK_NR - 1) // BLOCK_NR
        omr = tl.arange(0, BLOCK_MR)
        onr = tl.arange(0, BLOCK_NR)
        for nt in tl.range(pid, num_nr, num_programs):
            n_off = nt * BLOCK_NR + onr
            n_mask = n_off < N
            if ACC_FP64:
                accumulator = tl.zeros((BLOCK_NR, BLOCK_MR), dtype=tl.float64)
            else:
                accumulator = tl.zeros((BLOCK_NR, BLOCK_MR), dtype=tl.float32)
            if NUM_M > 0:
                for it in tl.static_range(NUM_M):
                    m_off = it * BLOCK_MR + omr
                    grad_values = tl.load(grad_output + m_off * grad_output_stride)
                    if EVEN_NR:
                        inp_values = tl.load(
                            inp
                            + n_off[:, None] * inp_stride_n
                            + m_off[None, :] * inp_stride_m
                        )
                    else:
                        inp_values = tl.load(
                            inp
                            + n_off[:, None] * inp_stride_n
                            + m_off[None, :] * inp_stride_m,
                            mask=n_mask[:, None],
                            other=0.0,
                        )
                    if ACC_FP64:
                        accumulator += inp_values.to(tl.float64) * grad_values[
                            None, :
                        ].to(tl.float64)
                    else:
                        accumulator += inp_values.to(tl.float32) * grad_values[
                            None, :
                        ].to(tl.float32)
            else:
                for m0 in range(0, M, BLOCK_MR):
                    m_off = m0 + omr
                    if EVEN_MR:
                        grad_values = tl.load(grad_output + m_off * grad_output_stride)
                    else:
                        grad_values = tl.load(
                            grad_output + m_off * grad_output_stride,
                            mask=m_off < M,
                            other=0.0,
                        )
                    if EVEN_MR and EVEN_NR:
                        inp_values = tl.load(
                            inp
                            + n_off[:, None] * inp_stride_n
                            + m_off[None, :] * inp_stride_m
                        )
                    elif EVEN_MR:
                        inp_values = tl.load(
                            inp
                            + n_off[:, None] * inp_stride_n
                            + m_off[None, :] * inp_stride_m,
                            mask=n_mask[:, None],
                            other=0.0,
                        )
                    else:
                        inp_values = tl.load(
                            inp
                            + n_off[:, None] * inp_stride_n
                            + m_off[None, :] * inp_stride_m,
                            mask=n_mask[:, None] & (m_off < M)[None, :],
                            other=0.0,
                        )
                    if ACC_FP64:
                        accumulator += inp_values.to(tl.float64) * grad_values[
                            None, :
                        ].to(tl.float64)
                    else:
                        accumulator += inp_values.to(tl.float32) * grad_values[
                            None, :
                        ].to(tl.float32)
            tl.store(
                grad_vec + n_off * grad_vec_stride,
                tl.sum(accumulator, axis=1),
                mask=n_mask,
            )


def mv_backward(grad_output, inp, vec, output_mask=(True, True)):
    logger.debug("GEMS_ENFLAME_GCU400 MV BACKWARD")
    if inp.dim() != 2 or vec.dim() != 1 or grad_output.dim() != 1:
        raise RuntimeError("mv_backward: expected matrix, vector and vector gradient")
    if inp.shape[1] != vec.shape[0] or inp.shape[0] != grad_output.shape[0]:
        raise RuntimeError("mv_backward: incompatible dimensions")
    if inp.device != vec.device or inp.device != grad_output.device:
        raise RuntimeError("mv_backward: all tensors must be on the same device")
    if inp.dtype != vec.dtype or inp.dtype != grad_output.dtype:
        raise RuntimeError("mv_backward: all tensors must have the same dtype")

    need_inp, need_vec = output_mask
    # GCU miscompiles 2D stores to transposed output strides; keep gradients contiguous.
    grad_inp = (
        torch.empty(inp.shape, dtype=inp.dtype, device=inp.device) if need_inp else None
    )
    grad_vec = (
        torch.empty(vec.shape, dtype=vec.dtype, device=vec.device) if need_vec else None
    )
    if not need_inp and not need_vec:
        return grad_inp, grad_vec

    M, N = inp.shape
    if M == 0 or N == 0:
        if need_vec:
            grad_vec = torch.zeros(vec.shape, dtype=vec.dtype, device=vec.device)
        return grad_inp, grad_vec
    is_fp32 = inp.dtype == torch.float32
    column_major = inp.stride(1) != 1
    block_mo, block_no, block_mr, block_nr, num_warps = _mv_backward_plan(
        M, N, is_fp32, column_major
    )
    block_mo = min(block_mo, triton.next_power_of_2(max(M, 1)))
    block_no = min(block_no, triton.next_power_of_2(max(N, 1)))
    block_mr = min(block_mr, triton.next_power_of_2(max(M, 1)))
    block_nr = min(block_nr, triton.next_power_of_2(max(N, 1)))
    even_mo = M % block_mo == 0
    even_no = N % block_no == 0
    even_mr = M % block_mr == 0
    even_nr = N % block_nr == 0
    num_m = 0
    if even_mr and M // block_mr <= 4:
        if N >= 16384 or column_major:
            if not is_fp32 or block_mr <= 256:
                num_m = M // block_mr
    # fp32 [BLOCK_NR, BLOCK_MR] reduction miscompiles at num_warps >= 2; keep nw1
    # for fp32 and for any non-tiling shape.
    if is_fp32 or not (even_mo and even_no and even_mr and even_nr):
        num_warps = 1
    grad_inp_ptr = grad_inp if need_inp else inp
    grad_vec_ptr = grad_vec if need_vec else vec
    grad_inp_stride_m = grad_inp.stride(0) if need_inp else 0
    grad_inp_stride_n = grad_inp.stride(1) if need_inp else 0
    grad_vec_stride = grad_vec.stride(0) if need_vec else 0
    total_o = triton.cdiv(M, block_mo) * triton.cdiv(N, block_no) if need_inp else 0
    total_r = triton.cdiv(N, block_nr) if need_vec else 0
    grid_x = min(_MV_BACKWARD_NUM_SIPS, max(1, total_o, total_r))
    launch_args = (
        grad_output.data_ptr(),
        inp.data_ptr(),
        vec.data_ptr(),
        grad_inp_ptr.data_ptr(),
        grad_vec_ptr.data_ptr(),
        M,
        N,
        grad_output.stride(0),
        inp.stride(0),
        inp.stride(1),
        vec.stride(0),
        grad_inp_stride_m,
        grad_inp_stride_n,
        grad_vec_stride,
        int(need_inp),
        int(need_vec),
        int(inp.dtype == torch.float64),
        block_mo,
        block_no,
        block_mr,
        block_nr,
        int(even_mo),
        int(even_no),
        int(even_mr),
        int(even_nr),
        num_m,
    )
    cache_key = (
        inp.dtype,
        inp.device.index,
        need_inp,
        need_vec,
        block_mo,
        block_no,
        block_mr,
        block_nr,
        even_mo,
        even_no,
        even_mr,
        even_nr,
        num_m,
        num_warps,
        grad_output.data_ptr() % 16 == 0,
        inp.data_ptr() % 16 == 0,
        vec.data_ptr() % 16 == 0,
        grad_inp_ptr.data_ptr() % 16 == 0,
        grad_vec_ptr.data_ptr() % 16 == 0,
        grad_output.stride(0),
        inp.stride(0),
        inp.stride(1),
        vec.stride(0),
        grad_inp_stride_m,
        grad_inp_stride_n,
        grad_vec_stride,
    )

    def build():
        compiled = mv_backward_kernel[(grid_x,)](
            grad_output,
            inp,
            vec,
            grad_inp_ptr,
            grad_vec_ptr,
            M,
            N,
            grad_output.stride(0),
            inp.stride(0),
            inp.stride(1),
            vec.stride(0),
            grad_inp_stride_m,
            grad_inp_stride_n,
            grad_vec_stride,
            NEED_INP=need_inp,
            NEED_VEC=need_vec,
            ACC_FP64=inp.dtype == torch.float64,
            BLOCK_MO=block_mo,
            BLOCK_NO=block_no,
            BLOCK_MR=block_mr,
            BLOCK_NR=block_nr,
            EVEN_MO=even_mo,
            EVEN_NO=even_no,
            EVEN_MR=even_mr,
            EVEN_NR=even_nr,
            NUM_M=num_m,
            num_warps=num_warps,
        )
        return _inner_compiled(compiled)

    with torch_device_fn.device(inp.device):
        if not _launch_cached(cache_key, build, grid_x, launch_args):
            mv_backward_kernel[(grid_x,)](
                grad_output,
                inp,
                vec,
                grad_inp_ptr,
                grad_vec_ptr,
                M,
                N,
                grad_output.stride(0),
                inp.stride(0),
                inp.stride(1),
                vec.stride(0),
                grad_inp_stride_m,
                grad_inp_stride_n,
                grad_vec_stride,
                NEED_INP=need_inp,
                NEED_VEC=need_vec,
                ACC_FP64=inp.dtype == torch.float64,
                BLOCK_MO=block_mo,
                BLOCK_NO=block_no,
                BLOCK_MR=block_mr,
                BLOCK_NR=block_nr,
                EVEN_MO=even_mo,
                EVEN_NO=even_no,
                EVEN_MR=even_mr,
                EVEN_NR=even_nr,
                NUM_M=num_m,
                num_warps=num_warps,
            )
    return grad_inp, grad_vec


class MvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, vec):
        output = _mv_impl(inp, vec)
        ctx.save_for_backward(inp, vec)
        ctx.set_materialize_grads(False)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        inp, vec = ctx.saved_tensors
        return mv_backward(grad_output, inp, vec, ctx.needs_input_grad)


def mv(inp, vec):
    logger.debug("GEMS_ENFLAME_GCU400 MV")
    if torch.is_grad_enabled() and (inp.requires_grad or vec.requires_grad):
        return MvFunction.apply(inp, vec)
    return _mv_impl(inp, vec)
