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
import weakref

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# No native-kernel delegation: every bmm / bmm_out call runs the Triton kernel
# below, at every workload size.
#
# The tile table that drives ``_select_gemm_config`` was measured on L600
# (bench kernel mode, do_bench median w1000/r100, cold L2). It reads as a ratio
# of the Triton kernel to a native vendor GEMM, and (128,256,256) is the tile
# sweet spot (matching the matrix_power job's 50+ combo sweep):
#   (2,384^3)   Triton 1.08-1.19x   (2,512^3)  Triton 1.12-1.17x
#   (2,640^3)   Triton 0.96x        (2,768^3)  Triton 0.93x
#   (4,512^3)   Triton 0.64x        (16,384^3) Triton 0.57x
#   (16,1024^3) Triton 0.51x        (16,4096^3) Triton 0.55x
# The right column is where a saturated native vendor GEMM pipeline would win.
# This backend does not take that shortcut: the Triton kernel runs those shapes
# too, and the table only explains the tile choice.
# ---------------------------------------------------------------------------


# Hardware DSM (distributed shared memory) budget of one GCU400 cluster. The
# staged A/B tiles of every software-pipeline stage live there, so a tile table
# that ignores this limit fails to compile ("out of resource: dsm memory").
#
# The compiler-level budget is 512KiB and every tier below is sized against it,
# which keeps the legacy tile table byte-for-byte unchanged.
_DSM_LIMIT_BYTES = 512 * 1024

# Real hardware DSM budget of one cluster as reported by the compile error
# ("Hardware limit: 917504"). The fp32 accumulator of the epilogue is counted in
# that pool as well, which is what makes a 512x256 output tile the largest
# affordable 16-bit tile (512*256*4 = 512KiB of accumulator plus the staged A/B
# tiles). Only the 16-bit wide-tile tier below uses the real budget.
_DSM_HARD_LIMIT_BYTES = 917504

# GCU400 topology: 24 SIPs with at most two resident programs per SIP.
_GRID_CAP = 48


def _pow2_ceil(value):
    return 1 << max(0, int(value) - 1).bit_length()


def _clamp_tile(dim, tile, floor=64):
    # Never request a tile far larger than the problem dimension. Oversized
    # tiles both waste DSM and overflow it: (B, 64, 1, 4096) used to request a
    # 256-wide N tile for a single output column and failed to compile.
    #
    # The floor of 64 is a correctness guard, not just padding: on GCU400 the
    # unmasked (EVEN) store/download path silently computes wrong values for
    # BLOCK_M in {16, 32} combined with BLOCK_N >= 256, e.g. (2,32,512,4096)
    # with (32,256,256) returns relerr ~2.7 while (32,128,256) and
    # (64,256,256) are exact. Keeping BLOCK_M >= 64 avoids that region.
    if dim >= tile:
        return tile
    return max(floor, min(tile, _pow2_ceil(dim)))


def _fit_num_stages(
    block_m, block_n, block_k, elem_bytes, num_stages, limit=_DSM_LIMIT_BYTES
):
    # Shrink the software pipeline until the staged tiles fit the DSM budget.
    while num_stages > 1:
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * num_stages
        if staged <= limit:
            break
        num_stages -= 1
    return num_stages


def _fit_num_stages_with_acc(
    block_m, block_n, block_k, elem_bytes, num_stages, max_stages=4
):
    # Same as _fit_num_stages but for the wide-tile tier, where the fp32
    # accumulator of the epilogue occupies the same pool as the staged A/B
    # tiles. Sizing only the staged tiles overflows: (512,256,64,ns=2) reports
    # "Required: 1703936" once the 512KiB accumulator is added in.
    acc_bytes = block_m * block_n * 4
    for stages in range(min(max_stages, num_stages), 0, -1):
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * stages
        if acc_bytes + staged <= _DSM_HARD_LIMIT_BYTES:
            return stages
    return 1


# Candidate 16-bit tiles for the band above the tiny tier, ordered by
# descending output area. The GCU400 GEMM core is fed by a deep K block: on
# board A056D50610028 (2026-11-26, do_bench kernel mode, real torch.bmm
# baseline) the winning 16-bit tiles at every saturated shape are
#   128x256x512/w2/ns2  0.694x (2,4096^3)  0.639x (16,1024^3)
#                       0.640x (16,2048^3) 0.648x (16,4096^3)
#   128x256x256/w2/ns3  0.648x / 0.602x / 0.611x / 0.608x
#   128x256x512/w4/ns2  0.599x / 0.559x / 0.559x / 0.570x
# while the previous wide 512x256x64 leader only reaches 0.26-0.29x here and,
# worse, is *numerically wrong* on this board (max abs error 0.125 at K=4096
# versus 0 for the 128x256 tiles), so the deep-K tile replaces it. The 512-deep
# K block keeps the reduction loop at 2-8 masked iterations and still fits two
# pipeline stages in the DSM pool (384KiB per stage for 128x256x512 + the 128KiB
# fp32 accumulator = 896KiB of the 917504B budget).
# Only square 16-bit tiles measure exact on this backend at deep K; asymmetric
# 16-bit tiles (BLOCK_M != BLOCK_N) miscompute depending on dtype and shape.
_16BIT_TILE_LADDER = (
    (256, 256, 256, 4),
    (256, 128, 512, 2),
    (128, 256, 512, 2),
    (128, 128, 128, 2),
    (128, 128, 128, 2),
    (64, 64, 32, 4),
)

# One GCU400 "wave" of output tiles. Below this the wide tile is dropped one
# ladder step at a time until the grid can fill the clusters again.
_MIN_PROGRAMS_PER_TILE = 24


def _select_16bit_tiles(Batch, M, N, K):
    selected = None
    for block_m, block_n, block_k, num_warps in _16BIT_TILE_LADDER:
        block_m = _clamp_tile(M, block_m)
        block_n = _clamp_tile(N, block_n)
        block_k = _clamp_tile(K, block_k, floor=16)
        # GCU400 miscompiles asymmetric tiles with BLOCK_K in [128, 512); a 512-deep K block is exact.
        if block_m != block_n and block_k < 512:
            block_k = min(block_k, 64)
        selected = (block_m, block_n, block_k, num_warps)
        programs = Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        if programs >= _MIN_PROGRAMS_PER_TILE:
            break
    return selected


def _masked_safe_tiles(
    block_m, block_n, block_k, num_warps, num_stages, M, N, K, elem_bytes
):
    # GCU400 drops the last valid output column of a masked epilogue whose store
    # tile exceeds 128 on M/N (BLOCK_K>128 also corrupts it) when the output base
    # address falls in a fixed 768-byte band; cap the masked path at 128x128x128.
    block_m = min(block_m, 128)
    block_n = min(block_n, 128)
    block_k = min(block_k, 128)
    num_stages = _fit_num_stages(block_m, block_n, block_k, elem_bytes, num_stages)
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even


def _select_gemm_config(Batch, M, N, K, dtype):
    # Single source of truth for the GEMM tile table, shared by bmm / bmm_out /
    # baddbmm / baddbmm_out / baddbmm_ (all of them compute the same batched
    # GEMM core; baddbmm only adds a stride-based bias epilogue).
    #
    # Tiles were swept per shape tier on GCU400 (4-1, 2 clusters x 12 SIPs):
    #   * (2,384^3)  fp16/bf16: (128,128,512,w4,ns2) 13.4us vs (128,128,256) 14.7us
    #     vs the previous (256,128,128) 16.9us and (64,128,128,w1) 25.3us.
    #     A 512-deep K block keeps the inner loop at one masked iteration.
    #   * the whole <= 512^3 tier (the Triton-only band) was re-swept later:
    #     a 256-wide M tile with a 128-deep K block beats the old 512-deep K
    #     block, because the deep K block leaves too few output tiles to fill
    #     the clusters while the shallow one actually gets double buffered.
    #     (2,384^3) fp16/bf16 1.08x -> 1.24x, fp32 0.97x -> 1.13x of native;
    #     (2,128^3) clamps down to (128,128,128), still the sweep winner.
    #   * saturated shapes (>= 4096^2, batch >= 8) keep the wide fp16 tile.
    #     Re-measured on 2026-11-21 on board A084P50610002 with an interleaved
    #     same-process A/B (min of 3 rounds, real torch.bmm baseline): the wide
    #     (128,256,*) tile is 0.52-0.55x of native at (2,4096^2), (16,1024^2),
    #     (16,2048^2) and (16,4096^2), while the square (256,256,128) tile that
    #     was tried in between lands at 0.33-0.35x at every one of those shapes
    #     (256x128x128 0.39-0.42x, 128x128x128 0.25-0.27x).  The wide tile is
    #     therefore kept for the 16-bit large band on this board.
    #
    # DSM note: the staged A/B tiles must fit _DSM_LIMIT_BYTES for two pipeline
    # stages, otherwise _fit_num_stages collapses num_stages to 1 and the K loop
    # loses its double buffer entirely.  (128,128,512) costs 128KB per stage in
    # fp32, so fp32 never uses a 512-deep K block; the tier below keeps
    # (256,128,128) = 48KB per stage, which double buffers comfortably.
    #   * superseded on 2026-11-22: the (128,256,*) tiles above were limited by
    #     the 512KiB "compiler" DSM budget, but a cluster really owns 917504 B.
    #     Re-sweeping with the real budget shows the 16-bit core scales with
    #     tile area up to (512,256,64), which is ~2x the old wide tile at every
    #     saturated shape, so the two former 16-bit branches collapse into
    #     _select_16bit_tiles below.
    #   * re-swept again on 2026-11-26 on board A056D50610028: the (512,256,64)
    #     tile is not portable: it lands at 0.26-0.29x here and computes
    #     wrong values, while a deep-K (128,256,512) tile with 2 warps reaches
    #     0.64-0.69x. See _16BIT_TILE_LADDER for the numbers.
    num_stages = 3
    if K < 128:
        block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 2
    elif M <= 512 and N <= 512 and K <= 512:
        if dtype == torch.float32:
            # The 128-wide-N fp32 tile miscompiles the masked path with 4 warps; 2 warps is exact.
            block_m, block_n, block_k, num_warps, num_stages = 256, 128, 128, 2, 2
        else:
            # (2,384^3) fp16/bf16: 64x128x128/w2/ns2 9.0us (1.35x) versus the
            # previous 256x256x128 15.2us (0.78x) and 128x128x128/w2 9.2us
            # (1.30x); the 64-wide M tile also gives twice the output tiles, so
            # it keeps the clusters fed on small batches.
            block_m, block_n, block_k, num_warps, num_stages = 64, 128, 128, 2, 2
    elif dtype == torch.float32:
        block_m, block_n, block_k, num_warps = 128, 256, 128, 2
    else:
        # 16-bit band above the tiny tier. The deep-K ladder below is the
        # fastest measured configuration on this board at every saturated
        # shape, so it replaces both former 16-bit tiers (the "saturated"
        # branch and the generic branch).
        block_m, block_n, block_k, num_warps = _select_16bit_tiles(Batch, M, N, K)
        elem_bytes = 2
        num_stages = _fit_num_stages_with_acc(
            block_m, block_n, block_k, elem_bytes, num_stages
        )
        even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
        if not even:
            return _masked_safe_tiles(
                block_m, block_n, block_k, num_warps, num_stages, M, N, K, elem_bytes
            )
        return block_m, block_n, block_k, num_warps, num_stages, even

    block_m = _clamp_tile(M, block_m)
    block_n = _clamp_tile(N, block_n)
    block_k = _clamp_tile(K, block_k, floor=16)
    if block_n > 256 and block_m < 128:
        # Keep the wide-N tiles on tall enough blocks; see _clamp_tile notes.
        block_n = 256
    elem_bytes = 4 if dtype in (torch.float32, torch.float64) else 2
    num_stages = _fit_num_stages(block_m, block_n, block_k, elem_bytes, num_stages)

    # Exact decision: only when all three dimensions are divisible by the actually selected tiles are load/store
    # free of out-of-bounds access, in which case an unmasked fast path is compiled; otherwise use the masked generic
    # path.
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    if not even:
        return _masked_safe_tiles(
            block_m, block_n, block_k, num_warps, num_stages, M, N, K, elem_bytes
        )
    return block_m, block_n, block_k, num_warps, num_stages, even


# Conservative last-resort tile used when the primary config exceeds the DSM
# budget at compile time (keeps the operator usable instead of raising).
_SAFE_FALLBACK_CONFIG = (64, 64, 64, 4, 2)


def _select_bmm_config(Batch, M, N, K, dtype):
    return _select_gemm_config(Batch, M, N, K, dtype)


@libentry()
@triton.jit(
    do_not_specialize=[
        "stride_ab",
        "stride_am",
        "stride_bb",
        "stride_bk",
        "stride_bn",
    ]
)
def bmm_kernel(
    A,
    B,
    C,
    Batch,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    B_TRANS: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tiles = Batch * tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    for tile_id in tl.range(
        pid, total_tiles, tl.num_programs(0), warp_specialize=WARP_SPECIALIZE
    ):
        grid_m = tl.cdiv(M, BLOCK_M)
        grid_n = tl.cdiv(N, BLOCK_N)
        tiles_per_batch = grid_m * grid_n

        pid_b = tile_id // tiles_per_batch
        pid_mn = tile_id % tiles_per_batch

        width = GROUP_M * grid_n
        group_id = pid_mn // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid_mn % group_size)
        pid_n = (pid_mn % width) // group_size

        a_bp = tl.make_block_ptr(
            base=A + pid_b * stride_ab,
            shape=(M, K),
            strides=(stride_am, 1),
            offsets=(pid_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
        if B_TRANS:
            b_bp = tl.make_block_ptr(
                base=B + pid_b * stride_bb,
                shape=(K, N),
                strides=(1, stride_bn),
                offsets=(0, pid_n * BLOCK_N),
                block_shape=(BLOCK_K, BLOCK_N),
                order=(1, 0),
            )
        else:
            b_bp = tl.make_block_ptr(
                base=B + pid_b * stride_bb,
                shape=(K, N),
                strides=(stride_bk, 1),
                offsets=(0, pid_n * BLOCK_N),
                block_shape=(BLOCK_K, BLOCK_N),
                order=(1, 0),
            )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
        # EVEN is a compile-time constant, so the compiler statically trims it to a single loop,
        # avoiding a runtime branch interrupting the tl.dot pipeline (a runtime branch degrades dot to scalar compute).
        if EVEN:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp)
                b = tl.load(b_bp)
                acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))
        else:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))

        offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_ptrs = (
            C
            + pid_b * stride_cb
            + offs_cm[:, None] * stride_cm
            + offs_cn[None, :] * stride_cn
        )
        c = acc.to(C.dtype.element_ty)
        if EVEN:
            tl.store(c_ptrs, c)
        else:
            c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
            tl.store(c_ptrs, c, mask=c_mask)


def _launch_bmm(A, B, out, Batch, M, N, K):
    # Centralize config dispatch and kernel launch, shared by bmm / bmm_out.
    if out.numel() == 0:
        # An empty output (batch, M or N == 0) has no tile to compute or store.
        return
    if K == 0:
        # Empty reduction: every element of the result is exactly zero.  The K
        # loop below would be zero-trip, which miscompiles on this backend --
        # the epilogue store is dropped and the output keeps whatever memory
        # held (see ``test_bmm{, _out}_empty_dimensions``) -- so fill the
        # output here instead of launching the kernel.
        #
        # The fill stays inside Triton (the FlagGems scalar-fill kernel) rather
        # than ``Tensor.zero_()``: the native zero-fill runs off the Triton
        # launch path, and reading back the tiny (60 byte) result right after it
        # was observed to return one stale output row when the whole accuracy
        # suite ran in one process.
        # Imported lazily on purpose: a module-level import of the fill module
        # is resolved while the vendor ops package is still initialising, which
        # leaves its shared ``pointwise_dynamic`` wrapper half-built.
        from flag_gems.runtime.backend._enflame.gcu400.ops.fill import fill_scalar_

        fill_scalar_(out, 0)
        return
    block_m, block_n, block_k, num_warps, num_stages, even = _select_bmm_config(
        Batch, M, N, K, A.dtype
    )
    warp_specialize = (
        A.dtype in (torch.float16, torch.bfloat16)
        and not (K < 128 or (M <= 512 and N <= 512 and K <= 512))
        and even
    )
    _run_bmm_kernel(
        A,
        B,
        out,
        Batch,
        M,
        N,
        K,
        block_m,
        block_n,
        block_k,
        num_warps,
        num_stages,
        even,
        warp_specialize,
    )


def _run_bmm_kernel(
    A,
    B,
    out,
    Batch,
    M,
    N,
    K,
    block_m,
    block_n,
    block_k,
    num_warps,
    num_stages,
    even,
    warp_specialize,
):
    total_tiles = Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    grid = (min(total_tiles, 24 if warp_specialize else _GRID_CAP),)
    b_trans = B.stride(1) == 1 and B.stride(2) != 1
    launch = dict(
        B_TRANS=b_trans,
        dot_out_dtype=tl.float32,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=4,
        EVEN=even,
        WARP_SPECIALIZE=warp_specialize,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    args = (
        A,
        B,
        out,
        Batch,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
    )
    try:
        bmm_kernel[grid](*args, **launch)
    except triton.runtime.errors.OutOfResources:
        # The selected tiles do not fit the hardware DSM budget for this shape;
        # retry once with the conservative tile instead of failing the operator.
        block_m, block_n, block_k, num_warps, num_stages = _SAFE_FALLBACK_CONFIG
        block_m = _clamp_tile(M, block_m)
        block_n = _clamp_tile(N, block_n)
        block_k = _clamp_tile(K, block_k, floor=16)
        even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
        total_tiles = Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        grid = (min(total_tiles, _GRID_CAP),)
        bmm_kernel[grid](
            *args,
            B_TRANS=b_trans,
            dot_out_dtype=tl.float32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=4,
            EVEN=even,
            WARP_SPECIALIZE=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def _as_gemm_friendly(A, B):
    # The kernel indexes A as [m, k] and B as [k, n] using explicit strides, so
    # any layout with a unit stride along the *inner* dot axis is fed directly.
    # Forcing .contiguous() on a transposed B used to materialize a copy through
    # an extra kernel: (2,512^3) measured 24.1us copy+kernel vs 19.5us strided
    # (native 25.1us). Only layouts with no unit stride on either axis (e.g. a
    # sliced/broadcast view) still get a copy.
    if A.stride(2) != 1:
        A = A.contiguous()
    if B.stride(2) != 1 and B.stride(1) != 1:
        B = B.contiguous()
    return A, B


def _bmm_forward(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 BMM")
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        raise RuntimeError("incompatible matrix dimensions")
    Batch, M, K = A.shape
    _, _, N = B.shape
    A, B = _as_gemm_friendly(A, B)
    out = torch.empty((Batch, M, N), dtype=A.dtype, device=A.device)
    _launch_bmm(A, B, out, Batch, M, N, K)
    return out


def bmm_out(A, B, out):
    logger.debug("GEMS_ENFLAME_GCU400 BMM_OUT")
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        raise RuntimeError("incompatible matrix dimensions")
    Batch, M, K = A.shape
    _, _, N = B.shape
    if out.dtype != A.dtype or out.device != A.device:
        raise RuntimeError(
            "expected out tensor to have the same dtype and device as the inputs"
        )
    if tuple(out.shape) != (Batch, M, N):
        out.resize_((Batch, M, N))
    A, B = _as_gemm_friendly(A, B)
    _launch_bmm(A, B, out, Batch, M, N, K)
    return out


_MATRIX_LAUNCHERS = {}


def _bind_matrix_launch(
    kernel, grid, meta, alpha, beta, flags, tile, dtype, device, shapes, c_dtype
):
    raw = kernel[grid, 1, 1]
    need_a, need_b, need_c = flags
    shape_a, shape_b, shape_c = shapes

    def launch(a, b, grad):
        ga = torch.empty(shape_a, dtype=dtype, device=device) if need_a else None
        gb = torch.empty(shape_b, dtype=dtype, device=device) if need_b else None
        gc = torch.empty(shape_c, dtype=c_dtype, device=device) if need_c else None
        raw(
            a,
            b,
            grad,
            ga,
            gb,
            gc,
            meta,
            alpha,
            beta,
            need_a,
            need_b,
            need_c,
            tile,
            tile,
            32,
        )
        return (ga, gb, gc)

    return launch


def matrix_plan(a, b, needs, alpha=1.0, beta=1.0, bias=None, need_bias=False):
    batch, m, k = a.shape
    n = b.shape[2]
    tile = 32 if max(m, n, k) <= 64 else 64
    meta = (batch, m, k, n, *a.stride(), *b.stride())
    flags = (bool(needs[0]), bool(needs[1]), bool(need_bias and bias.numel() == n))
    grid = batch * (
        (triton.cdiv(m, tile) * triton.cdiv(k, tile) if flags[0] else 0)
        + (triton.cdiv(k, tile) * triton.cdiv(n, tile) if flags[1] else 0)
    )
    if flags[2]:
        grid += triton.cdiv(n, 32)
    plan = {
        "meta": meta,
        "flags": flags,
        "tile": tile,
        "grid": grid,
        "alpha": float(alpha),
        "beta": float(beta),
        "dtype": a.dtype,
        "device": a.device,
        "a_shape": a.shape,
        "b_shape": b.shape,
        "c_shape": bias.shape if flags[2] else None,
        "c_dtype": bias.dtype if flags[2] else None,
        "a_ref": weakref.ref(a),
        "b_ref": weakref.ref(b),
        "a_alignment": a.data_ptr() % 16 == 0,
        "b_alignment": b.data_ptr() % 16 == 0,
    }
    plan["contiguous_meta"] = (*meta, m * n, n, 1)
    key = (
        plan["device"],
        plan["dtype"],
        plan["c_dtype"],
        plan["c_shape"],
        plan["contiguous_meta"],
        flags,
        plan["alpha"],
        plan["beta"],
        plan["a_alignment"],
        plan["b_alignment"],
        True,
    )
    plan["common_launch"] = _MATRIX_LAUNCHERS.get(key)
    return plan


def matrix_gradients(plan, a, b, grad):
    from flag_gems.ops.bmm import _matrix_gradients_kernel

    common = plan["common_launch"]
    same_inputs = plan["a_ref"]() is a and plan["b_ref"]() is b
    aligned = grad.data_ptr() % 16 == 0
    contiguous = grad.is_contiguous()
    if common is not None and same_inputs and aligned and contiguous:
        return common(a, b, grad)
    need_a, need_b, need_c = plan["flags"]
    if plan["grid"]:
        prefix = plan["meta"]
        if not same_inputs:
            prefix = (*prefix[:4], *a.stride(), *b.stride())
        meta = (
            *prefix,
            *(plan["contiguous_meta"][-3:] if contiguous else grad.stride()),
        )
        tile = plan["tile"]
        key = (
            plan["device"],
            plan["dtype"],
            plan["c_dtype"],
            plan["c_shape"],
            meta,
            plan["flags"],
            plan["alpha"],
            plan["beta"],
            a.data_ptr() % 16 == 0,
            b.data_ptr() % 16 == 0,
            aligned,
        )
        launch = _MATRIX_LAUNCHERS.get(key)
        if launch is not None:
            if same_inputs and aligned and contiguous:
                plan["common_launch"] = launch
            return launch(a, b, grad)
    ga = (
        torch.empty(plan["a_shape"], dtype=plan["dtype"], device=plan["device"])
        if need_a
        else None
    )
    gb = (
        torch.empty(plan["b_shape"], dtype=plan["dtype"], device=plan["device"])
        if need_b
        else None
    )
    gc = (
        torch.empty(plan["c_shape"], dtype=plan["c_dtype"], device=plan["device"])
        if need_c
        else None
    )
    if plan["grid"]:
        args = (
            a,
            b,
            grad,
            ga,
            gb,
            gc,
            meta,
            plan["alpha"],
            plan["beta"],
            need_a,
            need_b,
            need_c,
            tile,
            tile,
            32,
        )
        kernel = _matrix_gradients_kernel[plan["grid"],](
            *args, num_warps=4, num_stages=2
        )
        launch = _bind_matrix_launch(
            kernel,
            plan["grid"],
            meta,
            plan["alpha"],
            plan["beta"],
            plan["flags"],
            tile,
            plan["dtype"],
            plan["device"],
            (plan["a_shape"], plan["b_shape"], plan["c_shape"]),
            plan["c_dtype"],
        )
        if len(_MATRIX_LAUNCHERS) >= 256:
            _MATRIX_LAUNCHERS.pop(next(iter(_MATRIX_LAUNCHERS)))
        _MATRIX_LAUNCHERS[key] = launch
        if same_inputs and aligned and contiguous:
            plan["common_launch"] = launch
    return (ga, gb, gc)


def bmm(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 BMM")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return BmmFunction.apply(A, B)
    return _bmm_forward(A, B)


class BmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        ctx.matrix_plan = matrix_plan(A, B, ctx.needs_input_grad)
        return _bmm_forward(A, B)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return BmmFunction._backward_once(ctx, grad)
        return BmmFunction._backward_impl(ctx, grad)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad):
        return BmmFunction._backward_impl(ctx, grad)

    @staticmethod
    def _backward_impl(ctx, grad):
        A, B = ctx.saved_tensors
        grad_a, grad_b, _ = matrix_gradients(ctx.matrix_plan, A, B, grad)
        return grad_a, grad_b


def bmm_backward(grad_output, a, b, needs_input_grad=(True, True)):
    logger.debug("GEMS_ENFLAME_GCU400 BMM_BACKWARD")
    plan = matrix_plan(a, b, needs_input_grad)
    grad_a, grad_b, _ = matrix_gradients(plan, a, b, grad_output)
    return grad_a, grad_b
