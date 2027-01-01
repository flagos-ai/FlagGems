# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8 as block_scaled_bmm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .mm_w8a8_fp8 import (
    _HAS_TME_CACHE_POLICY,
    _HAS_WS,
    _HAS_WS_SCHEDULER_CONTROL,
    mm_w8a8_fp8_out,
)

logger = logging.getLogger(__name__)

# Public FlagTree capability detection (no wheel-version whitelists or private ABI probes).
_HAS_TME_PIPELINE = False
_HAS_MTHREADS_GEMM_OPTS = False
_HAS_WS_MULTICAST = False
if _HAS_WS:
    import triton.experimental.tle.language as tle

    _mthreads_tle = vars(tle.gpu).get("mthreads")
    _mthreads_vars = vars(_mthreads_tle) if _mthreads_tle is not None else {}
    _gemm_opts_ver = _mthreads_vars.get("MTHREADS_GEMM_COMPILER_OPTIONS_VERSION", 0)
    _consumer_sync_ver = _mthreads_vars.get("MTHREADS_TLE_CONSUMER_SYNC_VERSION", 0)
    _spmc_pipe_ver = _mthreads_vars.get("MTHREADS_TLE_SPMC_PIPE_VERSION", 0)
    _HAS_TME_PIPELINE = _gemm_opts_ver >= 1
    _HAS_MTHREADS_GEMM_OPTS = _gemm_opts_ver >= 2
    _HAS_WS_MULTICAST = _consumer_sync_ver >= 1 and _spmc_pipe_ver >= 2

# Module toggle allowing tests to exercise the portable non-TME fallback path.
_ALLOW_TME = _HAS_TME_PIPELINE

# Hardware panel SQMMA GEMV geometry: 16 panels (minimum SQMMA N) x 256-byte TME row.
_PANEL_GEMV_PANELS = 16
_PANEL_GEMV_WIDTH = 256
_PANEL_GEMV_K = _PANEL_GEMV_PANELS * _PANEL_GEMV_WIDTH

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_FLOAT_OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_OUT_DTYPES = (*_FP8_DTYPES, *_FLOAT_OUT_DTYPES)


_BMM_LAUNCH_CACHE = OrderedDict()
_BMM_LAUNCH_LOCK = Lock()


def _launch_bmm(kernel, grid, args, options, *, tensors=5):
    """Cache compiled launch handles keyed by grid, tensor metadata, and constexpr args."""
    if not kernel.kernel_cache[torch_device_fn.current_device()]:
        with _BMM_LAUNCH_LOCK:
            _BMM_LAUNCH_CACHE.clear()
    identities = tuple(
        (
            (
                v.base.device,
                v.base.dtype,
                v.base.data_ptr() % 16,
                tuple(v.shape),
                tuple(v.strides),
            )
            if isinstance(v, TensorDescriptor)
            else (v.device, v.dtype, v.data_ptr() % 16)
        )
        for v in args[:tensors]
    )
    key = (kernel, grid, identities, args[tensors:], tuple(options.items()))
    with _BMM_LAUNCH_LOCK:
        cached = _BMM_LAUNCH_CACHE.get(key)
        if cached is not None:
            _BMM_LAUNCH_CACHE.move_to_end(key)
    if cached is None:
        compiled, _ = kernel[grid](*args, **options)
        launch_grid = (tuple(grid) + (1, 1))[:3]
        launch = compiled[launch_grid]
        with _BMM_LAUNCH_LOCK:
            _BMM_LAUNCH_CACHE[key] = launch
            if len(_BMM_LAUNCH_CACHE) > 256:
                _BMM_LAUNCH_CACHE.popitem(last=False)
    else:
        cached(*args)


@lru_cache(maxsize=32)
def _device_caps(device):
    # Key on the concrete tensor device rather than the implicit current device.
    cap = torch.musa.get_device_capability(device)
    sms = torch_device_fn.get_device_properties(device).multi_processor_count
    return cap, sms


def _prev_power_of_2(value: int) -> int:
    return 1 << (value.bit_length() - 1)


if _HAS_WS:

    @triton.jit
    def _batched_tile_index(
        tile,
        M: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GM: tl.constexpr,
    ):
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        per_batch = grid_m * grid_n
        batch = tile // per_batch
        local = tile - batch * per_batch
        if GM == 1:
            return batch, local // grid_n, local % grid_n
        group = local // (GM * grid_n)
        if M % (BM * GM) == 0:
            return batch, group * GM + local % GM, local // GM % grid_n
        group_m = tl.minimum(GM, grid_m - group * GM)
        pm = group * GM + local % group_m
        pn = (local % (GM * grid_n)) // group_m
        return batch, pm, pn

    _USE_TME_CACHE_POLICY = tl.constexpr(_HAS_TME_CACHE_POLICY)

    if _HAS_TME_CACHE_POLICY:

        @triton.jit
        def _copy_fp8_tile(
            src,
            dst,
            shape: tl.constexpr,
            offsets,
            persist: tl.constexpr,
        ):
            policy: tl.constexpr = (
                tle.gpu.mthreads.TMECachePolicy(inner="normal", outer="persist")
                if persist
                else None
            )
            tle.gpu.copy(src, dst, shape, offsets, cache_policy=policy)

    else:

        @triton.jit
        def _copy_fp8_tile(
            src,
            dst,
            shape: tl.constexpr,
            offsets,
            persist: tl.constexpr,
        ):
            tle.gpu.copy(src, dst, shape, offsets)

    @triton.jit
    def _bmm_ws_produce(
        writer,
        finish,
        A0,
        A1,
        B0,
        B1,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM0: tl.constexpr,
        BM1: tl.constexpr,
        BN0: tl.constexpr,
        BN1: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        SPLIT_M: tl.constexpr,
        GM: tl.constexpr,
        STAGES: tl.constexpr,
        UNROLL: tl.constexpr,
        PERSIST_A: tl.constexpr,
        PERSIST_B: tl.constexpr,
    ):
        TM: tl.constexpr = (BM0 + BM1) if (NC == 2 and SPLIT_M) else BM0
        TN: tl.constexpr = (BN0 + BN1) if (NC == 2 and not SPLIT_M) else BN0
        steps: tl.constexpr = tl.cdiv(K, BK)
        batch, pm, pn = _batched_tile_index(tl.program_id(0), M, N, TM, TN, GM)
        m0 = (batch * M + pm * TM).to(tl.int32)
        n0 = (batch * N + pn * TN).to(tl.int32)
        if NC == 2 and SPLIT_M:
            m1 = tl.minimum(m0 + BM0, batch * M + M - 1).to(tl.int32)
        if NC == 2 and not SPLIT_M:
            n1 = tl.minimum(n0 + BN0, batch * N + N - 1).to(tl.int32)
        for block in tl.range(0, steps, num_stages=1, loop_unroll_factor=UNROLL):
            slot = writer.acquire(block)
            _copy_fp8_tile(A0, slot.a0, (BM0, BK), (m0, block * BK), PERSIST_A)
            _copy_fp8_tile(B0, slot.b0, (BN0, BK), (n0, block * BK), PERSIST_B)
            if NC == 2:
                if SPLIT_M:
                    _copy_fp8_tile(A1, slot.t, (BM1, BK), (m1, block * BK), PERSIST_A)
                else:
                    _copy_fp8_tile(B1, slot.t, (BN1, BK), (n1, block * BK), PERSIST_B)
            writer.commit(block)
        # Keep producer-owned pipeline resources live through the final consumer release.
        writer.acquire(steps + STAGES - 1)
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @triton.jit
    def _bmm_ws_consume(
        reader,
        reader_sync,
        finish,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        SAB: tl.constexpr,
        SAR: tl.constexpr,
        SBB: tl.constexpr,
        SBC: tl.constexpr,
        BM0: tl.constexpr,
        BM1: tl.constexpr,
        BN0: tl.constexpr,
        BN1: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        SPLIT_M: tl.constexpr,
        GM: tl.constexpr,
        UNROLL: tl.constexpr,
        ROLE: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        WIDE_OUT: tl.constexpr,
        EVICT_C: tl.constexpr,
    ):
        TM: tl.constexpr = (BM0 + BM1) if (NC == 2 and SPLIT_M) else BM0
        TN: tl.constexpr = (BN0 + BN1) if (NC == 2 and not SPLIT_M) else BN0
        CM: tl.constexpr = (BM0 if ROLE == 0 else BM1) if (NC == 2 and SPLIT_M) else BM0
        CN: tl.constexpr = (
            (BN0 if ROLE == 0 else BN1) if (NC == 2 and not SPLIT_M) else BN0
        )
        OFF_M: tl.constexpr = (0 if ROLE == 0 else BM0) if (NC == 2 and SPLIT_M) else 0
        OFF_N: tl.constexpr = (
            (0 if ROLE == 0 else BN0) if (NC == 2 and not SPLIT_M) else 0
        )
        steps: tl.constexpr = tl.cdiv(K, BK)
        batch, pm, pn = _batched_tile_index(tl.program_id(0), M, N, TM, TN, GM)
        acc = tl.zeros((CM, CN), tl.float32)
        for block in tl.range(0, steps, num_stages=1, loop_unroll_factor=UNROLL):
            ready = reader.wait(block)
            if NC == 2 and SPLIT_M:
                aa = ready.slot.a0 if ROLE == 0 else ready.slot.t
                bb = ready.slot.b0
            elif NC == 2:
                aa = ready.slot.a0
                bb = ready.slot.b0 if ROLE == 0 else ready.slot.t
            else:
                aa = ready.slot.a0
                bb = ready.slot.b0
            acc = tle.gpu.wgmma(aa, bb, acc, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
            tle.gpu.barrier_arrive(reader_sync, phaseIdx=block & 1)
            tle.gpu.barrier_wait(reader_sync, phaseIdx=block & 1)
            reader.release(block)
        rm = pm * TM + OFF_M + tl.arange(0, CM)
        rn = pn * TN + OFF_N + tl.arange(0, CN)
        if WIDE_OUT:
            b64 = batch.to(tl.int64)
            sa = tl.load(SA + b64 * SAB + rm.to(tl.int64) * SAR, rm < M, 0.0)
            sb = tl.load(SB + b64 * SBB + rn.to(tl.int64) * SBC, rn < N, 0.0)
            val = (acc * sa[:, None] * sb[None, :]).to(C.dtype.element_ty)
            if TRANSPOSED:
                dst = C + b64 * M * N + rn[None, :].to(tl.int64) * M + rm[:, None]
            else:
                dst = C + b64 * M * N + rm[:, None].to(tl.int64) * N + rn[None, :]
        else:
            sa = tl.load(SA + batch * SAB + rm * SAR, rm < M, 0.0)
            sb = tl.load(SB + batch * SBB + rn * SBC, rn < N, 0.0)
            val = (acc * sa[:, None] * sb[None, :]).to(C.dtype.element_ty)
            if TRANSPOSED:
                dst = C + batch * M * N + rn[None, :] * M + rm[:, None]
            else:
                dst = C + batch * M * N + rm[:, None] * N + rn[None, :]
        if M % TM == 0 and N % TN == 0:
            if EVICT_C:
                tl.store(dst, val, eviction_policy="evict_first")
            else:
                tl.store(dst, val)
        else:
            mask = (rm[:, None] < M) & (rn[None, :] < N)
            if EVICT_C:
                tl.store(dst, val, mask, eviction_policy="evict_first")
            else:
                tl.store(dst, val, mask)
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @libentry()
    @triton.jit
    def _bmm_ws_kernel(
        A0,
        A1,
        B0,
        B1,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        SAB: tl.constexpr,
        SAR: tl.constexpr,
        SBB: tl.constexpr,
        SBC: tl.constexpr,
        BM0: tl.constexpr,
        BM1: tl.constexpr,
        BN0: tl.constexpr,
        BN1: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        SPLIT_M: tl.constexpr,
        CW0: tl.constexpr,
        CW1: tl.constexpr,
        PW: tl.constexpr,
        STAGES: tl.constexpr,
        GM: tl.constexpr,
        UNROLL: tl.constexpr,
        PERSIST_A: tl.constexpr,
        PERSIST_B: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        WIDE_OUT: tl.constexpr,
        EVICT_C: tl.constexpr,
    ):
        a0 = tle.gpu.alloc(
            (STAGES, BM0, BK), A0.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        b0 = tle.gpu.alloc(
            (STAGES, BN0, BK), B0.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        if NC == 2:
            if SPLIT_M:
                t = tle.gpu.alloc(
                    (STAGES, BM1, BK),
                    A1.dtype,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=True,
                )
            else:
                t = tle.gpu.alloc(
                    (STAGES, BN1, BK),
                    B1.dtype,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=True,
                )
            pipe = tle.pipe(
                capacity=STAGES,
                scope="cta",
                name="ab",
                readers=("r0", "r1"),
                a0=a0,
                b0=b0,
                t=t,
            )
            finish = tle.gpu.alloc_barriers(
                1, arrive_count=CW0 + CW1 + PW, init=tle.gpu.PENDING
            )
            r0_sync = tle.gpu.alloc_barriers(1, arrive_count=CW0, init=tle.gpu.PENDING)
            r1_sync = tle.gpu.alloc_barriers(1, arrive_count=CW1, init=tle.gpu.PENDING)
            f0: tl.constexpr = ("a0", "b0")
            f1: tl.constexpr = ("t", "b0") if SPLIT_M else ("a0", "t")
            tle.gpu.warp_specialize(
                [
                    (
                        _bmm_ws_consume,
                        (
                            pipe.reader("r0", fields=f0),
                            r0_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            SAB,
                            SAR,
                            SBB,
                            SBC,
                            BM0,
                            BM1,
                            BN0,
                            BN1,
                            BK,
                            NC,
                            SPLIT_M,
                            GM,
                            UNROLL,
                            0,
                            TRANSPOSED,
                            WIDE_OUT,
                            EVICT_C,
                        ),
                    ),
                    (
                        _bmm_ws_consume,
                        (
                            pipe.reader("r1", fields=f1),
                            r1_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            SAB,
                            SAR,
                            SBB,
                            SBC,
                            BM0,
                            BM1,
                            BN0,
                            BN1,
                            BK,
                            NC,
                            SPLIT_M,
                            GM,
                            UNROLL,
                            1,
                            TRANSPOSED,
                            WIDE_OUT,
                            EVICT_C,
                        ),
                    ),
                    (
                        _bmm_ws_produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A0,
                            A1,
                            B0,
                            B1,
                            M,
                            N,
                            K,
                            BM0,
                            BM1,
                            BN0,
                            BN1,
                            BK,
                            NC,
                            SPLIT_M,
                            GM,
                            STAGES,
                            UNROLL,
                            PERSIST_A,
                            PERSIST_B,
                        ),
                    ),
                ],
                worker_num_warps=[CW1, PW],
                worker_num_regs=[128, 24],
            )
        else:
            pipe = tle.pipe(
                capacity=STAGES,
                scope="cta",
                name="ab",
                readers=("r0",),
                a0=a0,
                b0=b0,
            )
            finish = tle.gpu.alloc_barriers(
                1, arrive_count=CW0 + PW, init=tle.gpu.PENDING
            )
            r0_sync = tle.gpu.alloc_barriers(1, arrive_count=CW0, init=tle.gpu.PENDING)
            tle.gpu.warp_specialize(
                [
                    (
                        _bmm_ws_consume,
                        (
                            pipe.reader("r0", fields=("a0", "b0")),
                            r0_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            SAB,
                            SAR,
                            SBB,
                            SBC,
                            BM0,
                            BM1,
                            BN0,
                            BN1,
                            BK,
                            NC,
                            SPLIT_M,
                            GM,
                            UNROLL,
                            0,
                            TRANSPOSED,
                            WIDE_OUT,
                            EVICT_C,
                        ),
                    ),
                    (
                        _bmm_ws_produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A0,
                            A1,
                            B0,
                            B1,
                            M,
                            N,
                            K,
                            BM0,
                            BM1,
                            BN0,
                            BN1,
                            BK,
                            NC,
                            SPLIT_M,
                            GM,
                            STAGES,
                            UNROLL,
                            PERSIST_A,
                            PERSIST_B,
                        ),
                    ),
                ],
                worker_num_warps=[PW],
                worker_num_regs=[24],
            )

    @libentry()
    @triton.jit
    def _panel_gemv_kernel(
        A,
        B,
        SA,
        SB,
        C,
        N: tl.constexpr,
        SAB: tl.constexpr,
        SBB: tl.constexpr,
        SBC: tl.constexpr,
    ):
        # View each K=(16*256) row as 16x256 so one SQMMA tile reduces 4 weight rows
        # against 1 activation row across arbitrary batch sizes and N tails.
        PANELS: tl.constexpr = 16
        WIDTH: tl.constexpr = 256
        ROWS: tl.constexpr = 4 * PANELS
        first = tl.program_id(0) * 4
        batch = tl.program_id(1)
        b = tle.gpu.alloc(
            (1, ROWS, WIDTH), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        a = tle.gpu.alloc(
            (1, PANELS, WIDTH), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        rb = tle.gpu.alloc_barriers(
            1, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=ROWS * WIDTH
        )
        ra = tle.gpu.alloc_barriers(
            1, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=PANELS * WIDTH
        )
        if _USE_TME_CACHE_POLICY:
            policy: tl.constexpr = tle.gpu.mthreads.TMECachePolicy(
                inner="none", outer="persist"
            )
            tle.gpu.copy(
                B,
                b.slot(0),
                (ROWS, WIDTH),
                ((batch * N + first) * PANELS, 0),
                barrier=rb[0],
                cache_policy=policy,
            )
        else:
            tle.gpu.copy(
                B,
                b.slot(0),
                (ROWS, WIDTH),
                ((batch * N + first) * PANELS, 0),
                barrier=rb[0],
            )
        tle.gpu.copy(A, a.slot(0), (PANELS, WIDTH), (batch * PANELS, 0), barrier=ra[0])
        cols = first + tl.arange(0, 4)
        valid_cols = cols < N
        b64 = batch.to(tl.int64)
        scale = tl.load(SA + b64 * SAB)
        scales = tl.load(SB + b64 * SBB + cols.to(tl.int64) * SBC, valid_cols, 0.0)
        tle.gpu.barrier_wait(rb[0], phaseIdx=0)
        tle.gpu.barrier_wait(ra[0], phaseIdx=0)
        acc = tle.gpu.wgmma(
            b.slot(0), a.slot(0), tl.zeros((ROWS, PANELS), tl.float32), trans_b=True
        )
        acc = tle.gpu.wgmma_wait(0, acc)
        row = tl.arange(0, ROWS)
        diag = tl.gather(
            tl.reshape(acc, (ROWS * PANELS,)), row * PANELS + row % PANELS, axis=0
        )
        terms = tl.reshape(diag, (4, PANELS))
        dots = tl.sum(terms, axis=1)

        # Recompute any near-cancelling dot on the exact E4M3 product lattice
        # (multiples of 2**-18); NaN dots fail the comparison and propagate.
        mag = tl.abs(terms)
        mass = tl.sum(mag, axis=1)
        risk = (mass >= 512.0) | (mass < 96.0) | (tl.min(mag, axis=1) == 0.0)
        threshold = tl.where(risk, mass / 128.0 + 4.0, mass / 1048576.0)
        recompute = valid_cols & (tl.abs(dots) <= threshold)
        lane = tl.arange(0, 4)
        pending = tl.sum(tl.where(recompute, 1 << lane, 0), 0)
        while pending != 0:
            col = tl.max(tl.where((pending & (1 << lane)) != 0, lane, 0), 0)
            exact = tl.zeros((2048,), tl.int64)
            for half in tl.static_range(2):
                k = tl.arange(0, 2048) + half * 2048
                x = tl.load(tle.gpu.local_ptr(a.slot(0), (k // WIDTH, k % WIDTH)))
                y = tl.load(
                    tle.gpu.local_ptr(b.slot(0), (col * PANELS + k // WIDTH, k % WIDTH))
                )
                prod = x.to(tl.float16).to(tl.float32) * y.to(tl.float16).to(tl.float32)
                exact += (prod * 262144.0).to(tl.int64)
            fixed = tl.sum(exact, axis=0).to(tl.float32) * (1.0 / 262144.0)
            dots = tl.where(lane == col, fixed, dots)
            pending = pending ^ (1 << col)
        tl.store(C + b64 * N + cols, dots * scale * scales, valid_cols)


@libentry()
@triton.jit
def _row_channel_gemv_kernel(
    A,
    B,
    SA,
    SB,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    SAB: tl.constexpr,
    SBB: tl.constexpr,
    SBC: tl.constexpr,
    EXACT_LATTICE: tl.constexpr,
):
    # Coalesced column loads for row-major contiguous B across any B, N, K.
    cols = tl.program_id(0) * 8 + tl.arange(0, 8)
    batch = tl.program_id(1).to(tl.int64)
    valid_n = cols < N
    rk = tl.arange(0, 256)
    a_base = A + batch * K
    b_base = B + batch * K * N
    if EXACT_LATTICE:
        total = tl.zeros((256, 8), tl.int64)
        invalid = tl.full((256, 8), False, tl.int1)
        for block in range(tl.cdiv(K, 256)):
            k = block * 256 + rk
            valid_k = k < K
            x = tl.load(a_base + k, valid_k, 0.0).to(tl.float16).to(tl.float32)
            y = tl.load(
                b_base + k[:, None].to(tl.int64) * N + cols[None, :],
                valid_k[:, None] & valid_n[None, :],
                0.0,
            )
            prod = x[:, None] * y.to(tl.float16).to(tl.float32)
            invalid = invalid | (prod != prod)
            total += (tl.where(prod == prod, prod, 0.0) * 262144.0).to(tl.int64)
        value = tl.sum(total, 0).to(tl.float32) * (1.0 / 262144.0)
        value = tl.where(tl.max(invalid.to(tl.int32), 0) != 0, float("nan"), value)
    else:
        acc = tl.zeros((256, 8), tl.float32)
        for block in range(tl.cdiv(K, 256)):
            k = block * 256 + rk
            valid_k = k < K
            x = tl.load(a_base + k, valid_k, 0.0).to(tl.float16).to(tl.float32)
            y = tl.load(
                b_base + k[:, None].to(tl.int64) * N + cols[None, :],
                valid_k[:, None] & valid_n[None, :],
                0.0,
            )
            acc += x[:, None] * y.to(tl.float16).to(tl.float32)
        value = tl.sum(acc, 0)
    scale_a = tl.load(SA + batch * SAB)
    scale_b = tl.load(SB + batch * SBB + cols.to(tl.int64) * SBC, valid_n, 0.0)
    tl.store(C + batch * N + cols, value * scale_a * scale_b, valid_n)


@libentry()
@triton.jit
def _nt_channel_gemv_kernel(
    A,
    B,
    SA,
    SB,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    SAB: tl.constexpr,
    SBB: tl.constexpr,
    SBC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # General packed-NT GEMV for arbitrary B, N, K when panel SQMMA does not apply.
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    batch = tl.program_id(1).to(tl.int64)
    valid_n = cols < N
    rk = tl.arange(0, BLOCK_K)
    a_base = A + batch * K
    b_base = B + batch * N * K + cols[:, None].to(tl.int64) * K
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + rk
        valid_k = k < K
        x = tl.load(a_base + k, valid_k, 0.0)
        y = tl.load(b_base + k[None, :], valid_n[:, None] & valid_k[None, :], 0.0)
        acc += x[None, :].to(tl.float16).to(tl.float32) * y.to(tl.float16).to(
            tl.float32
        )
    value = tl.sum(acc, axis=1)
    scale_a = tl.load(SA + batch * SAB)
    scale_b = tl.load(SB + batch * SBB + cols.to(tl.int64) * SBC, valid_n, 0.0)
    tl.store(C + batch * N + cols, value * scale_a * scale_b, valid_n)


@libentry()
@triton.jit
def _channel_bmm_kernel(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_BATCH: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    B_BATCH: tl.constexpr,
    BK_STRIDE: tl.constexpr,
    BN_STRIDE: tl.constexpr,
    C_BATCH: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    SA_BATCH: tl.constexpr,
    SA_ROW: tl.constexpr,
    SB_BATCH: tl.constexpr,
    SB_COL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DESCRIPTOR: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    batch = tl.program_id(2)
    pid = tl.program_id(0)
    grid_m, grid_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group = pid // (4 * grid_n)
    first_m = group * 4
    group_m = tl.minimum(grid_m - first_m, 4)
    local_pid = pid % (4 * grid_n)
    pm = first_m + local_pid % group_m
    pn = local_pid // group_m
    index_type: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    rm = pm.to(index_type) * BM + tl.arange(0, BM).to(index_type)
    rn = pn.to(index_type) * BN + tl.arange(0, BN).to(index_type)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # A single runtime K partition preserves MUSA's pipelined TME lowering.
    blocks = tl.cdiv(K, BK)
    start = tl.program_id(1) * blocks if DESCRIPTOR else 0
    for block in tl.range(start, tl.minimum(start + blocks, blocks)):
        if DESCRIPTOR:
            a = tl.load_tensor_descriptor(A, [batch * M + pm * BM, block * BK])
            bt = tl.load_tensor_descriptor(B, [batch * N + pn * BN, block * BK])
        else:
            kk = block.to(index_type) * BK + rk.to(index_type)
            a = tl.load(
                A + batch.to(tl.int64) * A_BATCH + rm[:, None] * AM + kk[None, :] * AK,
                (rm[:, None] < M) & (kk[None, :] < K),
                0.0,
            )
            bt = tl.load(
                B
                + batch.to(tl.int64) * B_BATCH
                + rn[:, None] * BN_STRIDE
                + kk[None, :] * BK_STRIDE,
                (rn[:, None] < N) & (kk[None, :] < K),
                0.0,
            )
        acc = tl.dot(a, tl.trans(bt), acc)
    sa = tl.load(SA + batch.to(index_type) * SA_BATCH + rm * SA_ROW, rm < M, 0.0)
    sb = tl.load(SB + batch.to(index_type) * SB_BATCH + rn * SB_COL, rn < N, 0.0)
    acc = acc * sa[:, None] * sb[None, :]
    offset = batch.to(tl.int64) * C_BATCH
    ptr = C + offset + rm[:, None].to(tl.int64) * CM + rn[None, :] * CN
    tl.store(ptr, acc, (rm[:, None] < M) & (rn[None, :] < N))


def _requires_wide_offsets(*tensors):
    for t in tensors:
        span = 0
        for size, stride in zip(t.shape, t.stride()):
            span += (size - 1) * stride
        if span >= 2**31:
            return True
    return False


def _supports_packed_tme(a, b, out):
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        _ALLOW_TME
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and batch * m < 2**31
        and batch * n < 2**31
        and k >= 16
        and k % 16 == 0
        and k < 2**31
        and a.is_contiguous()
        and b.stride() == (n * k, 1, k)
        and out.is_contiguous()
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
    )


@lru_cache(maxsize=512)
def _select_ws_config(batch, m, n, k, num_sms, has_multicast):
    """Select a pure-TLE WS SQMMA tile from (B, M, N, K, num_sms) with no shape table.

    Returns (bm0, bm1, bn0, bn1, bk, nc, split_m, cw0, cw1, stages, gm, unroll, transposed) or None.
    """
    if k < 256 or n < 64:
        return None
    # Small-M regime: CW=4 with deep BK fills SMs with lightweight single-consumer CTAs.
    if m <= 96:
        bk = min(512, max(128, _prev_power_of_2(k)))
        steps = triton.cdiv(k, bk)
        stages = min(3, max(2, steps)) if steps > 1 else 1
        if m <= 16:
            return (32, 32, 32, 32, bk, 1, False, 4, 4, stages, 1, 1, True)
        if m <= 32:
            return (32, 32, 32, 32, bk, 1, False, 4, 4, stages, 1, 1, False)
        if m <= 64:
            trans = n >= 2 * m
            em, en = (n, m) if trans else (m, n)
            bm = (
                32
                if batch * triton.cdiv(em, 32) * triton.cdiv(en, 32) <= 2 * num_sms
                else 64
            )
            # Avoid the MP31 64x64x128 3-stage repeated-launch barrier fault.
            if bm == 64 and bk == 128 and stages == 3:
                stages = 2
            return (bm, bm, 32, 32, bk, 1, False, 4, 4, stages, 1, 1, trans)
        return (64, 64, 32, 32, bk, 1, False, 4, 4, stages, 1, 1, n >= 2 * m)

    # Medium occupancy-limited regime: fit a single SM wave without spilling into wave 2.
    tiles_128x256 = batch * triton.cdiv(m, 128) * triton.cdiv(n, 256)
    if m <= 512 and tiles_128x256 < num_sms:
        if m <= 192 and batch * triton.cdiv(m, 64) * triton.cdiv(n, 64) <= num_sms:
            bk = min(512, max(128, _prev_power_of_2(k)))
            steps = triton.cdiv(k, bk)
            stages = min(3, max(2, steps)) if steps > 1 else 1
            if bk == 128 and stages == 3:
                stages = 2
            return (64, 64, 64, 64, bk, 1, False, 4, 4, stages, 2, 1, n >= 2 * m)
        if (
            m <= 224
            and has_multicast
            and n % 128 == 0
            and k >= 512
            and batch * triton.cdiv(m, 32) * triton.cdiv(n, 128) <= num_sms
        ):
            return (32, 32, 64, 64, 512, 2, False, 4, 4, 2, 2, 1, False)
        bk = min(256, max(128, _prev_power_of_2(k)))
        steps = triton.cdiv(k, bk)
        stages = min(3, max(2, steps)) if steps > 1 else 1
        if batch * triton.cdiv(m, 64) * triton.cdiv(n, 128) <= num_sms:
            if has_multicast and n % 128 == 0 and bk >= 256:
                return (64, 64, 64, 64, bk, 2, False, 4, 4, stages, 2, 1, False)
            return (64, 64, 128, 128, bk, 1, False, 8, 8, stages, 2, 1, False)
        # Wide-N matrices (e.g. 512x4096) use the large multi-consumer wave selector below.
        if not (m >= 256 and n >= 2048 and has_multicast):
            steps_128 = triton.cdiv(k, 128)
            stages_128 = min(4, max(2, steps_128)) if steps_128 > 1 else 1
            unroll = 4 if (steps_128 >= 4 and steps_128 % 4 == 0) else 1
            return (128, 128, 128, 128, 128, 1, False, 8, 8, stages_128, 4, unroll, False)

    # Large compute-bound regime: dual-consumer NC=2 WS with symmetric and asymmetric tiles.
    # Score candidate tiles by predicted SM-wave runtime:
    #   waves(B, M, N, num_sms) * per_wave_cost * (1 + 0.25 * padding_overhead).
    # Producer clamps secondary consumer starts to remain strictly in-bounds for arbitrary M, N.
    if has_multicast and m >= 128 and n >= 192:
        # (bm0, bm1, bn0, bn1, bk, split_m, cw0, cw1, max_stages, allow_unroll, wave_cost)
        candidates = []
        if m >= 256 and n > 192:
            candidates.append((256, 256, 128, 128, 64, False, 8, 8, 4, True, 1.00))
        if m > 128 and n >= 256:
            candidates.append((128, 64, 256, 256, 128, True, 8, 8, 3, False, 0.81))
        if m >= 256 and n > 128:
            candidates.append((256, 256, 128, 64, 128, False, 8, 8, 3, True, 0.86))
            candidates.append((256, 256, 128, 32, 128, False, 8, 4, 3, True, 0.82))
        if n > 192:
            candidates.append((128, 128, 128, 128, 128, False, 8, 8, 4, True, 0.64))

        best = None
        best_score = float("inf")
        for (
            bm0,
            bm1,
            bn0,
            bn1,
            bk,
            split_m,
            cw0,
            cw1,
            max_st,
            allow_ur,
            w_cost,
        ) in candidates:
            steps = triton.cdiv(k, bk)
            if steps < 2:
                continue
            tm = (bm0 + bm1) if split_m else bm0
            tn = bn0 if split_m else (bn0 + bn1)
            grid_m = triton.cdiv(m, tm)
            grid_n = triton.cdiv(n, tn)
            tiles = batch * grid_m * grid_n
            waves = triton.cdiv(tiles, num_sms)
            pad_ratio = (grid_m * tm * grid_n * tn) / (m * n)
            score = waves * w_cost * (1.0 + 0.25 * (pad_ratio - 1.0))
            if score < best_score:
                best_score = score
                stages = min(max_st, steps)
                unroll = 4 if (allow_ur and steps >= 4 and steps % 4 == 0) else 1
                if grid_n <= 4 and tm >= 192:
                    gm = 1
                elif grid_m * grid_n >= 1024:
                    gm = 2
                else:
                    gm = 4
                best = (
                    bm0,
                    bm1,
                    bn0,
                    bn1,
                    bk,
                    2,
                    split_m,
                    cw0,
                    cw1,
                    stages,
                    gm,
                    unroll,
                    False,
                )
        return best
    return None


def _launch_ws_bmm(a, b, sa, sb, out, cfg):
    batch, m, k = a.shape
    n = b.shape[2]
    bm0, bm1, bn0, bn1, bk, nc, split_m, cw0, cw1, stages, gm, unroll, transposed = cfg
    if transposed:
        em, en = n, m
        a0 = TensorDescriptor(b, [batch * n, k], [k, 1], [bm0, bk])
        a1 = (
            TensorDescriptor(b, [batch * n, k], [k, 1], [bm1, bk])
            if (nc == 2 and split_m and bm1 != bm0)
            else a0
        )
        b0 = TensorDescriptor(a, [batch * m, k], [k, 1], [bn0, bk])
        b1 = (
            TensorDescriptor(a, [batch * m, k], [k, 1], [bn1, bk])
            if (nc == 2 and not split_m and bn1 != bn0)
            else b0
        )
        s0, s1 = sb, sa
        s0b, s0r, s1b, s1c = sb.stride(0), sb.stride(2), sa.stride(0), sa.stride(1)
    else:
        em, en = m, n
        a0 = TensorDescriptor(a, [batch * m, k], [k, 1], [bm0, bk])
        a1 = (
            TensorDescriptor(a, [batch * m, k], [k, 1], [bm1, bk])
            if (nc == 2 and split_m and bm1 != bm0)
            else a0
        )
        b0 = TensorDescriptor(b, [batch * n, k], [k, 1], [bn0, bk])
        b1 = (
            TensorDescriptor(b, [batch * n, k], [k, 1], [bn1, bk])
            if (nc == 2 and not split_m and bn1 != bn0)
            else b0
        )
        s0, s1 = sa, sb
        s0b, s0r, s1b, s1c = sa.stride(0), sa.stride(1), sb.stride(0), sb.stride(2)

    tm = (bm0 + bm1) if (nc == 2 and split_m) else bm0
    tn = (bn0 + bn1) if (nc == 2 and not split_m) else bn0
    grid = (batch * triton.cdiv(em, tm) * triton.cdiv(en, tn),)
    wide_out = (
        batch * m * n >= 2**31
        or (batch - 1) * s0b + (em - 1) * s0r >= 2**31
        or (batch - 1) * s1b + (en - 1) * s1c >= 2**31
    )
    evict_c = nc == 2 and batch * m * n >= 1024 * 1024

    # Aspect-aware outer L2 persistence: keep the smaller, reused operand resident.
    if em > 2 * en:
        persist_a, persist_b = False, True
    elif en > 2 * em or em <= 512:
        persist_a, persist_b = True, (en * k <= 8 * 1024 * 1024)
    else:
        persist_a, persist_b = True, False

    options = {"num_warps": cw0, "num_stages": 1, "enable_backend_opt": True}
    if _HAS_WS_SCHEDULER_CONTROL:
        options["disable_max_ilp_scheduler"] = True
    _launch_bmm(
        _bmm_ws_kernel,
        grid,
        (
            a0,
            a1,
            b0,
            b1,
            out,
            s0,
            s1,
            em,
            en,
            k,
            s0b,
            s0r,
            s1b,
            s1c,
            bm0,
            bm1,
            bn0,
            bn1,
            bk,
            nc,
            split_m,
            cw0,
            cw1,
            4,
            stages,
            gm,
            unroll,
            persist_a,
            persist_b,
            transposed,
            wide_out,
            evict_c,
        ),
        options,
        tensors=7,
    )
    return out


def _launch_single_row_gemv(a, b, sa, sb, out, cap):
    batch, _, k = a.shape
    n = b.shape[2]
    # Contiguous row-major B: coalesced column loads with exact lattice for moderate K.
    if b.is_contiguous():
        options = {"num_warps": 8, "num_stages": 1}
        if _HAS_MTHREADS_GEMM_OPTS:
            options["llc_options"] = "-mtgpu-opt-level=1"
            options["enable_fp8_burst2"] = True
        _launch_bmm(
            _row_channel_gemv_kernel,
            (triton.cdiv(n, 8), batch),
            (
                a,
                b,
                sa,
                sb,
                out,
                n,
                k,
                sa.stride(0),
                sb.stride(0),
                sb.stride(2),
                k <= 65536,
            ),
            options,
            tensors=5,
        )
        return out

    # Single-shot 16x256 panel SQMMA GEMV when K matches the panel width.
    if (
        _HAS_WS
        and _ALLOW_TME
        and cap >= (3, 1)
        and k == _PANEL_GEMV_K
        and batch * n * _PANEL_GEMV_PANELS < 2**31
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
    ):
        aa = TensorDescriptor(
            a,
            [batch * _PANEL_GEMV_PANELS, _PANEL_GEMV_WIDTH],
            [_PANEL_GEMV_WIDTH, 1],
            [_PANEL_GEMV_PANELS, _PANEL_GEMV_WIDTH],
        )
        bb = TensorDescriptor(
            b,
            [batch * n * _PANEL_GEMV_PANELS, _PANEL_GEMV_WIDTH],
            [_PANEL_GEMV_WIDTH, 1],
            [4 * _PANEL_GEMV_PANELS, _PANEL_GEMV_WIDTH],
        )
        options = {"num_warps": 4, "num_stages": 1}
        if _HAS_MTHREADS_GEMM_OPTS:
            options["llc_options"] = "-mtgpu-opt-level=1"
        _launch_bmm(
            _panel_gemv_kernel,
            (triton.cdiv(n, 4), batch),
            (aa, bb, sa, sb, out, n, sa.stride(0), sb.stride(0), sb.stride(2)),
            options,
            tensors=5,
        )
        return out

    # General packed NT GEMV for any other K or device capability.
    block_n = 4 if n >= 4 else 1
    block_k = min(1024, max(64, triton.next_power_of_2(min(k, 1024))))
    _launch_bmm(
        _nt_channel_gemv_kernel,
        (triton.cdiv(n, block_n), batch),
        (
            a,
            b,
            sa,
            sb,
            out,
            n,
            k,
            sa.stride(0),
            sb.stride(0),
            sb.stride(2),
            block_n,
            block_k,
        ),
        {"num_warps": 8, "num_stages": 1},
        tensors=5,
    )
    return out


def _supports_channel_kernel(a, b, sa, sb, out):
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        batch > 0
        and m > 0
        and n > 0
        and k > 0
        and a.dtype == b.dtype
        and a.dtype in _FP8_DTYPES
        and out.dtype in _SUPPORTED_OUT_DTYPES
        and (
            (m >= 2 and n >= 16 and k >= 16)
            or _requires_wide_offsets(a, b, sa, sb, out)
        )
    )


def _launch_channel_bmm(a, b, sa, sb, out):
    batch, m, k = a.shape
    n = b.shape[2]
    cap, num_sms = _device_caps(a.device)
    descriptor = _supports_packed_tme(a, b, out)

    if descriptor and _HAS_WS and cap >= (3, 1) and out.dtype in _FLOAT_OUT_DTYPES:
        ws_cfg = _select_ws_config(batch, m, n, k, num_sms, _HAS_WS_MULTICAST)
        if ws_cfg is not None:
            return _launch_ws_bmm(a, b, sa, sb, out, ws_cfg)

    # Pipelined TME SQMMA or portable masked fallback.
    if descriptor and m >= 256 and n >= 256 and k >= 256:
        tiles_256 = batch * triton.cdiv(m, 256) * triton.cdiv(n, 256)
        if tiles_256 >= num_sms // 2:
            bm, bn, bk, stages, warps = 256, 256, 128, 3, 16
        else:
            bm, bn, bk, stages, warps = (
                128,
                128,
                min(256, _prev_power_of_2(k)),
                3,
                8,
            )
    elif descriptor and m >= 128 and n >= 128 and k >= 128:
        bm, bn = 128, 128
        bk = min(256, _prev_power_of_2(k))
        stages = min(3, triton.cdiv(k, bk))
        warps = 8
    elif descriptor:
        bm = max(16, min(64, triton.next_power_of_2(m)))
        bn = max(32, min(128, triton.next_power_of_2(n)))
        bk = min(256, max(16, _prev_power_of_2(k)))
        stages = min(3, triton.cdiv(k, bk))
        warps = 4
    else:
        bm = max(16, min(64, triton.next_power_of_2(m)))
        bn = 128 if n >= 128 else 64
        bk = min(256, max(32, triton.next_power_of_2(min(k, 256))))
        stages = 2 if k >= 256 else 1
        warps = 4

    wide_offsets = _requires_wide_offsets(a, b, sa, sb, out)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, batch)
    options = {"num_warps": warps, "num_stages": stages}
    if descriptor:
        options["enable_backend_opt"] = True
        if _HAS_MTHREADS_GEMM_OPTS and cap >= (3, 1):
            options["tme_issue_warp"] = True
        aa = TensorDescriptor(a, [batch * m, k], [k, 1], [bm, bk])
        bb = TensorDescriptor(b, [batch * n, k], [k, 1], [bn, bk])
    else:
        aa, bb = a, b

    args = (
        aa,
        bb,
        sa,
        sb,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        sa.stride(0),
        sa.stride(1),
        sb.stride(0),
        sb.stride(2),
        bm,
        bn,
        bk,
        descriptor,
        wide_offsets,
    )
    _launch_bmm(_channel_bmm_kernel, grid, args, options, tensors=5)
    return out


def bmm_w8a8_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    block_size: tuple[int, int, int] = (128, 128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP8 BMM with channel scales when block_size is (1, 1, K)."""
    logger.debug("GEMS_MTHREADS BMM_W8A8_FP8")
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("FP8 BMM expects three-dimensional operands")
    batch, rows, reduction = A.shape
    if B.shape[:2] != (batch, reduction):
        raise ValueError("FP8 BMM operands must have matching batch and K dimensions")
    if tuple(block_size) != (1, 1, reduction):
        return block_scaled_bmm(A, B, A_scale, B_scale, block_size, out_dtype, out)

    columns = B.shape[2]
    if A.dtype not in _FP8_DTYPES or B.dtype not in _FP8_DTYPES:
        raise TypeError("FP8 BMM requires FP8 inputs")
    if out_dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError("unsupported output dtype")
    if A_scale.shape != (batch, rows, 1) or B_scale.shape != (batch, 1, columns):
        raise ValueError("Channel scales must have shapes (B, M, 1) and (B, 1, N)")
    if out is None:
        out = torch.empty((batch, rows, columns), dtype=out_dtype, device=A.device)
    elif out.shape != (batch, rows, columns):
        raise ValueError("FP8 BMM output must have shape (B, M, N)")
    if A.device != B.device or A.device != out.device:
        raise ValueError("FP8 BMM inputs and output must be on the same device")
    if (
        A_scale.device != A.device
        or B_scale.device != A.device
        or A_scale.dtype != torch.float32
        or B_scale.dtype != torch.float32
    ):
        raise ValueError("Channel scales must be FP32 tensors on the input device")
    if out.dtype != out_dtype:
        raise ValueError("out_dtype must match out.dtype")

    if batch == 0 or rows == 0 or columns == 0:
        return out
    if reduction == 0:
        out.zero_()
        return out

    # General single-row FP8 GEMV for packed NT or contiguous KxN weights.
    if (
        rows == 1
        and A.dtype == B.dtype == torch.float8_e4m3fn
        and out_dtype in _FLOAT_OUT_DTYPES
        and A.is_contiguous()
        and (B.is_contiguous() or B.stride() == (columns * reduction, 1, reduction))
        and out.is_contiguous()
        and not _requires_wide_offsets(A, B, A_scale, B_scale, out)
    ):
        with torch_device_fn.device(A.device):
            cap, _ = _device_caps(A.device)
            return _launch_single_row_gemv(A, B, A_scale, B_scale, out, cap)

    if _supports_channel_kernel(A, B, A_scale, B_scale, out):
        with torch_device_fn.device(A.device):
            return _launch_channel_bmm(A, B, A_scale, B_scale, out)

    for index in range(batch):
        mm_w8a8_fp8_out(
            A[index],
            B[index],
            A_scale[index],
            B_scale[index],
            out_dtype=out_dtype,
            out=out[index],
        )
    return out
