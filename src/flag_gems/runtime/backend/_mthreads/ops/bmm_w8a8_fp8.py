# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8 as block_scaled_bmm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .mm_w8a8_fp8 import _HAS_WS, _launch_prepared, mm_w8a8_fp8_out

logger = logging.getLogger(__name__)


def _has_validated_compiler(*, ws=False, small_grid=False, mp31=False):
    # Restrict each fast path to builds tested with changing-input graph replay.
    # Older builds retain their existing descriptor and warp-specialized paths.
    packed = ("0.7.1.dev20261222", "0.7.1.dev20261224")
    if small_grid:
        packed += ("0.7.1.dev20261221",)
    pins = {
        "flagtree": ("0.7.0+mthreads3.6",),
        "flagtree-mthreads-musa5.3.0": (
            packed if small_grid or mp31 else ("0.7.1.dev20261207",)
        ),
    }
    for name, versions in pins.items():
        if (ws or small_grid or mp31) and name == "flagtree":
            continue
        try:
            dist = distribution(name)
            if (
                dist.version in versions
                and triton.__version__ == "3.6.0"
                and Path(dist.locate_file("triton/__init__.py")).resolve()
                == Path(triton.__file__).resolve()
            ):
                return True
        except PackageNotFoundError:
            pass
    return False


_VALIDATED_TME_COMPILER = _has_validated_compiler()
_SMALL_GRID_TME = _has_validated_compiler(small_grid=True)
_MP31_FAST_PATHS = _has_validated_compiler(mp31=True)
_HAS_CHANNEL_WS = _HAS_WS and _has_validated_compiler(ws=True)

if _HAS_CHANNEL_WS or _MP31_FAST_PATHS:
    import triton.experimental.tle.language as tle

if _HAS_CHANNEL_WS:

    @triton.jit
    def _index(
        pid,
        M: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GM: tl.constexpr,
    ):
        gm, gn = tl.cdiv(M, BM), tl.cdiv(N, BN)
        group = pid // (GM * gn)
        first = group * GM
        size = tl.minimum(gm - first, GM)
        local = pid % (GM * gn)
        return first + local % size, local // size

    @triton.jit
    def _produce(
        writer,
        A,
        B,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
    ):
        pm, pn = _index(tl.program_id(0), M, N, BM, BN, GM)
        batch = tl.program_id(1)
        for block in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            slot = writer.acquire(block)
            tle.gpu.copy(A, slot.a, (BM, BK), (batch * M + pm * BM, block * BK))
            tle.gpu.copy(B, slot.b, (BN, BK), (batch * N + pn * BN, block * BK))
            writer.commit(block)

    @triton.jit
    def _consume(
        reader,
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
    ):
        pm, pn = _index(tl.program_id(0), M, N, BM, BN, GM)
        batch = tl.program_id(1).to(tl.int64)
        acc = tl.zeros((BM, BN), tl.float32)
        for block in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            ready = reader.wait(block)
            acc = tle.gpu.wgmma(ready.slot.a, ready.slot.b, acc, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
            reader.release(block)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        sa = tl.load(SA + batch * SAB + rm.to(tl.int64) * SAR, rm < M, 0)
        sb = tl.load(SB + batch * SBB + rn.to(tl.int64) * SBC, rn < N, 0)
        acc = acc * sa[:, None] * sb[None, :]
        tl.store(
            C + batch * M * N + rm[:, None].to(tl.int64) * N + rn[None, :],
            acc,
            (rm[:, None] < M) & (rn[None, :] < N),
        )

    @libentry()
    @triton.jit
    def _channel_ws_kernel(
        A,
        B,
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        STAGES: tl.constexpr,
        GM: tl.constexpr,
        PW: tl.constexpr,
    ):
        aa = tle.gpu.alloc(
            (STAGES, BM, BK), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        bb = tle.gpu.alloc(
            (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        pipe = tle.pipe(
            capacity=STAGES, scope="cta", name="ab", readers=("r0",), a=aa, b=bb
        )
        tle.gpu.warp_specialize(
            [
                (
                    _consume,
                    (
                        pipe.reader("r0", fields=("a", "b")),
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
                        BM,
                        BN,
                        BK,
                        GM,
                    ),
                ),
                (_produce, (pipe.writer(), A, B, M, N, K, BM, BN, BK, GM)),
            ],
            worker_num_warps=[PW],
            worker_num_regs=[24],
        )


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
    # The launch fixes this axis to one; no split-K workspace is needed.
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


@lru_cache(maxsize=32)
def _is_mp31(device):
    # The key is the tensor's concrete device, never the current device.
    return torch.musa.get_device_capability(device) == (3, 1)


@libentry()
@triton.jit
def _packed_channel_kernel(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA_ROW: tl.constexpr,
    SB_COL: tl.constexpr,
):
    # The MUSA descriptor launcher expands every argument on every call.
    # For a single packed batch the only variable strides belong to the scales.
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, 32)
    pm, pn = pid % grid_m, pid // grid_m
    rm = pm * 32 + tl.arange(0, 32)
    rn = pn * 64 + tl.arange(0, 64)
    acc = tl.zeros((32, 64), dtype=tl.float32)
    blocks = tl.cdiv(K, 256)
    start = tl.program_id(1) * blocks
    for block in tl.range(start, tl.minimum(start + blocks, blocks)):
        a = tl.load_tensor_descriptor(A, [pm * 32, block * 256])
        bt = tl.load_tensor_descriptor(B, [pn * 64, block * 256])
        acc = tl.dot(a, tl.trans(bt), acc)
    sa = tl.load(SA + rm * SA_ROW, rm < M, 0.0)
    sb = tl.load(SB + rn * SB_COL, rn < N, 0.0)
    acc = acc * sa[:, None] * sb[None, :]
    ptr = C + rm[:, None] * N + rn[None, :]
    tl.store(ptr, acc, (rm[:, None] < M) & (rn[None, :] < N))


if _MP31_FAST_PATHS:

    @libentry()
    @triton.jit
    def _panel_gemv_kernel(A, B, SA, SB, C):
        # Each physical K row is a 16 x 256 view. One CTA loads a
        # single activation and four weight rows without repacking.
        PANELS: tl.constexpr = 16
        WIDTH: tl.constexpr = 256
        ROWS: tl.constexpr = 4 * PANELS
        first = tl.program_id(0) * 4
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
        # A weight tile is consumed once in this CTA. Hint reuse across
        # decoding steps only in the outer cache. Both copies run every call.
        policy: tl.constexpr = tle.gpu.mthreads.TMECachePolicy(
            inner="none", outer="persist"
        )
        tle.gpu.copy(
            B,
            b.slot(0),
            (ROWS, WIDTH),
            (first * PANELS, 0),
            barrier=rb[0],
            cache_policy=policy,
        )
        tle.gpu.copy(A, a.slot(0), (PANELS, WIDTH), (0, 0), barrier=ra[0])
        cols = first + tl.arange(0, 4)
        scale = tl.load(SA)
        scales = tl.load(SB + cols)
        tle.gpu.barrier_wait(rb[0], phaseIdx=0)
        tle.gpu.barrier_wait(ra[0], phaseIdx=0)
        acc = tle.gpu.wgmma(
            b.slot(0), a.slot(0), tl.zeros((ROWS, PANELS), tl.float32), trans_b=True
        )
        acc = tle.gpu.wgmma_wait(0, acc)
        # Only matching K panels contribute. A single flat gather picks
        # diagonals from four 16 x 16 products before the FP32 reduction.
        row = tl.arange(0, ROWS)
        diag = tl.gather(
            tl.reshape(acc, (ROWS * PANELS,)), row * PANELS + row % PANELS, axis=0
        )
        terms = tl.reshape(diag, (4, PANELS))
        dots = tl.sum(terms, axis=1)

        # A zero panel can hide terms lost inside SQMMA even when the
        # final dot is nonzero. Widen the cancellation test for sparse,
        # small or high-magnitude panels. These cutoffs are empirical.
        mag = tl.abs(terms)
        mass = tl.sum(mag, axis=1)
        risk = (mass >= 512.0) | (mass < 96.0) | (tl.min(mag, axis=1) == 0.0)
        threshold = tl.where(risk, mass / 128.0 + 4.0, mass / 1048576.0)
        # NaN dots fail this comparison and propagate to the output.
        recompute = tl.abs(dots) <= threshold
        lane = tl.arange(0, 4)
        pending = tl.sum(tl.where(recompute, 1 << lane, 0), 0)
        # All warps revisit the same exceptional column in shared memory.
        # E4M3 products are multiples of 2**-18. The scaled 4096-term
        # sum of finite products fits in 48 magnitude bits.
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
        tl.store(C + cols, dots * scale * scales)


@lru_cache(maxsize=128)
def _packed_map(device, address, rows, k, tile, bk):
    # TME takes an immutable map by value. The key describes the live input
    # address and full layout on this device, without retaining any tensor.
    # E4M3 uses the unsigned byte format (1), one byte per element, zero fill.
    encode = triton.runtime.driver.active.utils.fill_tme_descriptor
    desc = encode(address, [rows, k], [tile, bk], 1, 1, 0)
    return desc, rows, k, k, 1


_PACKED_LAUNCHES = {}


def _can_launch_packed(launcher, bm, bn, bk, nconstants):
    # Only use the expanded ABI of the two validated MP31 builds. Keep
    # Triton's wrapper for debugging, scratch storage and other signatures.
    return (
        getattr(launcher, "global_scratch_size", None) == 0
        and not getattr(launcher, "_debug_enabled", True)
        and getattr(launcher, "_signature_types", None)
        == [
            f"tensordesc<fp8e4nv[{bm}, {bk}]>",
            f"tensordesc<fp8e4nv[{bn}, {bk}]>",
            "*fp32",
            "*fp32",
            "*bf16",
        ]
        + ["constexpr"] * nconstants
        and getattr(launcher, "_tensordesc_meta", None)
        == [
            {"block_size": [bm, bk], "elem_bits": 8},
            {"block_size": [bn, bk], "elem_bits": 8},
        ]
        and callable(getattr(launcher, "launch", None))
        and callable(
            getattr(triton.runtime.driver.active.utils, "fill_tme_descriptor", None)
        )
    )


def _launch_packed(kernel, grid, a, b, sa, sb, out, layout, tiles, constants, options):
    # All callers use aligned packed E4M3 operands and a BF16 output. The
    # launch depends on the flattened layout and scale/output alignment,
    # while each by-value map below is keyed on the live input address.
    device = a.device
    rows, cols, k = layout
    bm, bn, bk = tiles
    key = (
        kernel,
        device,
        grid,
        layout,
        tiles,
        constants,
        tuple(options.items()),
        sa.data_ptr() % 16,
        sb.data_ptr() % 16,
        out.data_ptr() % 16,
    )
    if not kernel.kernel_cache[device.index]:
        _PACKED_LAUNCHES.clear()
    compiled = _PACKED_LAUNCHES.get(key)
    if compiled is not None:
        rt = triton.knobs.runtime
        # Let the normal launch build metadata for tracing/profiling hooks.
        hooks = (rt.launch_enter_hook, rt.launch_exit_hook)
        if all(h is None or getattr(h, "calls", None) == [] for h in hooks):
            stream = triton.runtime.driver.active.get_current_stream(device.index)
            aa = _packed_map(device, a.data_ptr(), rows, k, bm, bk)
            bb = _packed_map(device, b.data_ptr(), cols, k, bn, bk)
            compiled.run.launch(
                *grid,
                stream,
                compiled.function,
                compiled.packed_metadata,
                None,
                None,
                None,
                *aa,
                *bb,
                sa,
                sb,
                out,
                *constants,
            )
            return

    aa = TensorDescriptor(a, [rows, k], [k, 1], [bm, bk])
    bb = TensorDescriptor(b, [cols, k], [k, 1], [bn, bk])
    compiled, _ = kernel[grid](aa, bb, sa, sb, out, *constants, **options)
    if _can_launch_packed(compiled.run, bm, bn, bk, len(constants)):
        if len(_PACKED_LAUNCHES) >= 128:
            _PACKED_LAUNCHES.clear()
        _PACKED_LAUNCHES[key] = compiled


@libentry()
@triton.jit
def _row_channel_gemv_kernel(A, B, SA, SB, C, N: tl.constexpr):
    # Row-major B cannot use the packed panel loads. Keep coalesced
    # column loads and accumulate E4M3 products on their exact lattice.
    cols = tl.program_id(0) * 8 + tl.arange(0, 8)
    rk = tl.arange(0, 256)
    total = tl.zeros((256, 8), tl.int64)
    invalid = tl.full((256, 8), False, tl.int1)
    for i in range(16):
        k = i * 256 + rk
        x = tl.load(A + k).to(tl.float16).to(tl.float32)
        y = tl.load(B + k[:, None] * N + cols[None, :], cols[None, :] < N, 0.0)
        prod = x[:, None] * y.to(tl.float16).to(tl.float32)
        invalid = invalid | (prod != prod)
        total += (tl.where(prod == prod, prod, 0.0) * 262144.0).to(tl.int64)
    value = tl.sum(total, 0).to(tl.float32) * (1.0 / 262144.0)
    value = tl.where(tl.max(invalid.to(tl.int32), 0) != 0, float("nan"), value)
    scale = tl.load(SB + cols, cols < N, 0.0)
    tl.store(C + cols, value * tl.load(SA) * scale, cols < N)


@libentry()
@triton.jit
def _channel_gemv_kernel(
    A,
    B,
    SA,
    SB,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tl.static_assert(N % BLOCK_N == 0 and K % BLOCK_K == 0)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for i in tl.static_range(0, K // BLOCK_K):
        k = i * BLOCK_K + rk
        x = tl.load(A + k)
        y = tl.load(B + cols[:, None] * K + k[None, :])
        # Broadcast before widening for vectorized conversion on MUSA.
        # All E4M3 values fit FP16. Multiply and accumulate in FP32.
        acc += x[None, :].to(tl.float16).to(tl.float32) * y.to(tl.float16).to(
            tl.float32
        )
    value = tl.sum(acc, axis=1)
    tl.store(C + cols, value * tl.load(SA) * tl.load(SB + cols))


def _requires_wide_offsets(*tensors):
    return any(
        sum((size - 1) * stride for size, stride in zip(t.shape, t.stride())) >= 2**31
        for t in tensors
    )


def _supports_channel_kernel(a, b, sa, sb, out):
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        batch > 0
        and m > 0
        and n > 0
        and a.dtype == b.dtype
        and a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        and out.dtype
        in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
        and (
            (m >= 4 and n >= 32 and k >= 32)
            or _requires_wide_offsets(a, b, sa, sb, out)
        )
    )


def _launch_channel_bmm(a, b, sa, sb, out):
    batch, m, k = a.shape
    n = b.shape[2]
    if k >= 2048 and m <= 192:
        bm = 16 if m <= 32 else (32 if m <= 96 else 64)
        bn, bk, stages, warps = 64, (512 if m <= 96 else 256), 3, 4
    elif k >= 2048 and m <= 256:
        bm, bn, bk, stages, warps = 64, 64, 256, 3, 4
    elif k >= 2048 and m <= 384:
        bm, bn, bk, stages, warps = 64, 128, 256, 3, 4
    elif k >= 2048 and m <= 512:
        bm, bn, bk, stages, warps = 128, 128, 256, 3, 8
    elif k == 256 and n >= 4096 and 128 <= m <= 512:
        # One K tile avoids a second loop iteration on short, wide matrices.
        bm, bn, bk, stages, warps = 64, 128, 256, 1, 4
    elif m >= 1024 and n >= 256 and k >= 256:
        bm = 128 if m < 2048 else 256
        bn, bk, stages, warps = 256, 128, 3, (8 if m < 2048 else 16)
    else:
        bm = max(16, min(64, triton.next_power_of_2(m)))
        bn = 128 if n >= 128 else 64
        bk, stages = 128, (2 if k >= 256 else 1)
        warps = 4
    small_grid = (
        batch == 1
        and 96 < m <= 128
        and 512 <= n <= 1024
        and 2048 <= k <= 4096
        and out.dtype == torch.bfloat16
    )
    # Fully tiled MP31 batches can share one pair of descriptors. A tile
    # never crosses the batch boundary in the flattened M or N dimension.
    tiled = (
        _MP31_FAST_PATHS
        and not small_grid
        and out.dtype == torch.bfloat16
        and batch <= 8
        and 16 <= m <= 8192
        and m % (16 if m < 128 else 128) == 0
        and 512 <= n <= 8192
        and n % 128 == 0
        and 1024 <= k <= 4096
        and k % 256 == 0
        and _is_mp31(a.device)
    )
    # Limit TME to validated packed inputs. Padded pitches and strided outputs
    # retain a native masked FP8 dot with their explicit tensor strides.
    descriptor = (
        (_VALIDATED_TME_COMPILER or (small_grid and _SMALL_GRID_TME) or tiled)
        and a.dtype == torch.float8_e4m3fn
        and batch * m < 2**31
        and batch * n < 2**31
        and k < 2**31
        and k >= 16
        and k % 16 == 0
        and a.is_contiguous()
        and b.stride() == (n * k, 1, k)
        and out.is_contiguous()
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
    )
    if (
        descriptor
        and _HAS_CHANNEL_WS
        and out.dtype == torch.bfloat16
        and m >= 8192
        and n >= 4096
        and 512 <= k <= 2048
    ):
        # Wide, short-K matrices benefit from an independent producer/consumer
        # pipeline. Keep the ordinary loop for long-K and smaller geometries.
        bm, bn, bk = 256, 256, 64
        aa = TensorDescriptor(a, [batch * m, k], [k, 1], [bm, bk])
        bb = TensorDescriptor(b, [batch * n, k], [k, 1], [bn, bk])
        _channel_ws_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn), batch)](
            aa,
            bb,
            out,
            sa,
            sb,
            m,
            n,
            k,
            sa.stride(0),
            sa.stride(1),
            sb.stride(0),
            sb.stride(2),
            bm,
            bn,
            bk,
            3,
            4,
            4,
            num_warps=16,
            num_stages=1,
            enable_backend_opt=True,
        )
        return out
    # Double the CTA count and overlap the long K loop on small, packed grids.
    small_grid = descriptor and small_grid
    tiled = descriptor and tiled
    if small_grid:
        bm, stages = 32, 4
    elif tiled:
        # Keep enough independent CTAs on narrow grids. Once the grid
        # fills the device, wider tiles reuse both operands across warps.
        if m < 128:
            bm, bn, bk, stages, warps = 16, 64, 256, 4, 4
        elif m == 128:
            bm, bn, bk, stages, warps = 64, 64, 128, 4, 4
        elif m % 256 == n % 256 == 0 and batch * (m // 256) * (n // 256) >= 32:
            bm, bn, bk, stages, warps = 256, 256, 128, 3, 16
        else:
            bm, bn, bk, stages, warps = 128, 128, 256, 3, 8
    # Split small channel matrices across more CTAs and consume K in one
    # tile. Restrict the larger K tile to packed, validated descriptors.
    elif (
        descriptor
        and 16 <= m <= 128
        and 32 <= n <= 128
        and k in (64, 128, 256)
        and batch <= 4
        and out.dtype == torch.bfloat16
    ):
        bm, bn, bk, stages, warps = min(32, triton.next_power_of_2(m)), 32, k, 1, 4
    if not descriptor:
        # Keep register/shared-memory use bounded on unvalidated compilers and
        # for dtypes/layouts whose descriptor path is deliberately disabled.
        bm, bn, bk = min(bm, 64), min(bn, 128), min(bk, 256)
        stages, warps = min(stages, 2), 4
    # The small grid bounds all packed matrix offsets. Scale views can still
    # have arbitrary strides, even when there is only one batch.
    if small_grid:
        last_scale = max((m - 1) * sa.stride(1), (n - 1) * sb.stride(2))
        wide_offsets = last_scale >= 2**31
    else:
        wide_offsets = _requires_wide_offsets(a, b, sa, sb, out)
    # MP31 issues each uniform descriptor load from one warp. This path
    # only handles a single contiguous output whose offsets fit in int32.
    # Retain the original scheduler on narrower, underfilled grids.
    single_batch = (
        small_grid
        and n >= 768
        and _MP31_FAST_PATHS
        and not wide_offsets
        and _is_mp31(a.device)
    )
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, batch)
    options = {"num_warps": warps, "num_stages": stages}
    if descriptor:
        options["enable_backend_opt"] = True
    constants = (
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
    if single_batch or tiled:
        options["tme_issue_warp"] = True
        kernel = _channel_bmm_kernel
        if single_batch:
            kernel = _packed_channel_kernel
            constants = (m, n, k, sa.stride(1), sb.stride(2))
        _launch_packed(
            kernel,
            grid,
            a,
            b,
            sa,
            sb,
            out,
            (batch * m, batch * n, k),
            (bm, bn, bk),
            constants,
            options,
        )
        return out
    if descriptor:
        a = TensorDescriptor(a, [batch * m, k], [k, 1], [bm, bk])
        b = TensorDescriptor(b, [batch * n, k], [k, 1], [bn, bk])
    args = (a, b, sa, sb, out, *constants)
    if small_grid:
        _launch_prepared(_channel_bmm_kernel, grid, args, options, tensors=5)
    else:
        _channel_bmm_kernel[grid](*args, **options)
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
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    if A.dtype not in fp8_dtypes or B.dtype not in fp8_dtypes:
        raise TypeError("FP8 BMM requires FP8 inputs")
    if out_dtype not in (*fp8_dtypes, torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("unsupported output dtype")
    if A_scale.shape != (batch, rows, 1) or B_scale.shape != (batch, 1, columns):
        raise ValueError("Channel scales must have shapes (B, M, 1) and (B, 1, N)")
    if out is None:
        out = torch.empty((batch, rows, columns), dtype=out_dtype, device=A.device)
    elif out.shape != (batch, rows, columns):
        raise ValueError("FP8 BMM output must have shape (B, M, N)")
    if A.device != B.device or A.device != out.device:
        raise ValueError("FP8 BMM inputs and output must be on the same device")
    for scale in (A_scale, B_scale):
        if scale.device != A.device or scale.dtype != torch.float32:
            raise ValueError("Channel scales must be FP32 tensors on the input device")
    if out.dtype != out_dtype:
        raise ValueError("out_dtype must match out.dtype")
    # The single-row kernels handle packed NT and contiguous K x N weights.
    if (
        _MP31_FAST_PATHS
        and batch == rows == 1
        and reduction == 4096
        and 768 <= columns <= 4096
        and columns % 4 == 0
        and A.dtype == B.dtype == torch.float8_e4m3fn
        and out_dtype == torch.bfloat16
        and A.is_contiguous()
        and (
            (
                B.stride() == (columns * reduction, 1, reduction)
                and (columns <= 1536 or _is_mp31(A.device))
            )
            or (columns <= 1536 and B.is_contiguous() and _is_mp31(A.device))
        )
        and B_scale.stride(2) == 1
        and out.is_contiguous()
        and A.data_ptr() % 16 == B.data_ptr() % 16 == 0
    ):
        with torch_device_fn.device(A.device):
            if B.is_contiguous():
                _launch_prepared(
                    _row_channel_gemv_kernel,
                    (triton.cdiv(columns, 8),),
                    (A, B, A_scale, B_scale, out, columns),
                    dict(
                        num_warps=8,
                        num_stages=1,
                        llc_options="-mtgpu-opt-level=1",
                        enable_fp8_burst2=True,
                    ),
                    tensors=5,
                )
                return out
            if _is_mp31(A.device):
                _launch_packed(
                    _panel_gemv_kernel,
                    (columns // 4, 1, 1),
                    A,
                    B,
                    A_scale,
                    B_scale,
                    out,
                    (16, columns * 16, 256),
                    (16, 64, 256),
                    (),
                    dict(num_warps=4, num_stages=1, llc_options="-mtgpu-opt-level=1"),
                )
                return out
            _launch_prepared(
                _channel_gemv_kernel,
                (columns // 4,),
                (A, B, A_scale, B_scale, out, columns, reduction, 4, 1024),
                dict(num_warps=8, num_stages=1),
                tensors=5,
            )
        return out
    if _supports_channel_kernel(A, B, A_scale, B_scale, out):
        # BMM owns its dispatch and batching; standalone MM retains its policy.
        with torch_device_fn.device(A.device):
            return _launch_channel_bmm(A, B, A_scale, B_scale, out)
    # Preserve MM's existing support for other dtypes and tensor layouts.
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
