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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from ..utils.pointwise_dynamic import pointwise_dynamic
from ..utils.tle_copy import tle_copy

logger = logging.getLogger(__name__)


@triton.jit
def _strided_copy_kernel(
    dst,
    src,
    N,
    D0,
    D1,
    D2,
    D3,
    D4,
    D5,
    D6,
    D7,
    SS0,
    SS1,
    SS2,
    SS3,
    SS4,
    SS5,
    SS6,
    SS7,
    DS0,
    DS1,
    DS2,
    DS3,
    DS4,
    DS5,
    DS6,
    DS7,
    BLOCK: tl.constexpr,
):
    # Elementwise same-shape strided copy: dst[i] = src[i] over the logical
    # index space (dims D0..D7 outermost-first, front-padded with 1s). No
    # native copy_/copy primitives: every lane's source/destination offset is
    # computed from the two stride vectors.
    pid = tl.program_id(axis=0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < N
    idx = offs
    i7 = idx % D7
    idx = idx // D7
    i6 = idx % D6
    idx = idx // D6
    i5 = idx % D5
    idx = idx // D5
    i4 = idx % D4
    idx = idx // D4
    i3 = idx % D3
    idx = idx // D3
    i2 = idx % D2
    idx = idx // D2
    i1 = idx % D1
    i0 = idx // D1
    s_off = (
        i0 * SS0
        + i1 * SS1
        + i2 * SS2
        + i3 * SS3
        + i4 * SS4
        + i5 * SS5
        + i6 * SS6
        + i7 * SS7
    )
    d_off = (
        i0 * DS0
        + i1 * DS1
        + i2 * DS2
        + i3 * DS3
        + i4 * DS4
        + i5 * DS5
        + i6 * DS6
        + i7 * DS7
    )
    vals = tl.load(src + s_off, mask=mask)
    tl.store(dst + d_off, vals, mask=mask)


def _strided_copy(dst, src):
    assert tuple(dst.shape) == tuple(src.shape), "shape mismatch"
    n = dst.numel()
    if n:
        try:
            if tle_copy(src, dst):
                return dst
        except Exception:  # noqa: BLE001 - unsupported layout -> own kernel
            logger.debug("tle_copy declined the strided copy; using the gem kernel")
        dims = list(src.shape)
        ss = list(src.stride())
        ds = list(dst.stride())
        pad = 8 - len(dims)
        assert pad >= 0, "strided copy supports up to 8 dims"
        dims = [1] * pad + dims
        ss = [0] * pad + ss
        ds = [0] * pad + ds
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        with torch_device_fn.device(dst.device):
            _strided_copy_kernel[grid](
                dst,
                src,
                n,
                *dims,
                *ss,
                *ds,
                BLOCK=BLOCK,
            )
    return dst


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


def _prev_pow2(x):
    x = max(1, int(x))
    return 1 << (x.bit_length() - 1)


# ------------------------  forward -------------------------------
# XPU dispatch (probed on XPU 5, 2026-08-19): the old masked 2D multirow
# [TILE_M, N] tile and the per-row online inner kernel are 20-100x slower
# than the special_log_softmax-style paths (measured): (4096,4096) 14.7ms,
# (10000,256) 3.0ms, (10000,65536) 1548ms. Replaced with:
#   * N <= 4096: single-pass [TILE_M, N] tile with order-preserving uint32-key
#     integer max (the fp wide-row tl.max is a serial chain on XPU; int-key
#     max ~2-4x faster), TILE_M bucketed by N, always-true row mask compiled
#     away (NEED_MASK); a masked tail launch covers M % TILE_M != 0 rows.
#   * N > 4096: chunk split partial/combine/pass with FLAT grids and
#     pid*BN (BN constexpr) offsets -> contiguous block DMA (runtime
#     row*N + c*BN offsets collapse to discrete gathers on XPU, 20-60x slower).
#     Full 8192-wide chunks are unmasked (masked column tiles miscompile);
#     a non-multiple tail is split into <= 4096-lane 1D masked pieces
#     (masked reduces are exact up to 4096 lanes). A fused combine+pass
#     kernel miscompiles on this backend -> 3-kernel structure.
# The per-row online inner kernel below is kept for the K>1 (interior-dim)
# path only (grid=(M*K,)); the old masked 2D multirow kernel is removed.
FWD_MULTIROW_MAX_N = 4096  # single-pass 2D tile family (<= 8K elems/prog)
FWD_CHUNK_BN = 8192  # big-N chunk width (tl.sum/tl.max lane-safety bound)
FWD_TAIL_PIECE = 4096  # masked 1D tail pieces kept <= 4096 lanes (exact)
# TILE_M buckets per N (probed XPU 5). Non-power-of-2 N < 64 needs TILE_M>=64
# to compile correctly; handled in the dispatch.
FWD_N_TILE_M = [(16, 64), (64, 32), (256, 16), (512, 64), (1024, 32), (4096, 16)]


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit
def log_softmax_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    OUTPUT_K: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    outer = pid_m // OUTPUT_K
    inner = pid_m % OUTPUT_K
    input_base = pid_m * N
    output_base = outer * N * OUTPUT_K + inner
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        input_offset = input_base + n_offsets
        output_offset = output_base + n_offsets * OUTPUT_K
        mask = n_offsets < N
        inp = tl.load(input_ptr + input_offset, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        m = tl.max(inp, 0)
        e = tl.exp(inp - m)
        z = tl.sum(e, 0)
        log_z = tl.log(z)
        out = inp - m - log_z
        tl.store(output_ptr + output_offset, out, mask=mask)
    else:
        m = tl.full([TILE_N], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_N], value=0.0, dtype=tl.float32)
        input_ptr += input_base
        output_ptr += output_base

        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, previous_multiple, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets).to(tl.float32)
            m_new = tl.maximum(m, inp)
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new
        # specialize the last (partial) iteration
        for start_n in range(previous_multiple, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(input_ptr + n_offsets, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            m_new = tl.maximum(m, inp)
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new

        m_reduced = tl.max(m, 0)
        z = tl.sum(z * tl.exp(m - m_reduced), 0)
        m = m_reduced
        log_z = tl.log(z)

        previous_multiple = prev_multiple_of(N, TILE_N)
        # specialize the first store iteration
        for start_n in range(0, TILE_N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(
                input_ptr + n_offsets,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            o = inp - m - log_z
            tl.store(output_ptr + n_offsets * OUTPUT_K, o, mask=mask)
        for start_n in range(TILE_N, N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets, eviction_policy="evict_first").to(
                tl.float32
            )
            o = inp - m - log_z
            tl.store(output_ptr + n_offsets * OUTPUT_K, o)


FWD_MULTIROW_MAX_N = 4096  # single-pass 2D tile family (<= 8K elems/prog)
FWD_CHUNK_BN = 8192  # big-N chunk width (tl.sum/tl.max lane-safety bound)
FWD_TAIL_PIECE = 4096  # masked 1D tail pieces kept <= 4096 lanes (exact)
# TILE_M buckets per N (probed XPU 5). Non-power-of-2 N < 64 needs TILE_M>=64
# to compile correctly; handled in the dispatch.
# Probed on XPU 3 (2026-12-24): larger tiles cut the cross-core row reduction
# (N=512 -> 64 rows/program: 432->248us, N=1024 -> 32 rows: 27.7->24.4us).
# fp32 N=4096 uses the same 16-row tile with buffer_size_limit=4096 (306 vs
# 335us at the 2048 default; see _fwd_singlepass).
FWD_N_TILE_M = [(16, 64), (64, 32), (256, 16), (512, 64), (1024, 32), (4096, 16)]
FWD_KEY_MAX_N = 64  # singlepass rows wider than this use the exact tl.max


@triton.jit
def _k_fwd_key_u32(bits):
    return bits ^ (0x80000000 | (bits >> 31))


@triton.jit
def _k_fwd_decode_key(m_key):
    return (m_key ^ (0x80000000 | ((m_key >> 31) ^ 1))).to(tl.float32, bitcast=True)


@libentry()
@triton.jit
def log_softmax_kernel_singlepass(
    output_ptr,
    input_ptr,
    M,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
    NEED_MASK: tl.constexpr,
    USE_KEY: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    n_offsets = tl.arange(0, N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]
    if NEED_MASK:
        mask = m_offsets[:, None] < M
        inp = tl.load(input_ptr + offsets, mask=mask, other=-float("inf")).to(
            tl.float32
        )
    else:
        inp = tl.load(input_ptr + offsets).to(tl.float32)
    if USE_KEY:
        bits = inp.to(tl.uint32, bitcast=True)
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(bits), 1))
    else:
        m = tl.max(inp, 1)
    e = tl.exp(inp - m[:, None])
    z = tl.sum(e, 1)
    out = inp - m[:, None] - tl.log(z)[:, None]
    if NEED_MASK:
        tl.store(output_ptr + offsets, out, mask=mask)
    else:
        tl.store(output_ptr + offsets, out)


@libentry()
@triton.jit
def log_softmax_kernel_singlepass_tail(
    output_ptr,
    input_ptr,
    M,
    ROW_START,
    N,
    TILE_N: tl.constexpr,
    USE_KEY: tl.constexpr,
):
    """Masked tail rows of the singlepass tile: one program per row, grid =
    M - ROW_START. 1D per-row masked load/store (exact on XPU), unlike the
    2D row-masked tile whose store is not honored."""
    pid = ext.program_id(0)
    n_offsets = tl.arange(0, TILE_N)
    off = (ROW_START + pid) * N + n_offsets
    mask = n_offsets < N
    x = tl.load(input_ptr + off, mask=mask, other=-float("inf")).to(tl.float32)
    if USE_KEY:
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(x.to(tl.uint32, bitcast=True)), 0))
    else:
        m = tl.max(x, 0)
    z = tl.sum(tl.exp(x - m), 0)
    out = x - m - tl.log(z)
    tl.store(output_ptr + off, out, mask=mask)


@libentry()
@triton.jit
def log_softmax_kernel_chunk(
    partial_m_ptr,
    partial_z_ptr,
    input_ptr,
    C_FULL,
    C,
    BLOCK_N: tl.constexpr,
    USE_KEY: tl.constexpr,
):
    """Flat (row*C_FULL + c) grid; offsets = pid*BN (BN constexpr -> the
    [M*C_FULL, BN] read is contiguous, block DMA on XPU). Partial (m_c, z_c)
    stored at row*C + c."""
    pid = ext.program_id(0)
    row = pid // C_FULL
    c = pid % C_FULL
    n_offsets = tl.arange(0, BLOCK_N)
    off = pid * BLOCK_N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    if USE_KEY:
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(x.to(tl.uint32, bitcast=True)), 0))
    else:
        m = tl.max(x, 0)
    z = tl.sum(tl.exp(x - m), 0)
    tl.store(partial_m_ptr + row * C + c, m)
    tl.store(partial_z_ptr + row * C + c, z)


@libentry()
@triton.jit
def log_softmax_chunk_combine(
    m_ptr,
    log_z_ptr,
    partial_m_ptr,
    partial_z_ptr,
    C,
    C2: tl.constexpr,
):
    """Combine row partials -> (row max, log-sum-exp); row stride = C."""
    pid = ext.program_id(0)
    c_offsets = tl.arange(0, C2)
    cmask = c_offsets < C
    po = pid * C + c_offsets
    mc = tl.load(partial_m_ptr + po, mask=cmask, other=-float("inf"))
    zc = tl.load(partial_z_ptr + po, mask=cmask, other=0.0)
    m = tl.max(mc, 0)
    z = tl.sum(zc * tl.exp(mc - m), 0)
    log_z = tl.log(z)
    tl.store(m_ptr + pid, m)
    tl.store(log_z_ptr + pid, log_z)


@libentry()
@triton.jit
def log_softmax_chunk_pass(
    output_ptr,
    input_ptr,
    m_ptr,
    log_z_ptr,
    C_FULL,
    C,
    BLOCK_N: tl.constexpr,
):
    """Flat grid (M*C_FULL): second read (offset = pid*BN) -> out."""
    pid = ext.program_id(0)
    row = pid // C_FULL
    m = tl.load(m_ptr + row)
    log_z = tl.load(log_z_ptr + row)
    n_offsets = tl.arange(0, BLOCK_N)
    off = pid * BLOCK_N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    tl.store(output_ptr + off, x - m - log_z)


@libentry()
@triton.jit
def log_softmax_chunk_strided(
    partial_m_ptr,
    partial_z_ptr,
    input_ptr,
    N,
    C_FULL,
    C,
    BLOCK_N: tl.constexpr,
    USE_KEY: tl.constexpr,
):
    """Flat (row*C_FULL + c) grid with per-row base offsets (needed when
    N % BN != 0: the flat pid*BN form drifts by the row tail)."""
    pid = ext.program_id(0)
    row = pid // C_FULL
    c = pid % C_FULL
    n_offsets = tl.arange(0, BLOCK_N)
    off = row * N + c * BLOCK_N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    if USE_KEY:
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(x.to(tl.uint32, bitcast=True)), 0))
    else:
        m = tl.max(x, 0)
    z = tl.sum(tl.exp(x - m), 0)
    tl.store(partial_m_ptr + row * C + c, m)
    tl.store(partial_z_ptr + row * C + c, z)


@libentry()
@triton.jit
def log_softmax_chunk_pass_strided(
    output_ptr,
    input_ptr,
    m_ptr,
    log_z_ptr,
    N,
    C_FULL,
    C,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    row = pid // C_FULL
    m = tl.load(m_ptr + row)
    log_z = tl.load(log_z_ptr + row)
    n_offsets = tl.arange(0, BLOCK_N)
    c = pid % C_FULL
    off = row * N + c * BLOCK_N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    tl.store(output_ptr + off, x - m - log_z)


@libentry()
@triton.jit
def log_softmax_tail_piece_partial(
    partial_m_ptr,
    partial_z_ptr,
    input_ptr,
    M,
    N,
    C_STRIDE,
    T_SLOT,
    TAIL_BASE,
    PLEN: tl.constexpr,
    USE_KEY: tl.constexpr,
):
    """Partial (m, z) over one exact power-of-2 tail piece of width PLEN<=4096
    (fully inside the row, so loads/stores are UNMASKED). The old masked 1D
    tail tiles (pow2-padded lanes + mask) silently miscompile on XPU for a
    family of widths (probed 2026-08-20: 65/97/99/101/127/129/193/254/255/257/
    511/513/1023/1025 etc.); only unmasked lane sets that exactly match the
    piece are shape-exact."""
    pid = ext.program_id(0)
    n_offsets = TAIL_BASE + tl.arange(0, PLEN)
    off = pid * N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    if USE_KEY:
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(x.to(tl.uint32, bitcast=True)), 0))
    else:
        m = tl.max(x, 0)
    z = tl.sum(tl.exp(x - m), 0)
    po = pid * C_STRIDE + T_SLOT
    tl.store(partial_m_ptr + po, m)
    tl.store(partial_z_ptr + po, z)


@libentry()
@triton.jit
def log_softmax_tail_piece_pass(
    output_ptr,
    input_ptr,
    m_ptr,
    log_z_ptr,
    N,
    TAIL_BASE,
    PLEN: tl.constexpr,
):
    """Pass over one exact pow2 tail piece: out = x - row - logsumexp
    (unmasked, piece fully inside the row)."""
    pid = ext.program_id(0)
    m = tl.load(m_ptr + pid)
    log_z = tl.load(log_z_ptr + pid)
    n_offsets = TAIL_BASE + tl.arange(0, PLEN)
    off = pid * N + n_offsets
    x = tl.load(input_ptr + off).to(tl.float32)
    tl.store(output_ptr + off, x - m - log_z)


@libentry()
@triton.jit
def log_softmax_tail_masked_partial(
    partial_m_ptr,
    partial_z_ptr,
    input_ptr,
    N,
    C_STRIDE,
    T_SLOT,
    TAIL_BASE,
    TAIL_LEN,
    USE_KEY: tl.constexpr,
):
    """Masked 64-lane piece for the <64 column remainder of a row tail.
    A 64-wide masked tile with <64 real lanes is the exact form the previous
    (08-19) implementation used for small tails and is what the official
    (200, 40999, 3) case exercised; wider masks for 1..63 lanes are fine,
    only >= 64-lane padded pieces miscompile."""
    pid = ext.program_id(0)
    n_offsets = tl.arange(0, 64)
    within = n_offsets < TAIL_LEN
    off = pid * N + TAIL_BASE + n_offsets
    x = tl.load(input_ptr + off, mask=within, other=float("-inf")).to(tl.float32)
    if USE_KEY:
        m = _k_fwd_decode_key(tl.max(_k_fwd_key_u32(x.to(tl.uint32, bitcast=True)), 0))
    else:
        m = tl.max(x, 0)
    z = tl.sum(tl.exp(x - m), 0)
    po = pid * C_STRIDE + T_SLOT
    tl.store(partial_m_ptr + po, m)
    tl.store(partial_z_ptr + po, z)


@libentry()
@triton.jit
def log_softmax_tail_masked_pass(
    output_ptr,
    input_ptr,
    m_ptr,
    log_z_ptr,
    N,
    TAIL_BASE,
    TAIL_LEN,
):
    """Masked 64-lane tail write for the <64 remainder (see partial)."""
    pid = ext.program_id(0)
    m = tl.load(m_ptr + pid)
    log_z = tl.load(log_z_ptr + pid)
    n_offsets = tl.arange(0, 64)
    within = n_offsets < TAIL_LEN
    off = pid * N + TAIL_BASE + n_offsets
    x = tl.load(input_ptr + off, mask=within, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + off,
        x - m - log_z,
        mask=within,
    )


# N == 1 degenerate reduction: max == x and log(sum(exp(x - max))) == 0, so the
# result is exactly `x - x` for every element (0.0 for finite inputs, NaN for
# +-inf, matching eager ATen). One flat contiguous pointwise pass replaces the
# whole reduction dispatch: no partial buffers, no per-row programs and (for the
# K > 1 interior-dim case) no transpose copies at all. BLOCK probed on XPU 7:
# 256/512/1024 all exact over 14 numels x 3 dtypes x (+-inf/NaN) with an
# out-of-range canary; 512 is the fastest of the three on the benchmark shapes.
FWD_N1_BLOCK = 512


@libentry()
@triton.jit
def log_softmax_kernel_n1(
    output_ptr,
    input_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(output_ptr + offs, x - x, mask=mask)


def _fwd_n1_flat(out, inp):
    n_elem = inp.numel()
    log_softmax_kernel_n1[(triton.cdiv(n_elem, FWD_N1_BLOCK), 1, 1)](
        out,
        inp,
        n_elem,
        BLOCK=FWD_N1_BLOCK,
        buffer_size_limit=2048,
    )


def _fwd_singlepass(out, inp, M, N):
    use_key = (N <= FWD_KEY_MAX_N) and (inp.dtype != torch.bfloat16)
    if (N & (N - 1)) != 0 and N >= 64:
        # Non-pow2 N in [64, 4096] (e.g. 65/97/99/101/127/129/193/254/255/
        # 257/511/513/1023/1025 ...): the [TILE_M, N] 2D tile silently
        # miscompiles lanes on XPU for this width family (probed 2026-08-20,
        # maxdiff ~1.5 on randn inputs vs fp64 ref). The padded per-row
        # masked single-tile kernel is exact for every probed width
        # (18 widths x 3 dtypes x fresh cache). Perf: only hit on non-pow2
        # N, which the official benchmark matrix does not contain.
        grid = (M, 1, 1)
        log_softmax_kernel_inner[grid](
            out,
            inp,
            M,
            N,
            1,
            TILE_N=triton.next_power_of_2(N),
            ONE_TILE_PER_CTA=True,
            buffer_size_limit=2048,
            isCloseVectorization=True,
            is_use_mask_zero=True,
        )
        return
    tile_m = 4
    for n_hi, tm in FWD_N_TILE_M:
        if N <= n_hi:
            tile_m = tm
            break
    if (N & (N - 1)) and N < 64:
        tile_m = 64  # tiny odd-N tiles miscompile below 64 rows
    buf = 2048
    if N > 2048 and inp.dtype == torch.float32:
        buf = 4096  # fp32 [16, N] tile needs the larger per-core buffer (306 vs 335us)
    nfull, tail = divmod(M, tile_m)
    log_softmax_kernel_singlepass[(nfull, 1, 1)](
        out,
        inp,
        M,
        N,
        TILE_M=tile_m,
        NEED_MASK=False,
        USE_KEY=use_key,
        buffer_size_limit=buf,
        num_warps=8,
    )
    if tail:
        # Tail rows (M % TILE_M, at most TILE_M-1): the 2D row-masked
        # tail-tile store is not honored on XPU (writes all TILE_M rows ->
        # (TILE_M - tail)*N elements OOB), so run the leftover rows through
        # the per-row 1D masked kernel (exact).
        log_softmax_kernel_singlepass_tail[(tail, 1, 1)](
            out,
            inp,
            M,
            nfull * tile_m,
            N,
            TILE_N=triton.next_power_of_2(N),
            USE_KEY=use_key,
            buffer_size_limit=2048,
            num_warps=8,
        )


def _pow2_tail_pieces(n, cap=FWD_TAIL_PIECE):
    """Split a row tail into (pieces, remainder):
    - pieces: exact power-of-2 lane sets with width >= 64, fully inside the
      row -> unmasked loads/stores (shape-exact on XPU).
    - remainder r = n % 64: handled by the masked 64-lane kernels.
    Pieces narrower than 64 lanes are NEVER emitted: probes (2026-08-20)
    show an unmasked <64-wide lane group written by a wider vectorized
    store corrupts the first (64-w) columns of every row."""
    r = n % 64
    m = n - r
    pieces = []
    while m > 0:
        p = 1 << (m.bit_length() - 1)
        while p > cap:
            p >>= 1
        pieces.append(p)
        m -= p
    return pieces, r


def _fwd_chunk_split(out, inp, M, N):
    # int-key max for all dtypes: the bf16 -> fp32 bitcast is exact, so the
    # monotonic uint32 order still holds (probed numerically correct on XPU).
    use_key = True
    c_full = N // FWD_CHUNK_BN
    taillen = N - c_full * FWD_CHUNK_BN
    pieces, rrem = _pow2_tail_pieces(taillen) if taillen else ([], 0)
    have_rem = rrem != 0
    C = c_full + len(pieces) + (1 if have_rem else 0)
    C2 = triton.next_power_of_2(C)
    pm = torch.empty((M * C,), dtype=torch.float32, device=inp.device)
    pz = torch.empty((M * C,), dtype=torch.float32, device=inp.device)
    m_out = torch.empty((M,), dtype=torch.float32, device=inp.device)
    lz = torch.empty((M,), dtype=torch.float32, device=inp.device)
    base = c_full * FWD_CHUNK_BN
    for slot, plen in enumerate(pieces):
        log_softmax_tail_piece_partial[(M, 1, 1)](
            pm,
            pz,
            inp,
            M,
            N,
            C,
            c_full + slot,
            base,
            PLEN=plen,
            USE_KEY=use_key,
            num_warps=8,
        )
        base += plen
    if have_rem:
        log_softmax_tail_masked_partial[(M, 1, 1)](
            pm,
            pz,
            inp,
            N,
            C,
            c_full + len(pieces),
            base,
            rrem,
            USE_KEY=use_key,
            num_warps=8,
        )
    if c_full:
        if pieces or have_rem:
            log_softmax_chunk_strided[(M * c_full, 1, 1)](
                pm,
                pz,
                inp,
                N,
                c_full,
                C,
                BLOCK_N=FWD_CHUNK_BN,
                USE_KEY=use_key,
                buffer_size_limit=2048,
                num_warps=8,
            )
        else:
            log_softmax_kernel_chunk[(M * c_full, 1, 1)](
                pm,
                pz,
                inp,
                c_full,
                C,
                BLOCK_N=FWD_CHUNK_BN,
                USE_KEY=use_key,
                buffer_size_limit=2048,
                num_warps=8,
            )
    log_softmax_chunk_combine[(M, 1, 1)](
        m_out,
        lz,
        pm,
        pz,
        C,
        C2=C2,
        buffer_size_limit=2048,
        num_warps=8,
    )
    if c_full:
        if pieces or have_rem:
            log_softmax_chunk_pass_strided[(M * c_full, 1, 1)](
                out,
                inp,
                m_out,
                lz,
                N,
                c_full,
                C,
                BLOCK_N=FWD_CHUNK_BN,
                buffer_size_limit=2048,
                num_warps=8,
            )
        else:
            log_softmax_chunk_pass[(M * c_full, 1, 1)](
                out,
                inp,
                m_out,
                lz,
                c_full,
                C,
                BLOCK_N=FWD_CHUNK_BN,
                buffer_size_limit=2048,
                num_warps=8,
            )
    base = c_full * FWD_CHUNK_BN
    for plen in pieces:
        log_softmax_tail_piece_pass[(M, 1, 1)](
            out,
            inp,
            m_out,
            lz,
            N,
            base,
            PLEN=plen,
            num_warps=8,
        )
        base += plen
    if have_rem:
        log_softmax_tail_masked_pass[(M, 1, 1)](
            out,
            inp,
            m_out,
            lz,
            N,
            base,
            rrem,
            num_warps=8,
        )


BWD_MULTIROW_MAX_N = 4096
BWD_SINGLE_TILE_MAX_N = 4096
BWD_MT_TILE_N = 8192
# per-row two-pass tile width; measurable 17-20% faster than 8192 when the row
# length is an exact multiple of it (so there is no masked tail block).
BWD_MT_TILE_N_WIDE = 16384

BWD_SPLIT_MIN_ELEMS = 1 << 22
BWD_SPLIT_TILE = 4096  # must divide N; matches buffer_size_limit below

_BWD_APPLY_CONFIG = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=BWD_SPLIT_TILE,
    isCloseVectorization=False,
    unroll_num=8,
)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_BWD_APPLY_CONFIG,
)
@triton.jit
def _log_softmax_backward_apply_kernel(out_grad, output, scale):
    # in_grad = out_grad - exp(output) * rowsum(out_grad); `scale` arrives as a
    # (M, 1) fp32 view, broadcast over the reduction axis.
    og = out_grad.to(tl.float32)
    o = output.to(tl.float32)
    return (og - tl.exp(o) * scale).to(out_grad.dtype)


def _backward_split_ok(grad_output, output, in_grad, M, N):
    dtype = grad_output.dtype
    return (
        N > 1
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
        and output.dtype == dtype
        and in_grad.dtype == dtype
        and grad_output.is_contiguous()
        and output.is_contiguous()
        and in_grad.is_contiguous()
        # The vendor tle row reduce faults the device unless both extents are
        # pow2: N % 4096 == 0 but non-pow2 N (e.g. (1000,12288)) and pow2 N
        # with non-pow2 M (e.g. (300,65536), (3000,65536)) both abort inside
        # sum_dim_out (probed 2026-12-10, isolated subprocess). Shapes outside
        # the pow2 x pow2 domain take the per-row kernel instead.
        and (M & (M - 1)) == 0
        and (N & (N - 1)) == 0
        and N % BWD_SPLIT_TILE == 0
        and M * N >= BWD_SPLIT_MIN_ELEMS
    )


# Flat row-broadcast apply: in_grad = out_grad - exp(output) * rowsum(out_grad).
# A single contiguous BLOCK-wide DMA tile (BLOCK a multiple of N, so every
# program covers whole rows) with the per-row scale picked by the lane's row
# index; N is constexpr, so `offs // N` is a shift for the pow2 N this path
# admits. Measured on XPU 6 (2026-12-10, median of 1ms/1ms do_bench):
#   (4096,4096) fp32   0.225 ms  vs 0.317 pointwise wrapper, 0.431 1-row tile
#   (1024,65536) fp32  0.917 ms  vs 2.069 pointwise wrapper
#   (1024,65536) fp16  0.890 ms  vs 1.252 pointwise wrapper
# A 2D [TILE_M, N] tile and a scalar-row (BLOCK == N) tile are both slower;
# fp16/bf16 exp via tl.math.exp2 miscompiles on this backend (maxdiff ~2.5)
# and native-dtype exp does not compile.
@libentry()
@triton.jit
def log_softmax_backward_kernel_apply(
    out_ptr,
    out_grad_ptr,
    scale_ptr,
    in_grad_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    scale = tl.load(scale_ptr + offs // N)
    out_grad = tl.load(out_grad_ptr + offs).to(tl.float32)
    out = tl.load(out_ptr + offs).to(tl.float32)
    in_grad = out_grad - tl.exp(out) * scale
    tl.store(in_grad_ptr + offs, in_grad)


BWD_APPLY_BLOCK = 32768  # flat apply tile (whole rows per program)
BWD_APPLY_BLOCK_MAX = 65536  # for N == 65536 the tile is one full row
BWD_APPLY_WARPS = 16


def _bwd_apply_block(N):
    """Largest tuned apply tile that is a whole number of rows, else 0."""
    if N & (N - 1):  # non-pow2 N: `offs // N` would be a per-lane division
        return 0
    if N <= BWD_APPLY_BLOCK:
        return BWD_APPLY_BLOCK
    if N <= BWD_APPLY_BLOCK_MAX:
        return BWD_APPLY_BLOCK_MAX
    return 0


def _backward_split(output, grad_output, in_grad, M, N):
    # Row sums through the vendor tle reduce (fp32 accumulate, same as the
    # in-kernel `.to(tl.float32)` accumulation), then one flat pointwise pass.
    # Returns False (caller keeps the single-kernel dispatch) only when the
    # sibling reduce override cannot be imported; runtime errors stay loud.
    try:
        from .sum import sum_dim_out as _sum_dim_out
    except ImportError:  # pragma: no cover - vendor sum override missing
        return False

    scale = torch.empty((M,), dtype=torch.float32, device=grad_output.device)
    _sum_dim_out(
        grad_output.view(M, N),
        (-1,),
        False,
        dtype=torch.float32,
        out=scale,
    )
    block = _bwd_apply_block(N)
    if block:
        log_softmax_backward_kernel_apply[(M * N // block, 1, 1)](
            output,
            grad_output,
            scale,
            in_grad,
            N,
            BLOCK=block,
            buffer_size_limit=2048,
            num_warps=BWD_APPLY_WARPS,
        )
    else:
        _log_softmax_backward_apply_kernel(
            grad_output.view(M, N),
            output.view(M, N),
            scale.view(M, 1),
            out0=in_grad.view(M, N),
        )
    return True


# single-pass per-row: N fits one TILE_N tile, out_grad cached in registers.
@libentry()
@triton.jit
def log_softmax_backward_kernel_perrow(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    NEED_MASK: tl.constexpr = True,
):
    pid_m = ext.program_id(0)
    if pid_m < M:
        out_ptr += pid_m * N
        out_grad_ptr += pid_m * N
        in_grad_ptr += pid_m * N
        n_offsets = tl.arange(0, TILE_N)
        if NEED_MASK:
            mask = n_offsets < N
            og = tl.load(out_grad_ptr + n_offsets, mask=mask, other=0.0).to(tl.float32)
            scale = tl.sum(og, 0)
            o = tl.load(out_ptr + n_offsets, mask=mask).to(tl.float32)
            ig = og - tl.exp(o) * scale
            tl.store(in_grad_ptr + n_offsets, ig, mask=mask)
        else:
            og = tl.load(out_grad_ptr + n_offsets).to(tl.float32)
            scale = tl.sum(og, 0)
            o = tl.load(out_ptr + n_offsets).to(tl.float32)
            ig = og - tl.exp(o) * scale
            tl.store(in_grad_ptr + n_offsets, ig)


# two-pass per-row multi-tile: N>TILE_N, out_grad reloaded so the wide tile only
# ever holds one tensor at a time (avoids the reg spill that makes a single wide
# single-pass tile slow, e.g. N=8192 fp32 24.5ms single-pass vs 3.2ms two-pass).
@libentry()
@triton.jit
def log_softmax_backward_kernel_perrow_mt(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    if pid_m < M:
        out_ptr += pid_m * N
        out_grad_ptr += pid_m * N
        in_grad_ptr += pid_m * N

        scale_acc = tl.zeros([TILE_N], dtype=tl.float32)
        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, previous_multiple, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            og = tl.load(out_grad_ptr + n_offsets).to(tl.float32)
            scale_acc += og
        for start_n in range(previous_multiple, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            og = tl.load(out_grad_ptr + n_offsets, mask=mask, other=0.0).to(tl.float32)
            scale_acc += og
        scale = tl.sum(scale_acc, 0)

        for start_n in range(0, previous_multiple, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            og = tl.load(out_grad_ptr + n_offsets).to(tl.float32)
            o = tl.load(out_ptr + n_offsets).to(tl.float32)
            ig = og - tl.exp(o) * scale
            tl.store(in_grad_ptr + n_offsets, ig)
        for start_n in range(previous_multiple, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            og = tl.load(out_grad_ptr + n_offsets, mask=mask, other=0.0).to(tl.float32)
            o = tl.load(out_ptr + n_offsets, mask=mask).to(tl.float32)
            ig = og - tl.exp(o) * scale
            tl.store(in_grad_ptr + n_offsets, ig, mask=mask)


# N==1: reduction collapses to the element itself, so the whole op is a flat
# pointwise transform in_grad = og - exp(o) * og over the M flattened rows.
# BLOCK stays 256: at BLOCK=1024 the masked path of this kernel corrupts every
# 16th lane on XPU (multi-program shapes), while 256 is exact in every test.
@libentry()
@triton.jit
def log_softmax_backward_kernel_flat1(
    x_ptr,
    out_grad_ptr,
    in_grad_ptr,
    n_elem,
    BLOCK: tl.constexpr = 256,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    og = tl.load(out_grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ig = og - tl.exp(o) * og
    tl.store(in_grad_ptr + offs, ig, mask=mask)


@libentry()
@triton.jit
def log_softmax_backward_kernel_multirow(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
    NEED_MASK: tl.constexpr = True,
):
    pid_m = ext.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    n_offsets = tl.arange(0, N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]
    if NEED_MASK:
        mask = m_offsets[:, None] < M
        og = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        scale = tl.sum(og, 1)
        ig = og - tl.exp(o) * scale[:, None]
        tl.store(in_grad_ptr + offsets, ig, mask=mask)
    else:
        og = tl.load(out_grad_ptr + offsets).to(tl.float32)
        o = tl.load(out_ptr + offsets).to(tl.float32)
        scale = tl.sum(og, 1)
        ig = og - tl.exp(o) * scale[:, None]
        tl.store(in_grad_ptr + offsets, ig)


# tail rows of the multirow tile when M is not a multiple of TILE_M; launched
# with a single program after the unmasked full-tile launch.
@libentry()
@triton.jit
def log_softmax_backward_kernel_multirow_tail(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    ROW_START,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offsets = ROW_START + pid_m * TILE_M + tl.arange(0, TILE_M)
    n_offsets = tl.arange(0, N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]
    mask = m_offsets[:, None] < M
    og = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.sum(og, 1)
    ig = og - tl.exp(o) * scale[:, None]
    tl.store(in_grad_ptr + offsets, ig, mask=mask)


def _forward_launch(out, inp, M, N, K=1):
    if K == 1:
        if N <= FWD_MULTIROW_MAX_N:
            _fwd_singlepass(out, inp, M, N)
        else:
            _fwd_chunk_split(out, inp, M, N)
    else:
        grid = (M * K, 1, 1)
        log_softmax_kernel_inner[grid](
            out,
            inp,
            M,
            N,
            K,
            buffer_size_limit=2048,
            isCloseVectorization=True,
            is_use_mask_zero=True,
        )


def _backward_launch(output, grad_output, in_grad, M, N):
    if _backward_split_ok(grad_output, output, in_grad, M, N) and _backward_split(
        output, grad_output, in_grad, M, N
    ):
        return
    if N == 1:
        # in_grad[i] = og[i] - exp(o[i]) * og[i]: pure flat pointwise.
        grid = (triton.cdiv(M, 256), 1, 1)
        log_softmax_backward_kernel_flat1[grid](
            output,
            grad_output,
            in_grad,
            M,
            buffer_size_limit=2048,
            num_warps=8,
        )
    elif N <= BWD_MULTIROW_MAX_N and (N & (N - 1)) == 0:
        # small/medium N: pack TILE_M rows per program into one [TILE_M, N]
        # contiguous block-DMA tile. Requires pow2 N (tl.arange bounds).
        # non-pow2 N falls through to the per-row masked single-pass kernel.
        # TILE_M buckets ~8K elems/program fixed (min(16, 8192//N)):
        # N=256 -> 16, N=1024 -> 8, N=2048 -> 4, N=4096 -> 2. Large MASKED
        # tiles are the unstable ones (XPU register-pressure OOB / illegal
        # memory access), so the default bound is kept; the two exceptions
        # below only ever launch unmasked full tiles.
        if N == 4096:
            # exception: a 4-row tile for N==4096 measures ~24% faster than
            # the 2-row default and is verified exact (fp16/fp32/bf16, M =
            # 100/4096/4098/8192/20000; no OOB, no masked-tail corruption).
            tile_m = 4
        elif N in (256, 1024) and M % 32 == 0 and M >= 256:
            # exception (probed XPU 6, 2026-12-10): a 32-row tile is 7%
            # (N=256) / 13% (N=1024 fp32) / 23% (fp16) faster than the 8K
            # bucket, but only when no masked tail is needed: the 32-row
            # masked tail is ~6x slower than the full launch (1000x1024:
            # 0.183 ms vs 0.031 ms). M % 32 == 0 keeps the tail empty, and
            # M >= 256 keeps at least 8 programs in flight.
            tile_m = 32
        else:
            tile_m = min(16, _prev_pow2(max(1, 8192 // N)))
        nfull, tail = divmod(M, tile_m)
        log_softmax_backward_kernel_multirow[(nfull, 1, 1)](
            output,
            grad_output,
            in_grad,
            M,
            N,
            TILE_M=tile_m,
            NEED_MASK=False,
            buffer_size_limit=2048,
            num_warps=8,
        )
        if tail:
            log_softmax_backward_kernel_multirow_tail[(1, 1, 1)](
                output,
                grad_output,
                in_grad,
                M,
                nfull * tile_m,
                N,
                TILE_M=tile_m,
                buffer_size_limit=2048,
                num_warps=8,
            )
    elif N <= BWD_SINGLE_TILE_MAX_N:
        # non-pow2 N <= 4096 (or any N in the single-tile range that the
        # multirow tile cannot express): masked single-pass per-row tile.
        grid = (M, 1, 1)
        log_softmax_backward_kernel_perrow[grid](
            output,
            grad_output,
            in_grad,
            M,
            N,
            TILE_N=triton.next_power_of_2(N),
            NEED_MASK=True,
            buffer_size_limit=2048,
            num_warps=8,
        )
    else:
        # large N (N > 4096): per-row two-pass multi-tile instead of the
        # 3-kernel staged split reduction. Measured on XPU (10000, 65536)
        # fp32: staged took 45 ms while the per-row two-pass takes 15.1 ms
        # with a 16384-wide tile and 18.6 ms with 8192. A 16384-wide tile is
        # also faster for non-exact N (e.g. (10000,40999) 14.4 vs 17.1 ms),
        # but bf16 miscompiles at 16384-wide (measured maxdiff vs torch ~11.7
        # vs 1.6e-2 at 8192), so bf16 always stays on the 8192-wide tile.
        tile_n = (
            BWD_MT_TILE_N if grad_output.dtype == torch.bfloat16 else BWD_MT_TILE_N_WIDE
        )
        grid = (M, 1, 1)
        log_softmax_backward_kernel_perrow_mt[grid](
            output,
            grad_output,
            in_grad,
            M,
            N,
            TILE_N=tile_n,
            buffer_size_limit=2048,
            num_warps=8,
        )


def log_softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_KUNLUNXIN LOG_SOFTMAX")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    inp = self.contiguous()
    if half_to_float:
        dtype = torch.float32
    else:
        dtype = self.dtype
    out = torch.empty_like(inp, dtype=dtype)
    K = inp.numel() // M // N

    with torch_device_fn.device(inp.device):
        if N == 1:
            # Degenerate reduction axis: one flat pointwise pass (x - x).
            # Layout-independent, so it also covers K > 1 without a transpose.
            _fwd_n1_flat(out, inp)
        elif K > 1:
            # reduction over an interior dim: transpose to make N contiguous,
            # merge (M, K) -> M' so the fast per-row inner kernel applies.
            inp_view = inp.view(M, N, K).transpose(1, 2).contiguous()
            inp_reshaped = inp_view.view(M * K, N)
            origin_dim = out.ndim
            if origin_dim == 3:
                m, n, k = out.shape
            elif origin_dim == 2:
                m, n = out.shape
            out_reshaped = torch.empty_like(inp_reshaped, dtype=dtype)

            _forward_launch(out_reshaped, inp_reshaped, M * K, N)
            if M == 1 and origin_dim == 2:
                out = out_reshaped.view(K, N).transpose(0, 1).contiguous()
            elif M == 1 and origin_dim == 3:
                out = out_reshaped.transpose(0, 1).view(m, n, k).contiguous()
            else:
                out = out_reshaped.view(m, k, n).transpose(1, 2).contiguous()
        else:
            _forward_launch(out, inp, M, N)
    return out


def log_softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_KUNLUNXIN LOG_SOFTMAX_BACKWARD")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    grad_output = grad_output.contiguous()
    output = output.contiguous()
    in_grad = torch.empty_like(output, dtype=input_dtype)
    K = output.numel() // M // N

    with torch_device_fn.device(in_grad.device):
        if K > 1:
            out_grad_view = grad_output.view(M, N, K).transpose(1, 2).contiguous()
            out_view = output.view(M, N, K).transpose(1, 2).contiguous()
            out_grad_reshaped = out_grad_view.view(M * K, N)
            out_reshaped = out_view.view(M * K, N)
            in_grad_reshaped = torch.empty_like(out_reshaped, dtype=input_dtype)

            _backward_launch(
                out_reshaped, out_grad_reshaped, in_grad_reshaped, M * K, N
            )
            origin_dim = output.ndim
            if origin_dim == 3:
                m, n, k = output.shape
            elif origin_dim == 2:
                m, n = output.shape
            if M == 1 and origin_dim == 2:
                in_grad = in_grad_reshaped.view(K, N).transpose(0, 1).contiguous()
            elif M == 1 and origin_dim == 3:
                in_grad = in_grad_reshaped.transpose(0, 1).view(m, n, k).contiguous()
            else:
                in_grad = in_grad_reshaped.view(m, k, n).transpose(1, 2).contiguous()
        else:
            _backward_launch(output, grad_output, in_grad, M, N)
    return in_grad


def log_softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS_KUNLUNXIN LOG_SOFTMAX_OUT")
    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    dtype = torch.float32 if half_to_float else self.dtype
    if out.dtype != dtype:
        raise RuntimeError(
            f"_log_softmax.out: expected out dtype {dtype}, got {out.dtype}"
        )
    if tuple(out.shape) != tuple(self.shape):
        out.resize_(self.shape)

    if self.numel() == 0:
        # Empty input (any dim-size == 0): ATen semantics only resize the
        # output and return; division by N below must not run.
        return out

    M = 1
    for i in range(dim):
        M *= self.shape[i]
    N = self.shape[dim]
    inp = self.contiguous()
    K = inp.numel() // M // N
    if N == 1 and out.is_contiguous():
        # Degenerate reduction axis: one flat pointwise pass over the whole
        # tensor (see log_softmax_kernel_n1). Layout-independent, so it also
        # covers K > 1 without any transpose copy.
        with torch_device_fn.device(inp.device):
            _fwd_n1_flat(out, inp)
        return out
    if K > 1:
        # Reduction over an interior dim: transpose so the reduced axis is
        # contiguous, then run the fast K == 1 launch family into a contiguous
        # scratch and mirror it back through a transposed view of out. The
        # K > 1 per-row kernel (contiguous load + stride-K scatter store) is
        # 18-43x slower on XPU than transpose + fast path + transposed copy.
        # The transposes use the dedicated strided-copy kernel: a generic
        # `contiguous()` copy via the gems pointwise path costs 2444 ms on
        # (100, 65536, 100) fp16 (probed on XPU 7, 2026-08-29), and native
        # `_copy_from` is not used for this backend.
        inp_t = torch.empty((M * K, N), dtype=inp.dtype, device=inp.device)
        _strided_copy(inp_t.view(M, K, N), inp.view(M, N, K).transpose(1, 2))
        tmp = torch.empty((M * K, N), dtype=dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            _forward_launch(tmp, inp_t, M * K, N)
        src = tmp.view(M, K, N).transpose(1, 2)
        if out.is_contiguous():
            _strided_copy(out.view(M, N, K), src)
        else:
            scratch = torch.empty((M, N, K), dtype=dtype, device=out.device)
            _strided_copy(scratch, src)
            _strided_copy(out, scratch.view(self.shape))
        return out
    if not out.is_contiguous():
        # The launch kernels write flat (M, N, K)-contiguous offsets; a
        # strided out (e.g. a slice view) would be corrupted. Compute into a
        # contiguous scratch, then mirror the result with the strided-copy
        # kernel instead of the registered copy_ override.
        tmp = torch.empty(self.shape, dtype=dtype, device=self.device)
        with torch_device_fn.device(inp.device):
            _forward_launch(tmp, inp, M, N, K)
        _strided_copy(out, tmp)
        return out
    with torch_device_fn.device(inp.device):
        _forward_launch(out, inp, M, N, K)
    return out


def log_softmax_backward_out(grad_output, output, dim, input_dtype, *, out):
    logger.debug("GEMS_KUNLUNXIN LOG_SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    if tuple(out.shape) != tuple(output.shape):
        out.resize_(output.shape)
    if out.dtype != input_dtype:
        raise RuntimeError(
            f"_log_softmax_backward_data.out: expected out dtype {input_dtype}, got {out.dtype}"
        )

    if output.numel() == 0:
        # ATen returns the (resized) empty `out` untouched; the M/N divisions
        # below would raise ZeroDivisionError for e.g. (0, 4096) or (4096, 0).
        return out

    K = output.numel() // M // N
    if K == 1 and out.is_contiguous():
        # Fast path: reduction over the last (contiguous) dim, the common
        # benchmark/tests case. Write directly into `out` so the .out variant
        # pays the same single-kernel cost as the functional variant (no extra
        # copy). The per-row kernels pre-offset the base pointers by pid*N and
        # store stride-1, so a contiguous [M, N] output is required here.
        grad_output_c = grad_output.contiguous()
        output_c = output.contiguous()
        with torch_device_fn.device(out.device):
            _backward_launch(output_c, grad_output_c, out, M, N)
        return out

    # Interior dim (K>1) or non-contiguous out: reuse the functional variant and
    # write back via the strided-copy kernel (gems overrides copy_, so a plain
    # copy_ here would recurse into the override).
    in_grad = log_softmax_backward(grad_output, output, dim, input_dtype)
    _strided_copy(out, in_grad)
    return out
