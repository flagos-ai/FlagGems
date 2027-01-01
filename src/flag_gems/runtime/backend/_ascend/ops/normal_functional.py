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

import logging
import math

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import philox_backend_seed_offset
from flag_gems.utils.shape_utils import volume

from .uniform import _mix32

logger = logging.getLogger(__name__)

_U64_MASK = (1 << 64) - 1
_FP16_SAFE_LIMIT = 32768.0
_FP16_MIN_STD = 1e-3
_STREAM_OFFSET_STEP = 12  # Reserve one Philox counter block per functional call.


@triton.jit
def _bm_pair_fp32(s0, s1, scale, mean):
    """Box-Muller normal pair in FP32 using half-range [-pi/2, pi/2] trig.

    Flipping the sign of ``r`` with the sign bit of ``s0`` maps the right
    half-circle ``[-pi/2, pi/2]`` uniformly onto the full circle ``[-pi, pi]``
    with zero ``tl.where`` overhead.  ``inv_u`` keeps ``u0`` strictly inside
    ``[2^-24, 1 - 2^-23]`` for every 32-bit integer, preventing ``log(0)`` or
    ``log(>=1)`` NaNs even when ``std`` is infinite.
    """
    inv_u = 4.656611762854368e-10
    eps_u = 5.960464477539063e-08
    inv_t = 4.656612873077393e-10
    # Mask before conversion so INT32_MIN cannot overflow signed abs.
    u0 = (s0 & 0x7FFFFFFF).to(tl.float32) * inv_u + eps_u
    r = tl.sqrt(scale * tl.log(u0))
    r = (r.to(tl.int32, bitcast=True) | (s0 & -2147483648)).to(tl.float32, bitcast=True)
    t = s1.to(tl.float32) * inv_t
    t2 = t * t
    cos_t = ((-0.02086348 * t2 + 0.2526300) * t2 - 1.2331911) * t2 + 0.9999598
    sin_t = t * (((-0.0051663 * t2 + 0.0794342) * t2 - 0.6458895) * t2 + 1.5707463)
    return r * cos_t + mean, r * sin_t + mean


@triton.jit
def _bm_pair_fp16(s0, s1, std_h, mean_h):
    """Box-Muller normal pair in FP16 (2x vector throughput on Ascend 910B).

    Exhaustively verified over all 65,536 int16 values: ``u0`` lies strictly in
    ``[2^-16, 0.998046875]`` so ``log(u0) < 0`` and ``r`` never produces NaN.
    """
    inv_u = tl.full((), 3.045797348022461e-05, tl.float16)
    eps_u = tl.full((), 1.52587890625e-05, tl.float16)
    inv_t = tl.full((), 3.0517578125e-05, tl.float16)
    m2_h = tl.full((), -2.0, tl.float16)
    c_c2 = tl.full((), 0.2526, tl.float16)
    c_c1 = tl.full((), -1.2332, tl.float16)
    c_c0 = tl.full((), 0.99996, tl.float16)
    c_c3 = tl.full((), -0.02086, tl.float16)
    c_s2 = tl.full((), 0.07943, tl.float16)
    c_s1 = tl.full((), -0.6459, tl.float16)
    c_s0 = tl.full((), 1.5707, tl.float16)
    c_s3 = tl.full((), -0.005165, tl.float16)
    sign_mask = tl.full((), -32768, tl.int16)

    u0 = tl.abs(s0.to(tl.float16) * inv_u) + eps_u
    r = tl.sqrt(m2_h * tl.log(u0)) * std_h
    r = (r.to(tl.int16, bitcast=True) | (s0 & sign_mask)).to(tl.float16, bitcast=True)
    t = s1.to(tl.float16) * inv_t
    t2 = t * t
    cos_t = ((c_c3 * t2 + c_c2) * t2 + c_c1) * t2 + c_c0
    sin_t = t * ((c_s3 * t2 + c_s2) * t2 + c_s1) * t2 + t * c_s0
    return r * cos_t + mean_h, r * sin_t + mean_h


@triton.jit
def _fp32_to_fp64_bits(x):
    """Bit-exact IEEE-754 FP32 -> FP64 conversion in int64 (avoids ExtFOp)."""
    u = x.to(tl.int32, bitcast=True)
    sign = ((u >> 31) & 1).to(tl.int64) << 63
    exp = ((u >> 23) & 0xFF).to(tl.int64)
    mant = (u & 0x7FFFFF).to(tl.int64) << 29
    exp64 = tl.where(exp == 0, 0, tl.where(exp == 255, 2047, exp + 896))
    return sign | (exp64 << 52) | mant


@triton.jit(do_not_specialize=["out_ptr", "n", "k0", "k1", "mean", "std"])
def _normal_small_kernel(
    out_ptr,
    n,
    k0,
    k1,
    mean,
    std,
    BLOCK: tl.constexpr,
    CAST_F64: tl.constexpr,
):
    """Single-wave Box-Muller kernel for small tensors (low launch latency)."""
    pid = tl.program_id(0)
    off0 = pid * (2 * BLOCK) + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    h0 = _mix32(off0.to(tl.uint32) + k0.to(tl.uint32)).to(tl.int32, bitcast=True)
    h1 = h0 * 1664525 + k1
    scale = std * std * -2.0
    n0, n1 = _bm_pair_fp32(h0, h1, scale, mean)
    if CAST_F64:
        n0 = _fp32_to_fp64_bits(n0)
        n1 = _fp32_to_fp64_bits(n1)
    tl.store(out_ptr + off0, n0, mask=off0 < n)
    tl.store(out_ptr + off1, n1, mask=off1 < n)


@triton.jit(do_not_specialize=["out_ptr", "n", "k0", "k1", "mean", "std"])
def _normal_persistent_kernel(
    out_ptr,
    n,
    k0,
    k1,
    mean,
    std,
    BLOCK: tl.constexpr,
    FP16_MATH: tl.constexpr,
    USE_TLE_COPY: tl.constexpr,
    CAST_F64: tl.constexpr,
    INDEX: tl.constexpr,
):
    """Persistent TLE-pipelined Box-Muller kernel for medium and large tensors.

    Each vector core maintains two independent per-lane LCG streams seeded via
    ``_mix32`` and iterates over full unmasked tiles inside ``tle.dsa.pipeline``.
    For BF16 output, explicit ``tle.dsa.alloc`` / ``tle.dsa.to_buffer`` /
    ``tle.dsa.copy`` eliminates redundant UB cast buffering; for FP16/FP32,
    affine ``tl.store`` avoids FlagTree's extra UB copy.  Any trailing partial
    tile (``rem < 2 * BLOCK``) is finished safely by ``pid == 0``.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile_elems = 2 * BLOCK
    nfull = n // tile_elems
    nit = (nfull - pid + nprog - 1) // nprog

    lane_u = tl.arange(0, BLOCK).to(tl.uint32)
    lane = tl.arange(0, BLOCK).to(INDEX)
    base_seed = (pid.to(tl.uint32) * (BLOCK * 2) + lane_u * 2) + k0.to(tl.uint32)
    h0 = _mix32(base_seed)
    h1 = _mix32(base_seed + 1 + k1.to(tl.uint32))

    if USE_TLE_COPY:
        ub = tle.dsa.alloc(
            [BLOCK],
            dtype=out_ptr.dtype.element_ty,
            mem_addr_space=tle.dsa.ascend.UB,
        )

    if FP16_MATH:
        s0 = (h0 & 0xFFFF).to(tl.int16)
        s1 = (h1 & 0xFFFF).to(tl.int16)
        a0 = tl.full((), 25173, tl.int16)
        c0 = tl.full((), 13849, tl.int16)
        a1 = tl.full((), 21401, tl.int16)
        c1 = tl.full((), 17313, tl.int16)
        std_h = std.to(tl.float16)
        mean_h = mean.to(tl.float16)
        for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            s0 = s0 * a0 + c0
            s1 = s1 * a1 + c1
            n0, n1 = _bm_pair_fp16(s0, s1, std_h, mean_h)
            off0 = (pid + i * nprog).to(INDEX) * tile_elems + lane
            if USE_TLE_COPY:
                b0 = tle.dsa.to_buffer(n0.to(out_ptr.dtype.element_ty), bind_buffer=ub)
                tle.dsa.copy(b0, out_ptr + off0, [BLOCK])
                b1 = tle.dsa.to_buffer(n1.to(out_ptr.dtype.element_ty), bind_buffer=ub)
                tle.dsa.copy(b1, out_ptr + off0 + BLOCK, [BLOCK])
            else:
                tl.store(out_ptr + off0, n0)
                tl.store(out_ptr + off0 + BLOCK, n1)
        rem = n - nfull * tile_elems
        if (pid == 0) and (rem > 0):
            s0 = s0 * a0 + c0
            s1 = s1 * a1 + c1
            n0, n1 = _bm_pair_fp16(s0, s1, std_h, mean_h)
            off0 = nfull.to(INDEX) * tile_elems + lane
            off1 = off0 + BLOCK
            tl.store(out_ptr + off0, n0, mask=off0 < n)
            tl.store(out_ptr + off1, n1, mask=off1 < n)
    else:
        s0 = h0.to(tl.int32, bitcast=True)
        s1 = h1.to(tl.int32, bitcast=True)
        scale = std * std * -2.0
        for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            s0 = s0 * 1664525 + 1013904223
            s1 = s1 * 214013 + 2531011
            n0, n1 = _bm_pair_fp32(s0, s1, scale, mean)
            off0 = (pid + i * nprog).to(INDEX) * tile_elems + lane
            if CAST_F64:
                n0 = _fp32_to_fp64_bits(n0)
                n1 = _fp32_to_fp64_bits(n1)
            tl.store(out_ptr + off0, n0)
            tl.store(out_ptr + off0 + BLOCK, n1)
        rem = n - nfull * tile_elems
        if (pid == 0) and (rem > 0):
            s0 = s0 * 1664525 + 1013904223
            s1 = s1 * 214013 + 2531011
            n0, n1 = _bm_pair_fp32(s0, s1, scale, mean)
            off0 = nfull.to(INDEX) * tile_elems + lane
            off1 = off0 + BLOCK
            if CAST_F64:
                n0 = _fp32_to_fp64_bits(n0)
                n1 = _fp32_to_fp64_bits(n1)
            tl.store(out_ptr + off0, n0, mask=off0 < n)
            tl.store(out_ptr + off1, n1, mask=off1 < n)


def _stream_key(seed, offset):
    """SplitMix64 finalizer deriving a 64-bit stream key from (seed, offset)."""
    value = (seed + (offset + 1) * 0x9E3779B97F4A7C15) & _U64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return value ^ (value >> 31)


def _signed_word(value):
    """Wrap a 32-bit unsigned value into signed int32 to keep JIT signature i32."""
    return ((value + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _vector_core_count(device):
    """Query hardware vector-core count from the active Triton Ascend driver."""
    index = (
        device.index if device.index is not None else torch_device_fn.current_device()
    )
    props = driver.active.utils.get_device_properties(index)
    return int(props["num_vectorcore"])


def normal_functional(self, mean=0.0, std=1.0, *, generator=None):
    """Return a fresh contiguous tensor sampled from N(mean, std^2)."""
    logger.debug("GEMS_ASCEND NORMAL_FUNCTIONAL")
    mean_f = float(mean)
    std_f = float(std)
    if math.isnan(std_f) or std_f < 0.0:
        raise RuntimeError(f"normal expects std >= 0.0, but found std {std}")

    device = self.device
    if generator is not None:
        g_dev = generator.device
        if g_dev.type != device.type or (
            g_dev.index is not None and g_dev.index != device.index
        ):
            raise RuntimeError(
                f"Expected a '{device.type}' device type for generator "
                f"but found '{g_dev.type}'"
            )

    shape = self.shape
    out = torch.empty(shape, device=device, dtype=self.dtype)
    n = volume(shape)

    with torch_device_fn.device(device):
        # This path uses a deterministic stream key rather than use_fast_rng.
        seed, offset = philox_backend_seed_offset(
            _STREAM_OFFSET_STEP, generator=generator
        )
        if n == 0:
            return out

        key = _stream_key(seed, offset)
        k0 = _signed_word(key)
        k1 = _signed_word(key >> 32)
        cores = _vector_core_count(device)

        is_f64 = self.dtype == torch.float64
        out_arg = out.view(torch.int64) if is_f64 else out

        # Persistent kernel amortizes its 2x _mix32 seed prologue once each
        # vector core handles at least ~2 waves; below that crossover, the
        # single-pass kernel (1x _mix32 + LCG, zero loop overhead) is faster.
        small_block = 256
        if n <= 2 * 4096 * cores:
            grid = (triton.cdiv(n, 2 * small_block),)
            _normal_small_kernel[grid](
                out_arg,
                n,
                k0,
                k1,
                mean_f,
                std_f,
                BLOCK=small_block,
                CAST_F64=is_f64,
            )
            return out

        use_fp16_math = (
            self.dtype in (torch.float16, torch.bfloat16)
            and math.isfinite(mean_f)
            and math.isfinite(std_f)
            and (abs(mean_f) + 6.0 * std_f <= _FP16_SAFE_LIMIT)
            and (std_f == 0.0 or std_f >= _FP16_MIN_STD)
        )
        block = 8192 if use_fp16_math else (2048 if is_f64 else 4096)
        use_tle_copy = use_fp16_math and (self.dtype == torch.bfloat16)
        wide = n >= (1 << 31) - 2 * block
        nfull = n // (2 * block)
        grid = (min(cores, max(1, nfull)),)
        _normal_persistent_kernel[grid](
            out_arg,
            n,
            k0,
            k1,
            mean_f,
            std_f,
            BLOCK=block,
            FP16_MATH=use_fp16_math,
            USE_TLE_COPY=use_tle_copy,
            CAST_F64=is_f64,
            INDEX=tl.int64 if wide else tl.int32,
        )

    return out
