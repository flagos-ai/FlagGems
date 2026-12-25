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

"""Ascend TLE implementation of ``aten::chalf``.

CANN ``aclnnInplaceCopy`` rejects ``DT_COMPLEX32`` with error ``161002`` for
every non-complex32 dtype (as well as ``complex32`` copies and ``resolve_conj``),
and BiShengIR does not lower ``float64 -> float16`` (``arith::TruncFOp``) or
``fp8 -> float16`` (``arith::ExtFOp``).  This backend implements all 15 PyTorch
dtypes natively on NPU AI Vector Cores with zero CPU fallback:

* Real inputs pack the converted ``float16`` real part into the low 16 bits of
  a contiguous ``int32`` word (upper 16 bits zero = ``+0.0`` imaginary part),
  replacing stride-2 scattered stores with a single full-bandwidth TLE DMA.
* Each vector core streams a contiguous balanced tile chunk using a scalar
  64-bit base pointer plus 32-bit lane offsets to maximize HBM row-buffer hits
  while remaining int64-safe above 2^30 elements.
* ``float8_e4m3fn``, ``float8_e5m2``, ``float64`` and ``complex128`` perform
  bit-exact IEEE-754 conversions in 32-bit integer vector arithmetic.
* Non-overlapping dense layouts (contiguous, ``channels_last``, transposed)
  under ``preserve_format`` share identical physical order with an
  ``empty_strided`` output and execute directly as a 1D flat stream.
"""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_FP8_E4M3FN = getattr(torch, "float8_e4m3fn", None)
_FP8_E5M2 = getattr(torch, "float8_e5m2", None)

# Mode tags for _chalf_real_tle_kernel
_MODE_FP16_RAW = 0
_MODE_CAST_F16 = 1
_MODE_FP8_E4M3FN = 2
_MODE_FP8_E5M2 = 3
_MODE_BOOL_U8 = 4

# Continuous power-of-2 UB capacity tile tiers (sized for 2-stage double buffering)
_SMALL_N_LIMIT = 8192
_MID_N_LIMIT = 131072
_TILE_SMALL = 1024
_TILE_MID = 4096
_TILE_REAL_LARGE = 8192
_TILE_I64_LARGE = 4096
_TILE_F64_LARGE = 2048


def _get_vector_cores(device: torch.device) -> int:
    """Query the active NPU's runtime AI Vector Core count."""
    idx = device.index if device.index is not None else 0
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        n_cores = int(props.get("num_vectorcore") or 0)
        if n_cores > 0:
            return n_cores
    except Exception:
        pass
    return max(1, int(get_codegen_config().max_grid_size[0]))


def _select_tile(n: int, max_tile: int) -> int:
    """Select power-of-2 UB tile tier by element count and dtype byte ceiling."""
    if n <= _SMALL_N_LIMIT:
        return min(_TILE_SMALL, max_tile)
    if n <= _MID_N_LIMIT:
        return min(_TILE_MID, max_tile)
    return max_tile


def _is_non_overlapping_and_dense(shape, stride) -> bool:
    """Return True iff (shape, stride) covers a dense, non-overlapping span."""
    if 0 in shape:
        return True
    dims = [(stride[i], shape[i]) for i in range(len(shape)) if shape[i] > 1]
    dims.sort()
    expected = 1
    for st, sz in dims:
        if st != expected:
            return False
        expected *= sz
    return True


def _channels_last_strides(shape, ndim: int):
    """Compute PyTorch channels_last (4D) or channels_last_3d (5D) strides."""
    if len(shape) != ndim:
        fmt_name = "channels_last" if ndim == 4 else "channels_last_3d"
        raise RuntimeError(f"required rank {ndim} tensor to use {fmt_name} format")
    order = [1] + list(range(ndim - 1, 1, -1)) + [0]
    strides = [0] * ndim
    cur = 1
    for d in order:
        strides[d] = cur
        cur *= max(shape[d], 1)
    return tuple(strides)


@triton.jit
def _e4m3fn_u8_to_f16_bits(b_u8):
    """Bit-exact float8_e4m3fn (uint8) -> float16 bits (int32 in [0, 0xFFFF])."""
    b = b_u8.to(tl.int32) & 0xFF
    sign = (b & 0x80) << 8
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    normal = sign | ((exp + 8) << 10) | (mant << 7)
    sub_f16 = (mant.to(tl.float32) * 0.001953125).to(tl.float16)
    sub = sign | (sub_f16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF)
    is_nan = (exp == 15) & (mant == 7)
    res = tl.where(exp == 0, sub, normal)
    return tl.where(is_nan, sign | 0x7F80, res)


@triton.jit
def _e5m2_u8_to_f16_bits(b_u8):
    """Bit-exact float8_e5m2 (uint8) -> float16 bits (int32 in [0, 0xFFFF])."""
    b = b_u8.to(tl.int32) & 0xFF
    res = b << 8
    is_nan = (b & 0x7F) > 0x7C
    return tl.where(is_nan, res | 0x0200, res)


@triton.jit
def _f64_words_to_f16_bits(lo, hi):
    """Bit-exact PyTorch float64 -> float32 -> float16 (int32 in [0, 0xFFFF])."""
    sign_f32 = hi & (-2147483648)
    exp64 = (hi >> 20) & 0x7FF
    mant_hi = hi & 0xFFFFF
    lo_nz = (lo != 0).to(tl.int32)

    exp32 = exp64 - 896
    m23 = (mant_hi << 3) | ((lo >> 29) & 0x7)
    rb = (lo >> 28) & 1
    sb = ((lo & 0x0FFFFFFF) != 0).to(tl.int32)
    inc = rb & (sb | (m23 & 1))
    f32_bits = (sign_f32 | (exp32 << 23) | m23) + inc

    f32_bits = tl.where(exp64 < 997, sign_f32, f32_bits)
    f32_bits = tl.where(exp64 >= 1039, sign_f32 | 0x7F800000, f32_bits)
    is_nan = (exp64 == 0x7FF) & ((mant_hi | lo_nz) != 0)
    f32_bits = tl.where(is_nan, sign_f32 | 0x7FC00000, f32_bits)

    h = f32_bits.to(tl.float32, bitcast=True).to(tl.float16)
    bits = h.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return tl.where(is_nan, 0x7E00, bits)


@triton.jit(do_not_specialize=["n"])
def _chalf_real_tle_kernel(
    in_ptr,
    out_i32_ptr,
    n,
    MODE: tl.constexpr,
    NEG: tl.constexpr,
    TILE: tl.constexpr,
):
    """Stream real/integer/bool/fp8 inputs into complex32 (packed int32)."""
    n64 = n.to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    nfull = n64 // TILE
    base_tiles = nfull // nprog
    extra = nfull % nprog
    my_tiles = (base_tiles + tl.where(pid < extra, 1, 0)).to(tl.int32)
    start_tile = pid * base_tiles + tl.minimum(pid, extra)

    in_ub = tle.dsa.alloc(
        [TILE], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    out_ub = tle.dsa.alloc([TILE], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    lane = tl.arange(0, TILE)

    for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
        base_off = (start_tile + i.to(tl.int64)) * TILE
        tle.dsa.copy((in_ptr + base_off) + lane, in_ub, [TILE])
        x = tle.dsa.to_tensor(in_ub)
        if MODE == 0:
            w = x.to(tl.int32) & 0xFFFF
        elif MODE == 2:
            w = _e4m3fn_u8_to_f16_bits(x)
        elif MODE == 3:
            w = _e5m2_u8_to_f16_bits(x)
        elif MODE == 4:
            w = tl.where(x != 0, 0x3C00, 0)
        else:
            h = x.to(tl.float16).to(tl.int16, bitcast=True)
            w = h.to(tl.int32) & 0xFFFF
        if NEG:
            w = w ^ 0x8000
        r_ub = tle.dsa.to_buffer(w, bind_buffer=out_ub)
        tle.dsa.copy(r_ub, (out_i32_ptr + base_off) + lane, [TILE])

    rem = n64 - nfull * TILE
    if (pid == 0) and (rem > 0):
        base_off = nfull * TILE
        mask = lane < rem
        x = tl.load((in_ptr + base_off) + lane, mask=mask, other=0)
        if MODE == 0:
            w = x.to(tl.int32) & 0xFFFF
        elif MODE == 2:
            w = _e4m3fn_u8_to_f16_bits(x)
        elif MODE == 3:
            w = _e5m2_u8_to_f16_bits(x)
        elif MODE == 4:
            w = tl.where(x != 0, 0x3C00, 0)
        else:
            h = x.to(tl.float16).to(tl.int16, bitcast=True)
            w = h.to(tl.int32) & 0xFFFF
        if NEG:
            w = w ^ 0x8000
        tl.store((out_i32_ptr + base_off) + lane, w, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _chalf_complex_tle_kernel(
    in_ptr,
    out_ptr,
    n,
    IS_C32: tl.constexpr,
    SIGN_MODE: tl.constexpr,
    TILE: tl.constexpr,
):
    """Stream complex32 (int32) or complex64 (float32 slots -> float16) inputs.

    ``SIGN_MODE`` bitmask: bit 0 = conj (negate imag), bit 1 = neg (negate both).
    """
    n64 = n.to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    nfull = n64 // TILE
    base_tiles = nfull // nprog
    extra = nfull % nprog
    my_tiles = (base_tiles + tl.where(pid < extra, 1, 0)).to(tl.int32)
    start_tile = pid * base_tiles + tl.minimum(pid, extra)

    in_ub = tle.dsa.alloc(
        [TILE], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    if not IS_C32:
        out_ub = tle.dsa.alloc(
            [TILE], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB
        )
    lane = tl.arange(0, TILE)

    for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
        base_off = (start_tile + i.to(tl.int64)) * TILE
        tle.dsa.copy((in_ptr + base_off) + lane, in_ub, [TILE])
        if IS_C32:
            if SIGN_MODE == 0:
                tle.dsa.copy(in_ub, (out_ptr + base_off) + lane, [TILE])
            else:
                x = tle.dsa.to_tensor(in_ub, writable=True)
                if SIGN_MODE == 1:
                    w = x ^ (-2147483648)
                elif SIGN_MODE == 2:
                    w = x ^ (-2147450880)
                else:
                    w = x ^ 0x8000
                r_ub = tle.dsa.to_buffer(w, bind_buffer=in_ub)
                tle.dsa.copy(r_ub, (out_ptr + base_off) + lane, [TILE])
        else:
            x = tle.dsa.to_tensor(in_ub)
            h = x.to(tl.float16)
            if SIGN_MODE == 1:
                h = tl.where((lane & 1) == 1, -h, h)
            elif SIGN_MODE == 2:
                h = -h
            elif SIGN_MODE == 3:
                h = tl.where((lane & 1) == 0, -h, h)
            r_ub = tle.dsa.to_buffer(h, bind_buffer=out_ub)
            tle.dsa.copy(r_ub, (out_ptr + base_off) + lane, [TILE])

    rem = n64 - nfull * TILE
    if (pid == 0) and (rem > 0):
        base_off = nfull * TILE
        mask = lane < rem
        x = tl.load((in_ptr + base_off) + lane, mask=mask, other=0)
        if IS_C32:
            if SIGN_MODE == 1:
                x = x ^ (-2147483648)
            elif SIGN_MODE == 2:
                x = x ^ (-2147450880)
            elif SIGN_MODE == 3:
                x = x ^ 0x8000
            tl.store((out_ptr + base_off) + lane, x, mask=mask)
        else:
            h = x.to(tl.float16)
            if SIGN_MODE == 1:
                h = tl.where((lane & 1) == 1, -h, h)
            elif SIGN_MODE == 2:
                h = -h
            elif SIGN_MODE == 3:
                h = tl.where((lane & 1) == 0, -h, h)
            tl.store((out_ptr + base_off) + lane, h, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _chalf_f64_tle_kernel(
    in_i64_ptr,
    out_ptr,
    n,
    IS_COMPLEX: tl.constexpr,
    CONJ: tl.constexpr,
    NEG: tl.constexpr,
    TILE: tl.constexpr,
):
    """Stream float64 (real) or complex128 (2*n float64 slots) to complex32."""
    n64 = n.to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    nfull = n64 // TILE
    base_tiles = nfull // nprog
    extra = nfull % nprog
    my_tiles = (base_tiles + tl.where(pid < extra, 1, 0)).to(tl.int32)
    start_tile = pid * base_tiles + tl.minimum(pid, extra)

    in_ub = tle.dsa.alloc([TILE], dtype=tl.int64, mem_addr_space=tle.dsa.ascend.UB)
    if IS_COMPLEX:
        out_ub = tle.dsa.alloc([TILE], dtype=tl.int16, mem_addr_space=tle.dsa.ascend.UB)
    else:
        out_ub = tle.dsa.alloc([TILE], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    lane = tl.arange(0, TILE)

    for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
        base_off = (start_tile + i.to(tl.int64)) * TILE
        tle.dsa.copy((in_i64_ptr + base_off) + lane, in_ub, [TILE])
        raw = tle.dsa.to_tensor(in_ub)
        lo = (raw & 0xFFFFFFFF).to(tl.int32)
        hi = (raw >> 32).to(tl.int32)
        w = _f64_words_to_f16_bits(lo, hi)
        if NEG:
            w = w ^ 0x8000
        if IS_COMPLEX and CONJ:
            w = tl.where((lane & 1) == 1, w ^ 0x8000, w)
        if IS_COMPLEX:
            r_ub = tle.dsa.to_buffer(w.to(tl.int16), bind_buffer=out_ub)
            tle.dsa.copy(r_ub, (out_ptr + base_off) + lane, [TILE])
        else:
            r_ub = tle.dsa.to_buffer(w, bind_buffer=out_ub)
            tle.dsa.copy(r_ub, (out_ptr + base_off) + lane, [TILE])

    rem = n64 - nfull * TILE
    if (pid == 0) and (rem > 0):
        base_off = nfull * TILE
        mask = lane < rem
        raw = tl.load((in_i64_ptr + base_off) + lane, mask=mask, other=0)
        lo = (raw & 0xFFFFFFFF).to(tl.int32)
        hi = (raw >> 32).to(tl.int32)
        w = _f64_words_to_f16_bits(lo, hi)
        if NEG:
            w = w ^ 0x8000
        if IS_COMPLEX and CONJ:
            w = tl.where((lane & 1) == 1, w ^ 0x8000, w)
        if IS_COMPLEX:
            tl.store((out_ptr + base_off) + lane, w.to(tl.int16), mask=mask)
        else:
            tl.store((out_ptr + base_off) + lane, w, mask=mask)


def _materialize_contiguous(raw: torch.Tensor) -> torch.Tensor:
    """Contiguate a tensor safely without triggering aclnn on complex32/fp8."""
    dt = raw.dtype
    if dt == torch.complex32:
        return raw.view(torch.int32).contiguous().view(torch.complex32)
    if dt == _FP8_E4M3FN or dt == _FP8_E5M2:
        return raw.view(torch.uint8).contiguous().view(dt)
    if dt == torch.float64:
        return raw.view(torch.int64).contiguous().view(torch.float64)
    if dt == torch.complex128:
        return torch.view_as_complex(
            torch.view_as_real(raw).view(torch.int64).contiguous().view(torch.float64)
        )
    return raw.contiguous()


def _prepare_io(raw: torch.Tensor, memory_format):
    """Allocate output honoring memory_format and return aligned 1D views."""
    shape = raw.shape
    numel = raw.numel()
    mf = torch.preserve_format if memory_format is None else memory_format

    if mf == torch.preserve_format:
        if _is_non_overlapping_and_dense(shape, raw.stride()):
            output = torch.empty_strided(
                shape, raw.stride(), dtype=torch.complex32, device=raw.device
            )
            if numel == 0:
                return None, None, output
            src_flat = raw.as_strided((numel,), (1,), raw.storage_offset())
            out_flat = output.as_strided((numel,), (1,))
            return src_flat, out_flat, output
        output = torch.empty(shape, dtype=torch.complex32, device=raw.device)
        if numel == 0:
            return None, None, output
        src_flat = _materialize_contiguous(raw).reshape(-1)
        return src_flat, output.reshape(-1), output

    if mf == torch.contiguous_format:
        output = torch.empty(shape, dtype=torch.complex32, device=raw.device)
        if numel == 0:
            return None, None, output
        src = raw if raw.is_contiguous() else _materialize_contiguous(raw)
        return src.reshape(-1), output.reshape(-1), output

    if mf in (torch.channels_last, torch.channels_last_3d):
        ndim = 4 if mf == torch.channels_last else 5
        target_strides = _channels_last_strides(shape, ndim)
        output = torch.empty_strided(
            shape, target_strides, dtype=torch.complex32, device=raw.device
        )
        if numel == 0:
            return None, None, output
        if raw.stride() == target_strides and _is_non_overlapping_and_dense(
            shape, raw.stride()
        ):
            src_flat = raw.as_strided((numel,), (1,), raw.storage_offset())
        else:
            perm = (0, 2, 3, 1) if ndim == 4 else (0, 2, 3, 4, 1)
            src_flat = _materialize_contiguous(raw.permute(perm)).reshape(-1)
        out_flat = output.as_strided((numel,), (1,))
        return src_flat, out_flat, output

    raise RuntimeError(f"Unsupported memory_format for chalf: {mf}")


def chalf(input: torch.Tensor, memory_format=None) -> torch.Tensor:
    """Return a ``complex32`` copy of ``input`` executed natively on Ascend NPU."""
    logger.debug("GEMS_ASCEND CHALF")

    is_conj = input.is_conj()
    is_neg = input.is_neg()
    raw = input
    if is_conj:
        raw = torch.conj(raw)
    if is_neg:
        raw = raw._neg_view()

    src_flat, out_flat, output = _prepare_io(raw, memory_format)
    if src_flat is None:
        return output

    n = src_flat.numel()
    dt = raw.dtype
    max_cores = _get_vector_cores(raw.device)

    with torch_device_fn.device(raw.device):
        if dt == torch.float64:
            tile = _select_tile(n, _TILE_F64_LARGE)
            grid = (min(triton.cdiv(n, tile), max_cores),)
            _chalf_f64_tle_kernel[grid](
                src_flat.view(torch.int64),
                out_flat.view(torch.int32),
                n,
                IS_COMPLEX=False,
                CONJ=False,
                NEG=is_neg,
                TILE=tile,
            )
            return output

        if dt == torch.complex128:
            n_slots = n * 2
            tile = _select_tile(n_slots, _TILE_F64_LARGE)
            grid = (min(triton.cdiv(n_slots, tile), max_cores),)
            in_i64 = torch.view_as_real(src_flat).view(torch.int64).reshape(-1)
            out_i16 = torch.view_as_real(out_flat).view(torch.int16).reshape(-1)
            _chalf_f64_tle_kernel[grid](
                in_i64,
                out_i16,
                n_slots,
                IS_COMPLEX=True,
                CONJ=is_conj,
                NEG=is_neg,
                TILE=tile,
            )
            return output

        if dt == torch.complex32:
            tile = _select_tile(n, _TILE_REAL_LARGE)
            grid = (min(triton.cdiv(n, tile), max_cores),)
            sign_mode = (1 if is_conj else 0) | (2 if is_neg else 0)
            _chalf_complex_tle_kernel[grid](
                src_flat.view(torch.int32),
                out_flat.view(torch.int32),
                n,
                IS_C32=True,
                SIGN_MODE=sign_mode,
                TILE=tile,
            )
            return output

        if dt == torch.complex64:
            n_slots = n * 2
            tile = _select_tile(n_slots, _TILE_REAL_LARGE)
            grid = (min(triton.cdiv(n_slots, tile), max_cores),)
            sign_mode = (1 if is_conj else 0) | (2 if is_neg else 0)
            in_f32 = torch.view_as_real(src_flat).reshape(-1)
            out_f16 = torch.view_as_real(out_flat).reshape(-1)
            _chalf_complex_tle_kernel[grid](
                in_f32,
                out_f16,
                n_slots,
                IS_C32=False,
                SIGN_MODE=sign_mode,
                TILE=tile,
            )
            return output

        # Real / integer / bool / fp8 path -> packed int32 output
        if dt == torch.float16:
            in_buf, mode = src_flat.view(torch.int16), _MODE_FP16_RAW
            large_tile = _TILE_REAL_LARGE
        elif dt == _FP8_E4M3FN:
            in_buf, mode = src_flat.view(torch.uint8), _MODE_FP8_E4M3FN
            large_tile = _TILE_F64_LARGE
        elif dt == _FP8_E5M2:
            in_buf, mode = src_flat.view(torch.uint8), _MODE_FP8_E5M2
            large_tile = _TILE_I64_LARGE
        elif dt == torch.bool:
            in_buf, mode = src_flat.view(torch.uint8), _MODE_BOOL_U8
            large_tile = _TILE_REAL_LARGE
        else:
            in_buf, mode = src_flat, _MODE_CAST_F16
            large_tile = _TILE_I64_LARGE if dt == torch.int64 else _TILE_REAL_LARGE

        tile = _select_tile(n, large_tile)
        grid = (min(triton.cdiv(n, tile), max_cores),)
        _chalf_real_tle_kernel[grid](
            in_buf,
            out_flat.view(torch.int32),
            n,
            MODE=mode,
            NEG=is_neg,
            TILE=tile,
        )
        return output
