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

"""Ascend TLE implementation of fill forward and backward operators."""

import logging
import math
import struct

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_CORE_CACHE = {}
_SINGLE_CORE_MAX_ELEMS = 16384
_SMALL_BLOCK = 4096
_LARGE_BLOCK = 8192
_FP64_BLOCK = 128
_STRIDED_BLOCK = 2048
_MAX_STRIDED_RANK = 8


def _vector_core_num(device_index):
    """Query Ascend vector core count at runtime without hardcoding."""
    cached = _CORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    num = 0
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        num = int(props.get("num_vectorcore") or 0)
    except Exception:
        num = 0
    if num <= 0:
        try:
            num = int(
                torch.npu.get_device_limit(device_index).get("vector_core_num") or 0
            )
        except Exception:
            num = 0
    if num <= 0:
        num = 1
    _CORE_CACHE[device_index] = num
    return num


def _device_index(tensor):
    idx = tensor.device.index
    if idx is not None:
        return idx
    try:
        return int(torch.npu.current_device())
    except Exception:
        return 0


def _forward_block(itemsize, n):
    if n <= _SINGLE_CORE_MAX_ELEMS:
        return _SMALL_BLOCK
    return max(_SMALL_BLOCK, min(32768, 32768 // max(itemsize, 1)))


def _backward_block(n):
    if n <= _SINGLE_CORE_MAX_ELEMS:
        return _SMALL_BLOCK
    return _LARGE_BLOCK


def _is_differentiable_dtype(dtype):
    return dtype.is_floating_point or dtype.is_complex


def _check_inplace_autograd(tensor):
    """Reject forbidden in-place autograd mutations before modifying storage."""
    if tensor.is_inference() and not torch._C.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed"
        )
    if not (torch.is_grad_enabled() and tensor.requires_grad):
        return
    if tensor._base is not None:
        meta = torch._C._autograd._get_creation_meta(tensor)
        kinds = torch._C._autograd.CreationMeta
        if meta == kinds.MULTI_OUTPUT_NODE:
            raise RuntimeError(
                "Cannot modify an output of a function that returns multiple views inplace"
            )
        if meta == kinds.NO_GRAD_MODE:
            raise RuntimeError(
                "A view was created in no_grad mode and is being modified "
                "inplace with grad mode enabled"
            )
        if meta != kinds.DEFAULT:
            raise RuntimeError(f"Cannot modify a view created under {meta} inplace")
    if tensor.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if tensor._base is not None and tensor._base.is_leaf and tensor._base.requires_grad:
        raise RuntimeError(
            "a view of a leaf Variable that requires grad is being used in an in-place operation."
        )


def _collapse_strided_layout(shape, strides):
    """Collapse unit and adjacent contiguous axes to minimize index divisions."""
    dims = []
    for size, stride in zip(shape, strides):
        if size == 1:
            continue
        if dims and dims[-1][1] == size * stride:
            prev_size, _ = dims[-1]
            dims[-1] = (prev_size * size, stride)
        else:
            dims.append((size, stride))
    if not dims:
        return (1,), (1,)
    return tuple(d[0] for d in dims), tuple(d[1] for d in dims)


def _pack_f64_bits(value):
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


def _pack_c64_bits(value):
    c = complex(value)
    return struct.unpack("<q", struct.pack("<ff", c.real, c.imag))[0]


def _validate_int_scalar(value, dtype):
    if isinstance(value, complex):
        raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    if dtype == torch.uint8:
        if isinstance(value, float) and value < 0.0:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        val_i = int(value)
        if val_i > 255:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        return val_i & 0xFF
    val_i = int(value)
    info = torch.iinfo(dtype)
    if val_i < info.min or val_i > info.max:
        raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    return val_i


@triton.jit
def _f64_add_bits(a_in, b_in):
    """Bit-exact IEEE-754 binary64 addition in int64 arithmetic (no f64 HIVM ops)."""
    ABS_MASK: tl.constexpr = 0x7FFFFFFFFFFFFFFF
    EXP_MASK: tl.constexpr = 0x7FF
    FRAC_MASK: tl.constexpr = 0x000FFFFFFFFFFFFF
    IMP_BIT: tl.constexpr = 0x0010000000000000
    QNAN: tl.constexpr = 0x7FF8000000000000

    abs_a = a_in & ABS_MASK
    abs_b = b_in & ABS_MASK
    swap = abs_a < abs_b
    a = tl.where(swap, b_in, a_in)
    b = tl.where(swap, a_in, b_in)

    sa = (a >> 63) & 1
    sb = (b >> 63) & 1
    ea = (a >> 52) & EXP_MASK
    eb = (b >> 52) & EXP_MASK
    fa = a & FRAC_MASK
    fb = b & FRAC_MASK

    a_is_spec = ea == EXP_MASK
    b_is_spec = eb == EXP_MASK
    a_nan = a_is_spec & (fa != 0)
    b_nan = b_is_spec & (fb != 0)
    a_inf = a_is_spec & (fa == 0)
    b_inf = b_is_spec & (fb == 0)

    eff_ea = tl.where(ea == 0, 1, ea)
    eff_eb = tl.where(eb == 0, 1, eb)
    ma = tl.where(ea == 0, fa, fa | IMP_BIT) << 3
    mb = tl.where(eb == 0, fb, fb | IMP_BIT) << 3

    diff = eff_ea - eff_eb
    clamped_diff = tl.minimum(diff, 60)
    mask_lo = (tl.full(diff.shape, 1, tl.int64) << clamped_diff) - 1
    sticky = tl.where(
        diff >= 56,
        tl.where(mb != 0, 1, 0),
        tl.where((mb & mask_lo) != 0, 1, 0),
    )
    mb_shifted = tl.where(diff >= 56, 0, mb >> clamped_diff) | sticky

    same_sign = sa == sb
    m_sum = tl.where(same_sign, ma + mb_shifted, ma - mb_shifted)

    carry = m_sum >= (1 << 56)
    e_res = tl.where(carry, eff_ea + 1, eff_ea)
    m_res = tl.where(carry, (m_sum >> 1) | (m_sum & 1), m_sum)

    need_norm = (~carry) & (m_res != 0) & (m_res < (1 << 55)) & (e_res > 1)
    s32 = need_norm & (m_res < (1 << 23)) & (e_res > 32)
    m_res = tl.where(s32, m_res << 32, m_res)
    e_res = tl.where(s32, e_res - 32, e_res)
    s16 = need_norm & (m_res < (1 << 39)) & (e_res > 16)
    m_res = tl.where(s16, m_res << 16, m_res)
    e_res = tl.where(s16, e_res - 16, e_res)
    s8 = need_norm & (m_res < (1 << 47)) & (e_res > 8)
    m_res = tl.where(s8, m_res << 8, m_res)
    e_res = tl.where(s8, e_res - 8, e_res)
    s4 = need_norm & (m_res < (1 << 51)) & (e_res > 4)
    m_res = tl.where(s4, m_res << 4, m_res)
    e_res = tl.where(s4, e_res - 4, e_res)
    s2 = need_norm & (m_res < (1 << 53)) & (e_res > 2)
    m_res = tl.where(s2, m_res << 2, m_res)
    e_res = tl.where(s2, e_res - 2, e_res)
    s1 = need_norm & (m_res < (1 << 54)) & (e_res > 1)
    m_res = tl.where(s1, m_res << 1, m_res)
    e_res = tl.where(s1, e_res - 1, e_res)
    s1b = need_norm & (m_res < (1 << 55)) & (e_res > 1)
    m_res = tl.where(s1b, m_res << 1, m_res)
    e_res = tl.where(s1b, e_res - 1, e_res)

    guard = (m_res >> 2) & 1
    rs = m_res & 3
    lsb = (m_res >> 3) & 1
    round_up = (guard != 0) & ((rs != 0) | (lsb != 0))
    m_rounded = (m_res >> 3) + tl.where(round_up, 1, 0)

    post_carry = m_rounded >= (1 << 53)
    m_final = tl.where(post_carry, m_rounded >> 1, m_rounded)
    e_final = tl.where(post_carry, e_res + 1, e_res)

    is_sub = (m_final & IMP_BIT) == 0
    e_final = tl.where(is_sub, 0, e_final)

    is_ovf = e_final >= EXP_MASK
    sign_bits = sa << 63
    normal_bits = tl.where(
        is_ovf,
        sign_bits | (EXP_MASK << 52),
        sign_bits | (e_final << 52) | (m_final & FRAC_MASK),
    )

    both_zero = (abs_a == 0) & (abs_b == 0)
    zero_sign = tl.where(both_zero, (sa & sb) << 63, 0)
    res = tl.where(m_sum == 0, zero_sign, normal_bits)

    res = tl.where(b_inf, b, res)
    res = tl.where(a_inf, a, res)
    res = tl.where(a_nan | b_nan | (a_inf & b_inf & (sa != sb)), QNAN, res)
    return res


@libentry()
@triton.jit(do_not_specialize=["n", "num_full", "val_f", "val_i"])
def _fill_forward_tle_kernel(
    out_ptr,
    value_ptr,
    n,
    num_full,
    val_f,
    val_i,
    HAS_TENSOR: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Dynamic TLE contiguous fill kernel (also serves zero-only backward)."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    elem_ty = out_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    if HAS_TENSOR:
        if IS_BOOL:
            # ATen uses nonzero truthiness for bool fills, including
            # fractional floating-point and NaN scalar tensors.
            v = (tl.load(value_ptr) != 0).to(elem_ty)
        else:
            v = tl.load(value_ptr).to(elem_ty)
    elif IS_BOOL:
        v = (val_i != 0).to(elem_ty)
    elif IS_FLOAT:
        v = val_f.to(elem_ty)
    else:
        v = val_i.to(elem_ty)

    tile = tl.zeros([BLOCK], dtype=elem_ty) + v
    ub_val = tle.dsa.to_buffer(tile, space=tle.dsa.ascend.UB)

    q = num_full // nprog
    r = num_full - q * nprog
    start_t = pid * q + tl.minimum(pid, r)
    nit = q + tl.where(pid < r, 1, 0)

    # Store-only constant UB buffer needs no software-pipelined loads; issue
    # two back-to-back DMA descriptors per iteration to keep MTE3 saturated.
    pairs = nit // 2
    for i in range(0, pairs):
        t0 = start_t + 2 * i
        tle.dsa.copy(ub_val, out_ptr + t0 * BLOCK + lanes, [BLOCK])
        tle.dsa.copy(ub_val, out_ptr + (t0 + 1) * BLOCK + lanes, [BLOCK])
    if (nit - 2 * pairs) > 0:
        t_last = start_t + 2 * pairs
        tle.dsa.copy(ub_val, out_ptr + t_last * BLOCK + lanes, [BLOCK])

    if HAS_TAIL:
        rem = n - num_full * BLOCK
        if (pid == nprog - 1) and (rem > 0):
            base = num_full.to(tl.int64) * BLOCK
            tail_tile = tl.zeros([BLOCK], dtype=elem_ty) + v
            tl.store((out_ptr + base) + lanes, tail_tile, mask=lanes < rem)


@libentry()
@triton.jit(do_not_specialize=["n", "val_f", "val_i"])
def _fill_strided_kernel(
    out_ptr,
    value_ptr,
    n,
    val_f,
    val_i,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    k0,
    k1,
    k2,
    k3,
    k4,
    k5,
    k6,
    k7,
    HAS_TENSOR: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Dynamic persistent strided fill kernel for non-contiguous views."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    elem_ty = out_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    if HAS_TENSOR:
        if IS_BOOL:
            v = (tl.load(value_ptr) != 0).to(elem_ty)
        else:
            v = tl.load(value_ptr).to(elem_ty)
    elif IS_BOOL:
        v = (val_i != 0).to(elem_ty)
    elif IS_FLOAT:
        v = val_f.to(elem_ty)
    else:
        v = val_i.to(elem_ty)

    tile = tl.zeros([BLOCK], dtype=elem_ty) + v
    shapes = (s0, s1, s2, s3, s4, s5, s6, s7)
    strides = (k0, k1, k2, k3, k4, k5, k6, k7)
    ntiles = tl.cdiv(n.to(tl.int64), BLOCK)
    for t in range(pid, ntiles, nprog):
        flat = t * BLOCK + lanes.to(tl.int64)
        mask = flat < n
        rem = flat
        off = tl.zeros([BLOCK], dtype=tl.int64)
        for d in tl.static_range(RANK):
            size_d = shapes[d].to(tl.int64)
            stride_d = strides[d].to(tl.int64)
            off += (rem % size_d) * stride_d
            rem = rem // size_d
        tl.store(out_ptr + off, tile, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n", "num_full"])
def _fill_backward_fused_tle_kernel(
    grad_out_ptr,
    grad_inp_ptr,
    out_val_ptr,
    n,
    num_full,
    BLOCK: tl.constexpr,
    WRITE_ZERO: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    NEGATE: tl.constexpr = False,
):
    """Fused TLE backward kernel: overlaps MTE2 sum-reduction with MTE3 zero-fill."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    elem_ty = grad_out_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if WRITE_ZERO:
        ub_zero = tle.dsa.to_buffer(
            tl.zeros([BLOCK], dtype=elem_ty), space=tle.dsa.ascend.UB
        )

    q = num_full // nprog
    r = num_full - q * nprog
    start_t = pid * q + tl.minimum(pid, r)
    nit = q + tl.where(pid < r, 1, 0)

    if nit > 0:
        for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            offs = (start_t + i) * BLOCK + lanes
            x = tl.load(grad_out_ptr + offs)
            acc += x.to(tl.float32)
            if WRITE_ZERO:
                tle.dsa.copy(ub_zero, grad_inp_ptr + offs, [BLOCK])

    if HAS_TAIL:
        rem = n - num_full * BLOCK
        if (pid == nprog - 1) and (rem > 0):
            base = num_full.to(tl.int64) * BLOCK
            mask = lanes < rem
            x_tail = tl.load((grad_out_ptr + base) + lanes, mask=mask, other=0)
            acc += x_tail.to(tl.float32)
            if WRITE_ZERO:
                tl.store(
                    (grad_inp_ptr + base) + lanes,
                    tl.zeros([BLOCK], dtype=elem_ty),
                    mask=mask,
                )

    partial = tl.sum(acc, axis=0)
    if DIRECT_OUT:
        out_val = -partial if NEGATE else partial
        tl.store(out_val_ptr, out_val.to(out_val_ptr.dtype.element_ty))
    else:
        tl.store(out_val_ptr + pid, partial)


@libentry()
@triton.jit(do_not_specialize=["n_partials"])
def _fill_backward_finalize_kernel(
    partials_ptr,
    out_ptr,
    n_partials,
    BLOCK: tl.constexpr,
    NEGATE: tl.constexpr = False,
):
    """Single-block final reduction over per-core partial sums."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n_partials
    vals = tl.load(partials_ptr + offs, mask=mask, other=0)
    total = tl.sum(vals, axis=0)
    if NEGATE:
        total = -total
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["n"])
def _fill_backward_fp64_reduce_kernel(
    in_bits_ptr,
    partials_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """Persistent IEEE-754 binary64 partial-sum kernel using int64 bit ops."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    ntiles = tl.cdiv(n.to(tl.int64), BLOCK)

    acc = tl.zeros([BLOCK], dtype=tl.int64)
    for t in range(pid, ntiles, nprog):
        base = t * BLOCK
        mask = (base + lanes.to(tl.int64)) < n
        x = tl.load((in_bits_ptr + base) + lanes, mask=mask, other=0)
        acc = _f64_add_bits(acc, x)

    tl.store((partials_ptr + pid * BLOCK) + lanes, acc)


@libentry()
@triton.jit(do_not_specialize=["n_in"])
def _fill_backward_fp64_finalize_kernel(
    partials_ptr,
    out_bits_ptr,
    n_in,
    NEGATE: tl.constexpr = False,
):
    """Pairwise tree IEEE-754 binary64 fold over per-core partial lane sums."""
    cur = n_in
    for _ in range(0, 16):
        if cur > 1:
            half = cur // 2
            for i in range(0, half):
                a = tl.load(partials_ptr + i)
                b = tl.load(partials_ptr + (cur - 1 - i))
                tl.store(partials_ptr + i, _f64_add_bits(a, b))
            cur = cur - half
    res = tl.load(partials_ptr)
    if NEGATE:
        res = res ^ tl.full((), -9223372036854775808, tl.int64)
    tl.store(out_bits_ptr, res)


def _prepare_fill_operands(out, value):
    """Normalize storage view and scalar/tensor operands for fill kernels.

    Returns ``(storage_out, has_tensor, value_ptr, val_f, val_i, is_float, is_bool)``.
    """
    is_bool = out.dtype == torch.bool
    if is_bool:
        storage_out = out.view(torch.uint8)
        if isinstance(value, torch.Tensor):
            if (
                value.device == out.device
                and value.dtype != torch.float64
                and not value.dtype.is_complex
            ):
                val_ptr = (
                    value.view(torch.uint8) if value.dtype == torch.bool else value
                )
                return storage_out, True, val_ptr, 0.0, 0, False, True
            val_i = 1 if bool(value.item()) else 0
            return storage_out, False, storage_out, 0.0, val_i, False, True
        val_i = 1 if bool(value) else 0
        return storage_out, False, storage_out, 0.0, val_i, False, True

    if out.dtype == torch.float64:
        storage_out = out.view(torch.int64)
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.float64 and value.device == out.device:
                return storage_out, True, value.view(torch.int64), 0.0, 0, False, False
            value = value.item()
        bits = _pack_f64_bits(value)
        return storage_out, False, storage_out, 0.0, bits, False, False

    if out.dtype == torch.complex64:
        storage_out = out.view(torch.int64)
        if isinstance(value, torch.Tensor):
            if (
                value.dtype == torch.complex64
                and value.device == out.device
                and not value.is_conj()
            ):
                return storage_out, True, value.view(torch.int64), 0.0, 0, False, False
            value = value.item()
        bits = _pack_c64_bits(value)
        return storage_out, False, storage_out, 0.0, bits, False, False

    has_tensor = False
    value_ptr = out
    val_f = 0.0
    val_i = 0
    if isinstance(value, torch.Tensor):
        if value.device != out.device:
            value = value.item()
        elif (
            value.dtype == torch.float64 and out.dtype != torch.float64
        ) or value.dtype.is_complex:
            # Ascend 910B cannot lower device-side f64 -> lower precision
            # conversion or complex loads in this kernel; materialize on host.
            value = value.item()
        else:
            has_tensor = True
            value_ptr = value.view(torch.uint8) if value.dtype == torch.bool else value

    if not has_tensor:
        if out.dtype.is_floating_point:
            val_f = float(value)
        else:
            val_i = _validate_int_scalar(value, out.dtype)

    return (
        out,
        has_tensor,
        value_ptr,
        val_f,
        val_i,
        out.dtype.is_floating_point,
        False,
    )


def _launch_fill_contiguous(out, value):
    n = out.numel()
    if n == 0:
        return out
    if out.is_conj():
        raw_out = out.conj()
        c = complex(
            value.item() if isinstance(value, torch.Tensor) else value
        ).conjugate()
        if raw_out.is_contiguous():
            _launch_fill_contiguous(raw_out, c)
        else:
            _launch_fill_strided(raw_out, c)
        return out
    if out.dtype == torch.complex128:
        c = complex(value.item() if isinstance(value, torch.Tensor) else value)
        rv = torch.view_as_real(out)
        _launch_fill_strided(rv[..., 0], c.real)
        _launch_fill_strided(rv[..., 1], c.imag)
        return out

    storage_out, has_tensor, value_ptr, val_f, val_i, is_float, is_bool = (
        _prepare_fill_operands(out, value)
    )
    block = _forward_block(storage_out.element_size(), n)
    num_full = n // block
    if n <= _SINGLE_CORE_MAX_ELEMS or num_full <= 1:
        progs = 1
    else:
        cores = _vector_core_num(_device_index(storage_out))
        progs = min(num_full, cores)

    with torch_device_fn.device(storage_out.device):
        _fill_forward_tle_kernel[(progs,)](
            storage_out,
            value_ptr,
            n,
            num_full,
            val_f,
            val_i,
            HAS_TENSOR=has_tensor,
            IS_FLOAT=is_float,
            IS_BOOL=is_bool,
            HAS_TAIL=(n % block) != 0,
            BLOCK=block,
        )
    return out


def _launch_fill_strided(out, value):
    n = out.numel()
    if n == 0:
        return out
    if out.is_conj():
        raw_out = out.conj()
        c = complex(
            value.item() if isinstance(value, torch.Tensor) else value
        ).conjugate()
        _launch_fill_strided(raw_out, c)
        return out
    if out.dtype == torch.complex128:
        c = complex(value.item() if isinstance(value, torch.Tensor) else value)
        rv = torch.view_as_real(out)
        _launch_fill_strided(rv[..., 0], c.real)
        _launch_fill_strided(rv[..., 1], c.imag)
        return out

    storage_out, has_tensor, value_ptr, val_f, val_i, is_float, is_bool = (
        _prepare_fill_operands(out, value)
    )
    collapsed_shape, collapsed_strides = _collapse_strided_layout(
        storage_out.shape, storage_out.stride()
    )
    rank = len(collapsed_shape)
    if rank > _MAX_STRIDED_RANK:
        if isinstance(value, torch.Tensor):
            from flag_gems.ops.fill import _fill_tensor_ as _generic_fill_tensor_

            return _generic_fill_tensor_(out, value)
        from flag_gems.ops.fill import _fill_scalar_ as _generic_fill_scalar_

        return _generic_fill_scalar_(out, value)

    shapes = tuple(reversed(collapsed_shape)) + (1,) * (_MAX_STRIDED_RANK - rank)
    strides = tuple(reversed(collapsed_strides)) + (1,) * (_MAX_STRIDED_RANK - rank)
    block = _STRIDED_BLOCK
    ntiles = (n + block - 1) // block
    cores = _vector_core_num(_device_index(storage_out))
    progs = min(ntiles, cores)

    with torch_device_fn.device(storage_out.device):
        _fill_strided_kernel[(progs,)](
            storage_out,
            value_ptr,
            n,
            val_f,
            val_i,
            *shapes,
            *strides,
            HAS_TENSOR=has_tensor,
            IS_FLOAT=is_float,
            IS_BOOL=is_bool,
            RANK=rank,
            BLOCK=block,
        )
    return out


def _zero_like_tle(grad_output):
    out = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    if out.numel() == 0:
        return out
    if out.dtype == torch.complex128:
        _launch_fill_contiguous(torch.view_as_real(out).view(torch.int64), 0)
        return out
    return _launch_fill_contiguous(out, 0)


def _sum_fp64_exact(tensor_c, negate=False):
    """Exact IEEE-754 binary64 sum of a contiguous float64 tensor on Ascend."""
    n = tensor_c.numel()
    out = torch.empty((), dtype=torch.float64, device=tensor_c.device)
    if n == 0:
        return _launch_fill_contiguous(out, 0.0)
    ntiles = (n + _FP64_BLOCK - 1) // _FP64_BLOCK
    cores = _vector_core_num(_device_index(tensor_c))
    progs = min(ntiles, cores)
    partials = torch.empty(
        (progs * _FP64_BLOCK,), dtype=torch.int64, device=tensor_c.device
    )
    with torch_device_fn.device(tensor_c.device):
        _fill_backward_fp64_reduce_kernel[(progs,)](
            tensor_c.view(torch.int64),
            partials,
            n,
            BLOCK=_FP64_BLOCK,
        )
        _fill_backward_fp64_finalize_kernel[(1,)](
            partials,
            out.view(torch.int64),
            progs * _FP64_BLOCK,
            NEGATE=negate,
        )
    return out


def _fill_backward_fused(
    grad_output,
    need_input_grad,
    need_value_grad,
    value_device=None,
    value_dtype=None,
    negate=False,
):
    if not need_input_grad and not need_value_grad:
        return None, None
    if need_input_grad and not need_value_grad:
        return _zero_like_tle(grad_output), None

    n = grad_output.numel()
    out_val_dtype = (
        value_dtype
        if (value_dtype is not None and _is_differentiable_dtype(value_dtype))
        else grad_output.dtype
    )
    target_device = value_device if value_device is not None else grad_output.device

    if n == 0:
        grad_inp = (
            torch.empty(
                grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
            )
            if need_input_grad
            else None
        )
        grad_val = torch.zeros((), dtype=out_val_dtype, device=target_device)
        return grad_inp, grad_val

    conj_grad = grad_output.is_conj()
    grad_raw = grad_output.conj() if conj_grad else grad_output
    grad_c = grad_raw if grad_raw.is_contiguous() else grad_raw.contiguous()

    # Complex backward: zero-fill grad_inp and sum real/imag channels independently.
    if grad_c.dtype.is_complex:
        grad_inp = _zero_like_tle(grad_c) if need_input_grad else None
        ri = torch.view_as_real(grad_c)
        real_c = ri[..., 0].contiguous()
        imag_c = ri[..., 1].contiguous()
        if grad_c.dtype == torch.complex64:
            _, sr = _fill_backward_fused(
                real_c,
                need_input_grad=False,
                need_value_grad=True,
                value_device=grad_c.device,
                value_dtype=torch.float32,
                negate=negate,
            )
            _, si = _fill_backward_fused(
                imag_c,
                need_input_grad=False,
                need_value_grad=True,
                value_device=grad_c.device,
                value_dtype=torch.float32,
                negate=(negate ^ conj_grad),
            )
            grad_val = torch.view_as_complex(
                torch.cat([sr.reshape(1), si.reshape(1)])
            ).reshape(())
        else:
            sr = _sum_fp64_exact(real_c, negate=negate)
            si = _sum_fp64_exact(imag_c, negate=(negate ^ conj_grad))
            grad_val = torch.view_as_complex(
                torch.cat([sr.reshape(1), si.reshape(1)])
            ).reshape(())
        if grad_val.dtype != out_val_dtype:
            grad_val = grad_val.to(out_val_dtype)
        if grad_val.device != target_device:
            grad_val = grad_val.to(target_device)
        return grad_inp, grad_val

    # Float64 backward: bit-exact IEEE-754 binary64 reduction + int64 zero-fill.
    if grad_c.dtype == torch.float64:
        grad_inp = _zero_like_tle(grad_c) if need_input_grad else None
        grad_val = _sum_fp64_exact(grad_c, negate=negate)
        if grad_val.dtype != out_val_dtype:
            grad_val = grad_val.to(out_val_dtype)
        if grad_val.device != target_device:
            grad_val = grad_val.to(target_device)
        return grad_inp, grad_val

    # Fast fused TLE path for float16 / bfloat16 / float32.
    grad_inp = (
        torch.empty(grad_c.shape, dtype=grad_c.dtype, device=grad_c.device)
        if need_input_grad
        else grad_c
    )
    kernel_val_dtype = (
        torch.float32
        if (out_val_dtype == torch.float64 or out_val_dtype.is_complex)
        else out_val_dtype
    )
    grad_val = torch.empty((), dtype=kernel_val_dtype, device=grad_c.device)

    block = _backward_block(n)
    num_full = n // block
    has_tail = (n % block) != 0

    with torch_device_fn.device(grad_c.device):
        if n <= _SINGLE_CORE_MAX_ELEMS or num_full <= 1:
            _fill_backward_fused_tle_kernel[(1,)](
                grad_c,
                grad_inp,
                grad_val,
                n,
                num_full,
                BLOCK=block,
                WRITE_ZERO=need_input_grad,
                DIRECT_OUT=True,
                HAS_TAIL=has_tail,
                NEGATE=negate,
            )
        else:
            cores = _vector_core_num(_device_index(grad_c))
            progs = min(num_full, cores)
            partials = torch.empty((progs,), dtype=torch.float32, device=grad_c.device)
            _fill_backward_fused_tle_kernel[(progs,)](
                grad_c,
                grad_inp,
                partials,
                n,
                num_full,
                BLOCK=block,
                WRITE_ZERO=need_input_grad,
                DIRECT_OUT=False,
                HAS_TAIL=has_tail,
            )
            fin_block = triton.next_power_of_2(max(cores, 64))
            _fill_backward_finalize_kernel[(1,)](
                partials,
                grad_val,
                progs,
                BLOCK=fin_block,
                NEGATE=negate,
            )

    if grad_val.dtype != out_val_dtype:
        grad_val = grad_val.to(out_val_dtype)
    if grad_val.device != target_device:
        grad_val = grad_val.to(target_device)
    return (grad_inp if need_input_grad else None), grad_val


def _fill_scalar_raw(input, value):
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    return _launch_fill_contiguous(out, value)


def _fill_tensor_raw(input, value):
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    return _launch_fill_contiguous(out, value)


def _fill_scalar_inplace_raw(self, value):
    if not self.is_contiguous():
        return _launch_fill_strided(self, value)
    return _launch_fill_contiguous(self, value)


def _fill_tensor_inplace_raw(self, value):
    if not self.is_contiguous():
        return _launch_fill_strided(self, value)
    return _launch_fill_contiguous(self, value)


class _AscendGradSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, value_dtype):
        ctx.shape = grad_output.shape
        ctx.dtype = grad_output.dtype
        ctx.device = grad_output.device
        _, grad_val = _fill_backward_fused(
            grad_output,
            need_input_grad=False,
            need_value_grad=True,
            value_device=grad_output.device,
            value_dtype=value_dtype,
        )
        return grad_val

    @staticmethod
    def backward(ctx, grad_output):
        empty = torch.empty(ctx.shape, dtype=ctx.dtype, device=ctx.device)
        return _AscendFillTensor.apply(empty, grad_output), None


def _tensor_backward(ctx, grad_output):
    need_inp, need_val = ctx.needs_input_grad
    if torch.is_grad_enabled() and need_val:
        grad_inp = _zero_like_tle(grad_output) if need_inp else None
        grad_val = _AscendGradSum.apply(grad_output, ctx.value_dtype)
        if grad_val.device != ctx.value_device:
            grad_val = grad_val.to(ctx.value_device)
        return grad_inp, grad_val
    return _fill_backward_fused(
        grad_output,
        need_input_grad=need_inp,
        need_value_grad=need_val,
        value_device=ctx.value_device,
        value_dtype=ctx.value_dtype,
    )


class _AscendFillScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        return _fill_scalar_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        return _zero_like_tle(grad_output), None


class _AscendFillTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        return _fill_tensor_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return _tensor_backward(ctx, grad_output)


class _AscendFillScalarInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        _check_inplace_autograd(input)
        ctx.mark_dirty(input)
        return _fill_scalar_inplace_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        return _zero_like_tle(grad_output), None


class _AscendFillTensorInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        _check_inplace_autograd(input)
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        ctx.mark_dirty(input)
        return _fill_tensor_inplace_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return _tensor_backward(ctx, grad_output)


def fill_tensor(input, value):
    """Fill a new tensor matching `input` with a 0-D tensor `value`."""
    logger.debug("GEMS_ASCEND FILL_TENSOR")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if (
        torch.is_grad_enabled()
        and _is_differentiable_dtype(input.dtype)
        and (input.requires_grad or value.requires_grad)
    ):
        return _AscendFillTensor.apply(input, value)
    return _fill_tensor_raw(input, value)


def fill_scalar(input, value):
    """Fill a new tensor matching `input` with a Python scalar `value`."""
    logger.debug("GEMS_ASCEND FILL_SCALAR")
    if (
        torch.is_grad_enabled()
        and _is_differentiable_dtype(input.dtype)
        and input.requires_grad
    ):
        return _AscendFillScalar.apply(input, value)
    return _fill_scalar_raw(input, value)


def fill_tensor_(self, value):
    """In-place fill `self` with a 0-D tensor `value`."""
    logger.debug("GEMS_ASCEND FILL_TENSOR_")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    _check_inplace_autograd(self)
    if (
        torch.is_grad_enabled()
        and _is_differentiable_dtype(self.dtype)
        and (self.requires_grad or value.requires_grad)
    ):
        return _AscendFillTensorInplace.apply(self, value)
    _fill_tensor_inplace_raw(self, value)
    torch.autograd.graph.increment_version(self)
    return self


def fill_scalar_(self, value):
    """In-place fill `self` with a Python scalar `value`."""
    logger.debug("GEMS_ASCEND FILL_SCALAR_")
    _check_inplace_autograd(self)
    if (
        torch.is_grad_enabled()
        and _is_differentiable_dtype(self.dtype)
        and self.requires_grad
    ):
        return _AscendFillScalarInplace.apply(self, value)
    _fill_scalar_inplace_raw(self, value)
    torch.autograd.graph.increment_version(self)
    return self
