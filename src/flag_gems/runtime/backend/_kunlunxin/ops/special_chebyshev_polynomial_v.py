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

logger = logging.getLogger(__name__)

_BLOCK_SMALL = 1024
_BLOCK_LARGE = 8192
_SMALL_THRESHOLD = 1 << 16
_MAX_GRID = 65535


def _pick_block(total):
    if total <= _SMALL_THRESHOLD:
        block = _BLOCK_SMALL
    else:
        block = _BLOCK_LARGE
    if triton.cdiv(total, block) > _MAX_GRID:
        block = triton.next_power_of_2(triton.cdiv(total, _MAX_GRID))
    return block


def _pick_check_block(total):
    if total <= (1 << 16):
        block = 1024
    elif total <= (1 << 20):
        block = 8192
    else:
        block = 16384
    if triton.cdiv(total, block) > _MAX_GRID:
        block = triton.next_power_of_2(triton.cdiv(total, _MAX_GRID))
    return block


@triton.jit
def _cheb_v_flat_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    flag_ptr,
    total,
    N_IS_FLOAT: tl.constexpr,
    CHECK_FLAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    xv = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    if N_IS_FLOAT:
        nf = tl.load(n_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        nf = tl.load(n_ptr + offs, mask=mask, other=0).to(tl.float32)
    bits = nf.to(tl.int32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    if CHECK_FLAG:
        bad = finite & (nf >= 10.0)
        tl.store(flag_ptr + pid, tl.max(bad.to(tl.int32), axis=0))
    clamped = tl.minimum(tl.maximum(nf, -1.0), 9.0)
    m = tl.where(finite, clamped.to(tl.int32), -1)

    two_x = xv + xv
    a = xv * 0.0 + 1.0  # V_0
    b = two_x - 1.0  # V_1
    for k in tl.static_range(2, 10):
        c = two_x * b - a
        adv = m >= k
        a = tl.where(adv, b, a)
        b = tl.where(adv, c, b)
    res = tl.where(m == 0, a, b)
    res = tl.where(m < 0, 0.0, res)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["degree"])
def _cheb_v_uniform_kernel(
    x_ptr,
    out_ptr,
    total,
    degree,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    xv = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    m = tl.zeros([BLOCK], dtype=tl.int32) + degree

    two_x = xv + xv
    a = xv * 0.0 + 1.0  # V_0
    b = two_x - 1.0  # V_1
    for k in tl.static_range(2, 10):
        c = two_x * b - a
        adv = m >= k
        a = tl.where(adv, b, a)
        b = tl.where(adv, c, b)
    res = tl.where(m == 0, a, b)
    res = tl.where(m < 0, 0.0, res)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cheb_v_check_flat_kernel(
    n_ptr,
    flag_ptr,
    total,
    N_IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    if N_IS_FLOAT:
        nf = tl.load(n_ptr + offs, mask=mask, other=-1.0).to(tl.float32)
    else:
        nf = tl.load(n_ptr + offs, mask=mask, other=-1).to(tl.float32)
    bits = nf.to(tl.int32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    bad = finite & (nf >= 10.0)
    tl.store(flag_ptr + pid, tl.max(bad.to(tl.int32), axis=0))


@triton.jit
def _cheb_v_check_gen_kernel(
    n_ptr,
    flag_ptr,
    meta_ptr,
    total,
    R: tl.constexpr,
    N_IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    no = tl.zeros([BLOCK], dtype=tl.int64)
    for d in tl.static_range(0, R):
        sz = tl.load(meta_ptr + d)
        ostr = tl.load(meta_ptr + R + d)
        c = (offs // ostr) % sz
        no += c * tl.load(meta_ptr + 2 * R + d)
    if N_IS_FLOAT:
        nf = tl.load(n_ptr + no, mask=mask, other=-1.0).to(tl.float32)
    else:
        nf = tl.load(n_ptr + no, mask=mask, other=-1).to(tl.float32)
    bits = nf.to(tl.int32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    bad = finite & (nf >= 10.0)
    tl.store(flag_ptr + pid, tl.max(bad.to(tl.int32), axis=0))


@triton.jit
def _cheb_v_var_gen_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    meta_ptr,
    total,
    R: tl.constexpr,
    N_IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    xo = tl.zeros([BLOCK], dtype=tl.int64)
    no = tl.zeros([BLOCK], dtype=tl.int64)
    for d in tl.static_range(0, R):
        sz = tl.load(meta_ptr + d)
        ostr = tl.load(meta_ptr + R + d)
        c = (offs // ostr) % sz
        xo += c * tl.load(meta_ptr + 2 * R + d)
        no += c * tl.load(meta_ptr + 3 * R + d)
    xv = tl.load(x_ptr + xo, mask=mask).to(tl.float32)
    if N_IS_FLOAT:
        nf = tl.load(n_ptr + no, mask=mask, other=0.0).to(tl.float32)
    else:
        nf = tl.load(n_ptr + no, mask=mask, other=0).to(tl.float32)
    bits = nf.to(tl.int32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    clamped = tl.minimum(tl.maximum(nf, -1.0), 9.0)
    m = tl.where(finite, clamped.to(tl.int32), -1)

    two_x = xv + xv
    a = xv * 0.0 + 1.0  # V_0
    b = two_x - 1.0  # V_1
    for k in tl.static_range(2, 10):
        c = two_x * b - a
        adv = m >= k
        a = tl.where(adv, b, a)
        b = tl.where(adv, c, b)
    res = tl.where(m == 0, a, b)
    res = tl.where(m < 0, 0.0, res)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["degree"])
def _cheb_v_uni_gen_kernel(
    x_ptr,
    out_ptr,
    meta_ptr,
    total,
    degree,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    xo = tl.zeros([BLOCK], dtype=tl.int64)
    for d in tl.static_range(0, R):
        sz = tl.load(meta_ptr + d)
        ostr = tl.load(meta_ptr + R + d)
        c = (offs // ostr) % sz
        xo += c * tl.load(meta_ptr + 2 * R + d)
    xv = tl.load(x_ptr + xo, mask=mask).to(tl.float32)
    m = tl.zeros([BLOCK], dtype=tl.int32) + degree

    two_x = xv + xv
    a = xv * 0.0 + 1.0  # V_0
    b = two_x - 1.0  # V_1
    for k in tl.static_range(2, 10):
        c = two_x * b - a
        adv = m >= k
        a = tl.where(adv, b, a)
        b = tl.where(adv, c, b)
    res = tl.where(m == 0, a, b)
    res = tl.where(m < 0, 0.0, res)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


def _eff_strides(shape, strides, out_shape):
    R = len(out_shape)
    pad = R - len(shape)
    res = []
    for j in range(R):
        if j < pad:
            res.append(0)
        else:
            dim = j - pad
            res.append(0 if shape[dim] == 1 else int(strides[dim]))
    return res


def _meta(out_shape, x_shape, x_strides, n_shape=None, n_strides=None):
    sz = [int(s) for s in out_shape]
    ostr = []
    p = 1
    for s in reversed(sz):
        ostr.append(p)
        p *= s
    ostr.reverse()
    data = sz + ostr + _eff_strides(x_shape, x_strides, out_shape)
    if n_shape is not None:
        data = data + _eff_strides(n_shape, n_strides, out_shape)
    return data


def _out_dtype(x_dtype, n_dtype):
    promoted = torch.promote_types(x_dtype, n_dtype)
    if promoted.is_floating_point or promoted.is_complex:
        return promoted
    return torch.get_default_dtype()


def _scalar_degree(value):
    if isinstance(value, bool):
        value = int(value)
    if not math.isfinite(value):
        return -1
    degree = math.trunc(value)
    if degree >= 10:
        raise NotImplementedError(
            "Kunlunxin special_chebyshev_polynomial_v supports degrees below 10"
        )
    if degree < -1:
        degree = -1
    return degree


def _check_x_dtype(x):
    if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(
            f"special_chebyshev_polynomial_v: unsupported dtype {x.dtype}, "
            "only float32 and float64 are supported"
        )
    if x.dtype.is_complex:
        raise TypeError(
            f"special_chebyshev_polynomial_v: unsupported dtype {x.dtype}, "
            "only float32 and float64 are supported"
        )


def _check_degree_tensor(n, n_total, n_is_float):
    if n_total == 0:
        return
    block = _pick_check_block(n_total)
    grid_n = triton.cdiv(n_total, block)
    flags = torch.empty(grid_n, dtype=torch.int32, device=n.device)
    if n.is_contiguous():
        _cheb_v_check_flat_kernel[(grid_n,)](
            n,
            flags,
            n_total,
            N_IS_FLOAT=n_is_float,
            BLOCK=block,
            num_warps=4,
        )
    else:
        meta = _meta(tuple(n.shape), tuple(n.shape), tuple(n.stride()))
        meta_t = torch.tensor(meta, dtype=torch.int64, device=n.device)
        _cheb_v_check_gen_kernel[(grid_n,)](
            n,
            flags,
            meta_t,
            n_total,
            R=len(n.shape),
            N_IS_FLOAT=n_is_float,
            BLOCK=block,
            num_warps=4,
        )
    if any(flags.tolist()):
        raise NotImplementedError(
            "Kunlunxin special_chebyshev_polynomial_v supports degrees below 10"
        )


def _launch_var(x, n, out, total, n_is_float):
    block = _pick_block(total)
    grid = (triton.cdiv(total, block),)
    if x.is_contiguous() and n.is_contiguous() and x.shape == n.shape:
        _cheb_v_flat_kernel[grid](
            x,
            n,
            out,
            out,
            total,
            N_IS_FLOAT=n_is_float,
            CHECK_FLAG=False,
            BLOCK=block,
            num_warps=4,
        )
    else:
        out_shape = out.shape
        meta = _meta(
            out_shape,
            tuple(x.shape),
            tuple(x.stride()),
            tuple(n.shape),
            tuple(n.stride()),
        )
        meta_t = torch.tensor(meta, dtype=torch.int64, device=out.device)
        _cheb_v_var_gen_kernel[grid](
            x,
            n,
            out,
            meta_t,
            total,
            R=len(out_shape),
            N_IS_FLOAT=n_is_float,
            BLOCK=block,
            num_warps=4,
        )


def _launch_uniform(x, out, total, degree):
    block = _pick_block(total)
    grid = (triton.cdiv(total, block),)
    if x.is_contiguous() and tuple(out.shape) == tuple(x.shape):
        _cheb_v_uniform_kernel[grid](x, out, total, degree, BLOCK=block, num_warps=4)
    else:
        out_shape = out.shape
        meta = _meta(out_shape, tuple(x.shape), tuple(x.stride()))
        meta_t = torch.tensor(meta, dtype=torch.int64, device=out.device)
        _cheb_v_uni_gen_kernel[grid](
            x,
            out,
            meta_t,
            total,
            degree,
            R=len(out_shape),
            BLOCK=block,
            num_warps=4,
        )


def special_chebyshev_polynomial_v(x, n):
    logger.debug("GEMS_KUNLUNXIN SPECIAL_CHEBYSHEV_POLYNOMIAL_V")
    _check_x_dtype(x)
    if isinstance(n, torch.Tensor):
        n_is_float = n.dtype.is_floating_point
        od = _out_dtype(x.dtype, n.dtype)
        if n.numel() == 1:
            degree = _scalar_degree(n.item())
            out_shape = torch.broadcast_shapes(x.shape, n.shape)
            out = torch.empty(out_shape, dtype=od, device=x.device)
            total = out.numel()
            if total:
                _launch_uniform(x, out, total, degree)
            return out
        if (
            x.is_contiguous()
            and n.is_contiguous()
            and x.shape == n.shape
            and n.numel() <= _SMALL_THRESHOLD
        ):
            out = torch.empty(x.shape, dtype=od, device=x.device)
            total = out.numel()
            if total:
                block = _pick_block(total)
                grid = (triton.cdiv(total, block),)
                flags = torch.empty(grid[0], dtype=torch.int32, device=x.device)
                _cheb_v_flat_kernel[grid](
                    x,
                    n,
                    out,
                    flags,
                    total,
                    N_IS_FLOAT=n_is_float,
                    CHECK_FLAG=True,
                    BLOCK=block,
                    num_warps=4,
                )
                if any(flags.tolist()):
                    raise NotImplementedError(
                        "Kunlunxin special_chebyshev_polynomial_v "
                        "supports degrees below 10"
                    )
            return out
        _check_degree_tensor(n, n.numel(), n_is_float)
        if x.shape == n.shape:
            out_shape = x.shape
        else:
            out_shape = torch.broadcast_shapes(x.shape, n.shape)
        out = torch.empty(out_shape, dtype=od, device=x.device)
        total = out.numel()
        if total:
            _launch_var(x, n, out, total, n_is_float)
        return out

    if isinstance(n, bool):
        n_dtype = torch.int64
    elif isinstance(n, int):
        n_dtype = torch.int64
    else:
        n_dtype = torch.float32
    od = _out_dtype(x.dtype, n_dtype)
    degree = _scalar_degree(n)
    out = torch.empty(x.shape, dtype=od, device=x.device)
    total = out.numel()
    if total:
        _launch_uniform(x, out, total, degree)
    return out
