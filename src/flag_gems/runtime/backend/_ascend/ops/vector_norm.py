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
import operator

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM, get_vector_core_count
from flag_gems.utils import dim_compress, libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

try:
    _pow = tl.extra.ascend.libdevice.pow
except (AttributeError, ImportError):
    _pow = tl_extra_shim.pow

_ORD_L2 = tl.constexpr(0)
_ORD_L1 = tl.constexpr(1)
_ORD_INF = tl.constexpr(2)
_ORD_NEG_INF = tl.constexpr(3)
_ORD_L0 = tl.constexpr(4)
_ORD_NEG_1 = tl.constexpr(5)
_ORD_NEG_2 = tl.constexpr(6)
_ORD_GENERAL = tl.constexpr(7)

_FAST_BLOCK_N = 4096
_GENERAL_BLOCK_N = 2048
_FAST_TILE_ELEMS = 4096
_GENERAL_TILE_ELEMS = 2048
_SPLIT_N_THRESHOLD = 262144


def _classify_ord(ord_val):
    if ord_val == 2:
        return int(_ORD_L2.value), 2.0, 0.5
    if ord_val == 1:
        return int(_ORD_L1.value), 1.0, 1.0
    if ord_val == float("inf"):
        return int(_ORD_INF.value), float("inf"), 0.0
    if ord_val == float("-inf"):
        return int(_ORD_NEG_INF.value), float("-inf"), 0.0
    if ord_val == 0:
        return int(_ORD_L0.value), 0.0, 0.0
    if ord_val == -1:
        return int(_ORD_NEG_1.value), -1.0, -1.0
    if ord_val == -2:
        return int(_ORD_NEG_2.value), -2.0, -0.5
    ord_f = float(ord_val)
    return int(_ORD_GENERAL.value), ord_f, 1.0 / ord_f


def _select_block_n(n: int, cap: int) -> int:
    if n <= 64:
        return 64
    if n <= 256:
        return 256
    if n <= 1024:
        return 1024
    return cap


def _select_block_m(m: int, block_n: int, tile_elem_cap: int, num_cores: int) -> int:
    max_bm = min(64, max(1, tile_elem_cap // block_n))
    if max_bm >= 64 and m >= num_cores * 64:
        return 64
    if max_bm >= 16 and m >= num_cores * 16:
        return 16
    if max_bm >= 4 and m >= num_cores * 4:
        return 4
    return 1


@triton.jit
def _load_masked_f32(ptr, mask, ORD_KIND: tl.constexpr):
    if ORD_KIND == _ORD_NEG_INF:
        return tl.load(ptr, mask=mask, other=float("inf")).to(tl.float32)
    if (ORD_KIND == _ORD_NEG_1 or ORD_KIND == _ORD_NEG_2) or ORD_KIND == _ORD_GENERAL:
        # Load masked lanes as 1.0 so negative powers / reciprocals never
        # evaluate 1/0 or pow(0, negative) speculatively across SIMD lanes.
        return tl.load(ptr, mask=mask, other=1.0).to(tl.float32)
    return tl.load(ptr, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _maximum_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _minimum_with_nan(a, b):
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _accum_step(acc, x, mask, ord_f, ORD_KIND: tl.constexpr):
    if ORD_KIND == _ORD_L2:
        return acc + x * x
    if ORD_KIND == _ORD_L1:
        return acc + tl.abs(x)
    if ORD_KIND == _ORD_INF:
        return _maximum_with_nan(tl.abs(x), acc)
    if ORD_KIND == _ORD_NEG_INF:
        return _minimum_with_nan(tl.abs(x), acc)
    if ORD_KIND == _ORD_L0:
        return acc + (x != 0.0).to(tl.float32)
    if ORD_KIND == _ORD_NEG_1:
        return acc + tl.where(mask, 1.0 / tl.abs(x), 0.0)
    if ORD_KIND == _ORD_NEG_2:
        return acc + tl.where(mask, 1.0 / (x * x), 0.0)
    return acc + tl.where(mask, _pow(tl.abs(x), ord_f), 0.0)


@triton.jit
def _reduce_acc(acc, axis: tl.constexpr, ORD_KIND: tl.constexpr):
    if ORD_KIND == _ORD_INF:
        return tl.reduce(acc, axis, _maximum_with_nan)
    if ORD_KIND == _ORD_NEG_INF:
        return tl.reduce(acc, axis, _minimum_with_nan)
    return tl.sum(acc, axis=axis)


@triton.jit
def _finalize_val(val, inv_ord_f, ORD_KIND: tl.constexpr):
    if ORD_KIND == _ORD_L2:
        return tl.sqrt(val)
    if ORD_KIND == _ORD_NEG_1:
        return 1.0 / val
    if ORD_KIND == _ORD_NEG_2:
        return tl.rsqrt(val)
    if ORD_KIND == _ORD_GENERAL:
        return _pow(val, inv_ord_f)
    return val


@libentry()
@triton.jit(do_not_specialize=["M", "ord_f", "inv_ord_f"])
def _vector_norm_full_small_kernel(
    X,
    Out,
    M,
    ord_f,
    inv_ord_f,
    BLOCK_SIZE: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < M
    x = _load_masked_f32(X + offs, mask, ORD_KIND)
    if ORD_KIND == _ORD_NEG_INF:
        acc = tl.full((BLOCK_SIZE,), float("inf"), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc = _accum_step(acc, x, mask, ord_f, ORD_KIND)
    val = _reduce_acc(acc, 0, ORD_KIND)
    out = _finalize_val(val, inv_ord_f, ORD_KIND)
    tl.store(Out, out.to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["M", "ord_f", "num_programs"])
def _vector_norm_full_stage1_kernel(
    X,
    Mid,
    M,
    ord_f,
    num_programs,
    BLOCK_SUB: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    np_i64 = tl.cast(num_programs, tl.int64)
    m_i64 = tl.cast(M, tl.int64)
    total_tiles = tl.cdiv(m_i64, BLOCK_SUB)
    base_tiles = total_tiles // np_i64
    rem_tiles = total_tiles % np_i64
    tile_start = pid * base_tiles + tl.minimum(pid, rem_tiles)
    tile_count = base_tiles + tl.where(pid < rem_tiles, 1, 0)

    if ORD_KIND == _ORD_NEG_INF:
        acc = tl.full((BLOCK_SUB,), float("inf"), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_SUB,), dtype=tl.float32)

    sub_offs = tl.arange(0, BLOCK_SUB).to(tl.int64)
    for t in range(tile_start, tile_start + tile_count):
        offs = tl.cast(t, tl.int64) * BLOCK_SUB + sub_offs
        mask = offs < m_i64
        x = _load_masked_f32(X + offs, mask, ORD_KIND)
        acc = _accum_step(acc, x, mask, ord_f, ORD_KIND)

    val = _reduce_acc(acc, 0, ORD_KIND)
    tl.store(Mid + pid, val)


@libentry()
@triton.jit(do_not_specialize=["MID_SIZE", "inv_ord_f"])
def _vector_norm_full_stage2_kernel(
    Mid,
    Out,
    MID_SIZE,
    inv_ord_f,
    BLOCK_MID: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_MID)
    mask = offs < MID_SIZE
    if ORD_KIND == _ORD_NEG_INF:
        mid = tl.load(Mid + offs, mask=mask, other=float("inf")).to(tl.float32)
    else:
        mid = tl.load(Mid + offs, mask=mask, other=0.0).to(tl.float32)
    val = _reduce_acc(mid, 0, ORD_KIND)
    out = _finalize_val(val, inv_ord_f, ORD_KIND)
    tl.store(Out, out.to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["M", "N", "ord_f", "inv_ord_f", "num_programs"])
def _vector_norm_dim_1pass_kernel(
    X,
    Out,
    M,
    N,
    ord_f,
    inv_ord_f,
    num_programs,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    np_i64 = tl.cast(num_programs, tl.int64)
    m_i64 = tl.cast(M, tl.int64)
    n_i64 = tl.cast(N, tl.int64)
    num_row_tiles = tl.cdiv(m_i64, BLOCK_M)
    col_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    col_mask = col_offs < n_i64
    row_arange = tl.arange(0, BLOCK_M).to(tl.int64)

    for tile_idx in range(pid, num_row_tiles, np_i64):
        row_offs = tl.cast(tile_idx, tl.int64) * BLOCK_M + row_arange
        row_mask = row_offs < m_i64
        mask = row_mask[:, None] & col_mask[None, :]
        ptrs = X + row_offs[:, None] * n_i64 + col_offs[None, :]
        x = _load_masked_f32(ptrs, mask, ORD_KIND)
        if ORD_KIND == _ORD_NEG_INF:
            acc = tl.full((BLOCK_M, BLOCK_N), float("inf"), dtype=tl.float32)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc = _accum_step(acc, x, mask, ord_f, ORD_KIND)
        val = _reduce_acc(acc, 1, ORD_KIND)
        out = _finalize_val(val, inv_ord_f, ORD_KIND)
        tl.store(Out + row_offs, out.to(Out.dtype.element_ty), mask=row_mask)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "ord_f", "inv_ord_f", "num_programs"])
def _vector_norm_dim_tiled_kernel(
    X,
    Out,
    M,
    N,
    ord_f,
    inv_ord_f,
    num_programs,
    BLOCK_N: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    np_i64 = tl.cast(num_programs, tl.int64)
    m_i64 = tl.cast(M, tl.int64)
    n_i64 = tl.cast(N, tl.int64)
    col_arange = tl.arange(0, BLOCK_N).to(tl.int64)

    for row_idx in range(pid, m_i64, np_i64):
        row_idx_i64 = tl.cast(row_idx, tl.int64)
        row_base = row_idx_i64 * n_i64
        if ORD_KIND == _ORD_NEG_INF:
            acc = tl.full((BLOCK_N,), float("inf"), dtype=tl.float32)
        else:
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for off in range(0, N, BLOCK_N):
            cols = tl.cast(off, tl.int64) + col_arange
            mask = cols < n_i64
            x = _load_masked_f32(X + row_base + cols, mask, ORD_KIND)
            acc = _accum_step(acc, x, mask, ord_f, ORD_KIND)

        val = _reduce_acc(acc, 0, ORD_KIND)
        out = _finalize_val(val, inv_ord_f, ORD_KIND)
        tl.store(Out + row_idx_i64, out.to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["N", "ord_f", "split_k"])
def _vector_norm_dim_splitn_stage1_kernel(
    X,
    Mid,
    N,
    ord_f,
    split_k,
    BLOCK_N: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    sk_i64 = tl.cast(split_k, tl.int64)
    row_idx = pid // sk_i64
    part_idx = pid % sk_i64
    n_i64 = tl.cast(N, tl.int64)

    total_tiles = tl.cdiv(n_i64, BLOCK_N)
    base_tiles = total_tiles // sk_i64
    rem_tiles = total_tiles % sk_i64
    tile_start = part_idx * base_tiles + tl.minimum(part_idx, rem_tiles)
    tile_count = base_tiles + tl.where(part_idx < rem_tiles, 1, 0)

    if ORD_KIND == _ORD_NEG_INF:
        acc = tl.full((BLOCK_N,), float("inf"), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    row_base = row_idx * n_i64
    col_arange = tl.arange(0, BLOCK_N).to(tl.int64)
    for t in range(tile_start, tile_start + tile_count):
        cols = tl.cast(t, tl.int64) * BLOCK_N + col_arange
        mask = cols < n_i64
        x = _load_masked_f32(X + row_base + cols, mask, ORD_KIND)
        acc = _accum_step(acc, x, mask, ord_f, ORD_KIND)

    val = _reduce_acc(acc, 0, ORD_KIND)
    tl.store(Mid + row_idx * sk_i64 + part_idx, val)


@libentry()
@triton.jit(do_not_specialize=["M", "inv_ord_f", "split_k"])
def _vector_norm_dim_splitn_stage2_kernel(
    Mid,
    Out,
    M,
    inv_ord_f,
    split_k,
    BLOCK_SPLIT: tl.constexpr,
    ORD_KIND: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    if pid >= tl.cast(M, tl.int64):
        return
    sk_i64 = tl.cast(split_k, tl.int64)
    offs = tl.arange(0, BLOCK_SPLIT)
    mask = offs < split_k
    if ORD_KIND == _ORD_NEG_INF:
        mid = tl.load(Mid + pid * sk_i64 + offs, mask=mask, other=float("inf")).to(
            tl.float32
        )
    else:
        mid = tl.load(Mid + pid * sk_i64 + offs, mask=mask, other=0.0).to(tl.float32)
    val = _reduce_acc(mid, 0, ORD_KIND)
    out = _finalize_val(val, inv_ord_f, ORD_KIND)
    tl.store(Out + pid, out.to(Out.dtype.element_ty))


def _normalize_dims(dim, ndim: int):
    if dim is None:
        return None
    if isinstance(dim, bool):
        raise TypeError("dim must be an int or sequence of ints, got bool")
    try:
        raw_dims = [operator.index(dim)]
    except TypeError:
        raw_dims = list(dim)
    if not raw_dims:
        return []
    low = -1 if ndim == 0 else -ndim
    high = 0 if ndim == 0 else ndim - 1
    norm_dims = []
    seen = set()
    for d in raw_dims:
        if isinstance(d, bool):
            raise TypeError("dim must be an int or sequence of ints, got bool")
        d = operator.index(d)
        if d < low or d > high:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[{low}, {high}], but got {d})"
            )
        wrapped = 0 if ndim == 0 else (d + ndim if d < 0 else d)
        if wrapped in seen:
            raise RuntimeError(
                f"dim {wrapped} appears multiple times in the list of dims"
            )
        seen.add(wrapped)
        norm_dims.append(wrapped)
    return norm_dims


def _validate_dtypes(in_dtype: torch.dtype, dtype):
    if dtype is None:
        out_dtype = in_dtype
    elif isinstance(dtype, str):
        out_dtype = getattr(torch, dtype, None)
    else:
        out_dtype = dtype
    if not isinstance(out_dtype, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype, got {type(out_dtype).__name__}")
    if not in_dtype.is_floating_point:
        raise NotImplementedError(
            "linalg.vector_norm: Expected a floating point tensor as input. "
            f"Got {in_dtype}"
        )
    if not out_dtype.is_floating_point:
        raise RuntimeError(
            f"linalg.vector_norm: dtype should be floating point, but got {out_dtype}"
        )
    if torch.promote_types(in_dtype, out_dtype) != out_dtype:
        raise RuntimeError(
            f"linalg.vector_norm: the dtype of the input ({in_dtype}) should be "
            f"convertible without narrowing to the specified dtype ({out_dtype})"
        )
    if in_dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise NotImplementedError(f"vector_norm not implemented for {in_dtype}")
    if out_dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise NotImplementedError(f"vector_norm not implemented for {out_dtype}")
    return out_dtype


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    logger.debug("GEMS_ASCEND VECTOR_NORM")
    dtype = _validate_dtypes(x.dtype, dtype)
    norm_dims = _normalize_dims(dim, x.ndim)

    ord_kind, ord_f, inv_ord_f = _classify_ord(ord)
    is_general = ord_kind == int(_ORD_GENERAL.value)
    block_n_cap = _GENERAL_BLOCK_N if is_general else _FAST_BLOCK_N
    tile_elem_cap = _GENERAL_TILE_ELEMS if is_general else _FAST_TILE_ELEMS

    full_reduce = (not norm_dims) or (x.ndim == 0) or (len(norm_dims) == x.ndim)
    if full_reduce:
        out_shape = [1] * x.ndim if keepdim else []
        M = 1
        N = x.numel()
    else:
        shape = list(x.shape)
        N = 1
        for d in norm_dims:
            N *= shape[d]
            shape[d] = 1
        out_shape = (
            shape
            if keepdim
            else [x.shape[i] for i in range(x.ndim) if i not in norm_dims]
        )
        M = math.prod(shape) if shape else 1

    if N == 0:
        if ord_kind in (int(_ORD_INF.value), int(_ORD_NEG_INF.value)) or ord_f < 0.0:
            raise RuntimeError(
                f"linalg.vector_norm cannot compute the {ord} norm on an empty "
                "reduction dimension because the operation does not have an identity"
            )
        return torch.zeros(out_shape, dtype=dtype, device=x.device)
    if M == 0:
        return torch.empty(out_shape, dtype=dtype, device=x.device)

    num_cores = get_vector_core_count(x.device, CORE_NUM)

    with torch_device_fn.device(x.device):
        if full_reduce:
            x = x.contiguous()
            out = torch.empty(out_shape, dtype=dtype, device=x.device)
            if N <= block_n_cap:
                block_size = 256 if N <= 256 else block_n_cap
                _vector_norm_full_small_kernel[(1,)](
                    x,
                    out,
                    N,
                    ord_f,
                    inv_ord_f,
                    BLOCK_SIZE=block_size,
                    ORD_KIND=ord_kind,
                )
            else:
                num_tiles = triton.cdiv(N, block_n_cap)
                num_programs = min(num_cores, num_tiles)
                mid = torch.empty((num_programs,), dtype=torch.float32, device=x.device)
                _vector_norm_full_stage1_kernel[(num_programs,)](
                    x,
                    mid,
                    N,
                    ord_f,
                    num_programs,
                    BLOCK_SUB=block_n_cap,
                    ORD_KIND=ord_kind,
                    multibuffer=True,
                )
                block_mid = max(64, triton.next_power_of_2(num_programs))
                _vector_norm_full_stage2_kernel[(1,)](
                    mid,
                    out,
                    num_programs,
                    inv_ord_f,
                    BLOCK_MID=block_mid,
                    ORD_KIND=ord_kind,
                )
        else:
            x = dim_compress(x, norm_dims)
            out = torch.empty(out_shape, dtype=dtype, device=x.device)
            if N <= block_n_cap:
                block_n = _select_block_n(N, block_n_cap)
                block_m = _select_block_m(M, block_n, tile_elem_cap, num_cores)
                num_row_tiles = triton.cdiv(M, block_m)
                num_programs = min(num_cores, num_row_tiles)
                _vector_norm_dim_1pass_kernel[(num_programs,)](
                    x,
                    out,
                    M,
                    N,
                    ord_f,
                    inv_ord_f,
                    num_programs,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    ORD_KIND=ord_kind,
                    multibuffer=True,
                )
            elif M < num_cores and N >= _SPLIT_N_THRESHOLD:
                num_n_tiles = triton.cdiv(N, block_n_cap)
                split_k = min(num_cores // M, num_n_tiles)
                if split_k >= 2:
                    mid = torch.empty(
                        (M, split_k), dtype=torch.float32, device=x.device
                    )
                    _vector_norm_dim_splitn_stage1_kernel[(M * split_k,)](
                        x,
                        mid,
                        N,
                        ord_f,
                        split_k,
                        BLOCK_N=block_n_cap,
                        ORD_KIND=ord_kind,
                        multibuffer=True,
                    )
                    block_split = max(64, triton.next_power_of_2(split_k))
                    _vector_norm_dim_splitn_stage2_kernel[(M,)](
                        mid,
                        out,
                        M,
                        inv_ord_f,
                        split_k,
                        BLOCK_SPLIT=block_split,
                        ORD_KIND=ord_kind,
                    )
                else:
                    num_programs = min(num_cores, M)
                    _vector_norm_dim_tiled_kernel[(num_programs,)](
                        x,
                        out,
                        M,
                        N,
                        ord_f,
                        inv_ord_f,
                        num_programs,
                        BLOCK_N=block_n_cap,
                        ORD_KIND=ord_kind,
                        multibuffer=True,
                    )
            else:
                num_programs = min(num_cores, M)
                _vector_norm_dim_tiled_kernel[(num_programs,)](
                    x,
                    out,
                    M,
                    N,
                    ord_f,
                    inv_ord_f,
                    num_programs,
                    BLOCK_N=block_n_cap,
                    ORD_KIND=ord_kind,
                    multibuffer=True,
                )

    return out
