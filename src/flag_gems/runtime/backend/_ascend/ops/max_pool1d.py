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

"""Ascend TLE/Triton implementation of ``max_pool1d`` (``aten::max_pool1d``).

Architecture
------------
Three unified dynamic kernels (zero static shape ``tl.constexpr``; all runtime
dimensions, strides, padding, and dilation are passed with
``do_not_specialize``; only power-of-2 UB capacities and small fixed pooling
window sizes ``K_STATIC in {2, 3}`` are compile-time constants):

1. ``_max_pool1d_row_pack_kernel`` (short/medium ``L_in <= 4096``):
   Packs multiple contiguous rows into a 1D UB buffer via ``tle.dsa.alloc`` +
   ``tle.dsa.pipeline(num_stages=2)`` + ``tle.dsa.copy`` so each input element
   is read from GM once. Row/column indices are computed once outside the
   persistent loop via exact float32 reciprocal multiplication + 1-step
   correction (eliminating Ascend scalar integer division), followed by UB
   ``tl.gather`` and IEEE-754 NaN-propagating comparison. Tail tiles are
   dispatched to the least-loaded vector cores in a separate loop (no valued
   ``scf.if`` returning UB tensors).
2. ``_max_pool1d_long_seq_kernel`` (long ``L_in > 4096`` with window span
   ``<= 4096``):
   Tiles along ``L_out`` across all vector cores; interior tiles stage the
   contiguous input window into UB once via ``tle.dsa.copy`` and evaluate
   pooling via UB ``tl.gather``; boundary tiles use a separate masked load
   loop.
3. ``_max_pool1d_general_kernel`` (extreme window span ``> 4096`` or ``fp64``):
   Persistent grid-stride fallback with ``int64`` global indexing and exact NaN
   propagation, free of 65535 grid limits.
"""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAX_UB_IN = 4096
_MAX_UB_OUT = 2048
_SMALL_UB_IN = 2048
_SMALL_UB_OUT = 1024
_VECTORCORE_CACHE: dict[int, int] = {}


def _num_vectorcore(device_index: int) -> int:
    cached = _VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    props = driver.active.utils.get_device_properties(device_index)
    nvec = int(
        props["num_vectorcore"]
        if isinstance(props, dict)
        else getattr(props, "num_vectorcore")
    )
    if nvec <= 0:
        raise RuntimeError(f"Invalid num_vectorcore={nvec} for device {device_index}")
    _VECTORCORE_CACHE[device_index] = nvec
    return nvec


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def _parse_1d_param(param, name: str, default=None) -> int:
    if param is None or (isinstance(param, (list, tuple)) and len(param) == 0):
        return default
    if isinstance(param, int):
        return param
    if isinstance(param, (list, tuple)) and len(param) == 1:
        return int(param[0])
    raise ValueError(f"Invalid {name}: {param}")


def _max_pool1d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    return output_size


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "inv_out_l",
        "rows_per_tile",
        "n_tiles",
        "full_tiles",
        "k_size",
        "stride",
        "padding",
        "dilation",
    ]
)
def _max_pool1d_row_pack_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    inv_out_l,
    rows_per_tile,
    n_tiles,
    full_tiles,
    k_size,
    stride,
    padding,
    dilation,
    IN_CAP: tl.constexpr,
    OUT_CAP: tl.constexpr,
    K_STATIC: tl.constexpr,
    IS_BF16: tl.constexpr,
    FULL_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_offs = tl.arange(0, OUT_CAP)
    tile_out_elems = rows_per_tile * out_l
    out_valid = out_offs < tile_out_elems

    # Division-free exact vector integer div/mod for out_offs < 2^20, out_l >= 1.
    r_est = (out_offs.to(tl.float32) * inv_out_l).to(tl.int32)
    rem_est = out_offs - r_est * out_l
    r = r_est + tl.where(rem_est >= out_l, 1, 0) - tl.where(rem_est < 0, 1, 0)
    ol = out_offs - r * out_l

    in_base_ub = r * in_l
    start = ol * stride - padding

    if K_STATIC == 3:
        p0 = start
        p1 = start + dilation
        p2 = start + 2 * dilation
        v0 = (p0 >= 0) & (p0 < in_l)
        v1 = (p1 >= 0) & (p1 < in_l)
        v2 = (p2 >= 0) & (p2 < in_l)
        if FULL_OUT:
            i0 = tl.where(v0, in_base_ub + p0, 0)
            i1 = tl.where(v1, in_base_ub + p1, 0)
            i2 = tl.where(v2, in_base_ub + p2, 0)
        else:
            i0 = tl.where(v0 & out_valid, in_base_ub + p0, 0)
            i1 = tl.where(v1 & out_valid, in_base_ub + p1, 0)
            i2 = tl.where(v2 & out_valid, in_base_ub + p2, 0)
    elif K_STATIC == 2:
        p0 = start
        p1 = start + dilation
        v0 = (p0 >= 0) & (p0 < in_l)
        v1 = (p1 >= 0) & (p1 < in_l)
        if FULL_OUT:
            i0 = tl.where(v0, in_base_ub + p0, 0)
            i1 = tl.where(v1, in_base_ub + p1, 0)
        else:
            i0 = tl.where(v0 & out_valid, in_base_ub + p0, 0)
            i1 = tl.where(v1 & out_valid, in_base_ub + p1, 0)

    in_offs_cap = tl.arange(0, IN_CAP)
    acc_ty = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty
    in_ub = tle.dsa.alloc(
        [IN_CAP], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    if FULL_OUT:
        out_ub = tle.dsa.alloc(
            [OUT_CAP], dtype=out_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
        )

    # 1. Full tiles: unmasked contiguous TLE DMA + double-buffered pipeline.
    n_full_it = (full_tiles - pid + nprog - 1) // nprog
    for it in tle.dsa.pipeline(0, n_full_it, 1, num_stages=2):
        tile_id = pid + it * nprog
        row0 = tile_id * rows_per_tile
        gm_in_base = row0.to(tl.int64) * in_l
        tle.dsa.copy(in_ptr + gm_in_base + in_offs_cap, in_ub, [IN_CAP])
        x_raw = tle.dsa.to_tensor(in_ub, writable=False)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        if K_STATIC == 3:
            g0 = tl.gather(x_g, i0, 0)
            g1 = tl.gather(x_g, i1, 0)
            g2 = tl.gather(x_g, i2, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x2 = g2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1, x2 = g0, g1, g2
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            x2 = tl.where(v2, x2, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
            acc = tl.where((x2 > acc) | (x2 != x2), x2, acc)
        elif K_STATIC == 2:
            g0 = tl.gather(x_g, i0, 0)
            g1 = tl.gather(x_g, i1, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1 = g0, g1
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
        else:
            acc = tl.full((OUT_CAP,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = (pos >= 0) & (pos < in_l)
                safe_idx = tl.where(valid & out_valid, in_base_ub + pos, 0)
                v_g = tl.gather(x_g, safe_idx, 0)
                v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
                v_m = tl.where(valid, v, float("-inf"))
                acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        if FULL_OUT:
            ob = tle.dsa.to_buffer(out_val, bind_buffer=out_ub)
            tle.dsa.copy(ob, out_ptr + gm_out_base + out_offs, [OUT_CAP])
        else:
            tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_valid)

    # 2. Tail tiles: assigned to least-loaded cores first, separate from pipeline.
    pid_rem = full_tiles % nprog
    tail_slot = (pid - pid_rem + nprog) % nprog
    for tile_id in range(full_tiles + tail_slot, n_tiles, nprog):
        row0 = tile_id * rows_per_tile
        rem_rows = tl.minimum(rows_per_tile, nc - row0)
        rem_in = rem_rows * in_l
        rem_out = rem_rows * out_l
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(
            in_ptr + gm_in_base + in_offs_cap, mask=in_offs_cap < rem_in, other=0
        )
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        t_out_valid = out_offs < rem_out
        if K_STATIC == 3:
            ti0 = tl.where(v0 & t_out_valid, in_base_ub + p0, 0)
            ti1 = tl.where(v1 & t_out_valid, in_base_ub + p1, 0)
            ti2 = tl.where(v2 & t_out_valid, in_base_ub + p2, 0)
            g0 = tl.gather(x_g, ti0, 0)
            g1 = tl.gather(x_g, ti1, 0)
            g2 = tl.gather(x_g, ti2, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x2 = g2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1, x2 = g0, g1, g2
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            x2 = tl.where(v2, x2, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
            acc = tl.where((x2 > acc) | (x2 != x2), x2, acc)
        elif K_STATIC == 2:
            ti0 = tl.where(v0 & t_out_valid, in_base_ub + p0, 0)
            ti1 = tl.where(v1 & t_out_valid, in_base_ub + p1, 0)
            g0 = tl.gather(x_g, ti0, 0)
            g1 = tl.gather(x_g, ti1, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1 = g0, g1
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
        else:
            acc = tl.full((OUT_CAP,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = (pos >= 0) & (pos < in_l)
                safe_idx = tl.where(valid & t_out_valid, in_base_ub + pos, 0)
                v_g = tl.gather(x_g, safe_idx, 0)
                v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
                v_m = tl.where(valid, v, float("-inf"))
                acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=t_out_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "k_size",
        "stride",
        "padding",
        "dilation",
        "ol_tiles",
        "full_ol_start",
        "full_ol_count",
        "total_full_tiles",
        "total_edge_tiles",
    ]
)
def _max_pool1d_long_seq_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    k_size,
    stride,
    padding,
    dilation,
    ol_tiles,
    full_ol_start,
    full_ol_count,
    total_full_tiles,
    total_edge_tiles,
    IN_CAP: tl.constexpr,
    OUT_TILE: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    in_offs = tl.arange(0, IN_CAP)
    out_offs = tl.arange(0, OUT_TILE)
    rel_base = out_offs * stride
    acc_ty = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty

    in_ub = tle.dsa.alloc(
        [IN_CAP], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    out_ub = tle.dsa.alloc(
        [OUT_TILE], dtype=out_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )

    # 1. Interior tiles: input slice [in_lo, in_lo + IN_CAP) strictly in [0, in_l)
    #    and output slice [ol0, ol0 + OUT_TILE) strictly in [0, out_l).
    n_full_it = (total_full_tiles - pid + nprog - 1) // nprog
    for it in tle.dsa.pipeline(0, n_full_it, 1, num_stages=2):
        tid = pid + it * nprog
        row = tid // full_ol_count
        ol_idx = full_ol_start + (tid % full_ol_count)
        ol0 = ol_idx * OUT_TILE
        in_lo = ol0 * stride - padding

        gm_in_base = row.to(tl.int64) * in_l + in_lo
        tle.dsa.copy(in_ptr + gm_in_base + in_offs, in_ub, [IN_CAP])
        x_raw = tle.dsa.to_tensor(in_ub, writable=False)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        acc = tl.full((OUT_TILE,), float("-inf"), dtype=acc_ty)
        for k in range(0, k_size):
            rel = rel_base + k * dilation
            v_g = tl.gather(x_g, rel, 0)
            v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
            acc = tl.where((v > acc) | (v != v), v, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row.to(tl.int64) * out_l + ol0
        ob = tle.dsa.to_buffer(out_val, bind_buffer=out_ub)
        tle.dsa.copy(ob, out_ptr + gm_out_base + out_offs, [OUT_TILE])

    # 2. Edge tiles (left/right padding or partial tail): separate masked load path.
    edge_per_row = ol_tiles - full_ol_count
    pid_rem = total_full_tiles % nprog
    edge_slot = (pid - pid_rem + nprog) % nprog
    for tid in range(edge_slot, total_edge_tiles, nprog):
        row = tid // edge_per_row
        e_idx = tid % edge_per_row
        ol_idx = tl.where(e_idx < full_ol_start, e_idx, e_idx + full_ol_count)
        ol0 = ol_idx * OUT_TILE
        in_lo_raw = ol0 * stride - padding
        in_lo = tl.maximum(in_lo_raw, 0)
        in_rem = tl.maximum(in_l - in_lo, 0)

        gm_in_base = row.to(tl.int64) * in_l + in_lo
        x_raw = tl.load(in_ptr + gm_in_base + in_offs, mask=in_offs < in_rem, other=0)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        ol = ol0 + out_offs
        out_valid = ol < out_l
        start = ol * stride - padding
        acc = tl.full((OUT_TILE,), float("-inf"), dtype=acc_ty)
        for k in range(0, k_size):
            pos = start + k * dilation
            valid = (pos >= 0) & (pos < in_l)
            rel = tl.where(valid & out_valid, pos - in_lo, 0)
            v_g = tl.gather(x_g, rel, 0)
            v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
            v_m = tl.where(valid, v, float("-inf"))
            acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row.to(tl.int64) * out_l + ol0
        tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "in_l",
        "out_l",
        "total",
        "k_size",
        "stride",
        "padding",
        "dilation",
    ]
)
def _max_pool1d_general_kernel(
    in_ptr,
    out_ptr,
    in_l,
    out_l,
    total,
    k_size,
    stride,
    padding,
    dilation,
    BLOCK: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_blocks = (total + BLOCK - 1) // BLOCK
    offs = tl.arange(0, BLOCK)
    acc_ty = (
        tl.int64 if IS_FP64 else (tl.float32 if IS_BF16 else in_ptr.dtype.element_ty)
    )

    for bid in range(pid, n_blocks, nprog):
        out_idx = bid.to(tl.int64) * BLOCK + offs
        out_mask = out_idx < total
        nc_idx = out_idx // out_l
        ol_idx = out_idx % out_l
        in_base = nc_idx * in_l
        start = ol_idx * stride - padding

        if IS_FP64:
            # Order-preserving IEEE-754 f64 <-> signed int64 bijection:
            # avoids f64 vector ops unsupported by Ascend hivm.hir.vbrc.
            neg_inf_bits = -4503599627370496  # 0xFFF0000000000000 (-inf)
            neg_inf_key = -9218868437227405313  # key(-inf) = 0x800FFFFFFFFFFFFF
            exp_inf_mask = 9218868437227405312  # 0x7FF0000000000000
            abs_mask = 9223372036854775807  # 0x7FFFFFFFFFFFFFFF
            acc_bits = tl.full((BLOCK,), neg_inf_bits, dtype=tl.int64)
            acc_key = tl.full((BLOCK,), neg_inf_key, dtype=tl.int64)
            acc_nan = tl.full((BLOCK,), False, dtype=tl.int1)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = out_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.minimum(tl.maximum(pos, 0), in_l - 1)
                b = tl.load(
                    in_ptr + in_base + safe_pos, mask=out_mask, other=neg_inf_bits
                )
                b = tl.where(valid, b, neg_inf_bits)
                is_nan = (b & abs_mask) > exp_inf_mask
                key = b ^ ((b >> 63) & abs_mask)
                take = is_nan | ((~acc_nan) & (key > acc_key))
                acc_bits = tl.where(take, b, acc_bits)
                acc_key = tl.where(take, key, acc_key)
                acc_nan = acc_nan | is_nan
            tl.store(out_ptr + out_idx, acc_bits, mask=out_mask)
        else:
            acc = tl.full((BLOCK,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = out_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.minimum(tl.maximum(pos, 0), in_l - 1)
                val = tl.load(in_ptr + in_base + safe_pos, mask=out_mask, other=0)
                val = val.to(acc_ty)
                val_m = tl.where(valid, val, float("-inf"))
                acc = tl.where((val_m > acc) | (val_m != val_m), val_m, acc)

            tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def max_pool1d(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Apply 1D max pooling on Ascend NPU using dynamic TLE/Triton kernels."""
    logger.debug("GEMS_ASCEND MAX_POOL1D")

    if input.ndim not in (2, 3):
        raise ValueError(f"max_pool1d expects 2D or 3D input, got {input.ndim}D")

    kernel_w = _parse_1d_param(kernel_size, "kernel_size")
    stride_w = _parse_1d_param(stride, "stride", default=kernel_w)
    padding_w = _parse_1d_param(padding, "padding", default=0)
    dilation_w = _parse_1d_param(dilation, "dilation", default=1)

    if kernel_w <= 0:
        raise ValueError(
            f"kernel_size must be positive, but got kernel_size={kernel_w}"
        )
    if stride_w <= 0:
        raise ValueError(f"stride must be positive, but got stride={stride_w}")
    if dilation_w <= 0:
        raise ValueError(f"dilation must be positive, but got dilation={dilation_w}")
    if padding_w < 0:
        raise ValueError(f"padding must be non-negative, but got padding={padding_w}")
    effective_kernel = (kernel_w - 1) * dilation_w + 1
    max_padding = effective_kernel // 2
    if padding_w > max_padding:
        raise ValueError(
            "padding should be at most half of effective kernel size, "
            f"but got padding={padding_w} and effective kernel size={effective_kernel}"
        )

    unbatched = input.ndim == 2
    x = input.unsqueeze(0) if unbatched else input
    x = x.contiguous()
    in_n, in_c, in_l = x.shape

    out_l = _max_pool1d_output_size(
        in_l, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
    )
    output = torch.empty((in_n, in_c, out_l), device=x.device, dtype=x.dtype)

    if output.numel() == 0:
        return output.squeeze(0) if unbatched else output

    nc = in_n * in_c
    total_in = nc * in_l
    total_out = nc * out_l
    nvec = _num_vectorcore(x.device.index or 0)
    is_bf16 = x.dtype == torch.bfloat16
    is_fp64 = x.dtype == torch.float64

    # Continuous UB tier: smaller 2K/1K cap when total input fits within ~2 small waves
    # per core to keep per-program index setup light; 4K/2K cap otherwise for DMA
    # amortization while staying strictly within 192 KB UB across all dtypes and shapes.
    small_tier = total_in <= nvec * _SMALL_UB_IN * 2
    ub_in_budget = _SMALL_UB_IN if small_tier else _MAX_UB_IN
    ub_out_budget = _SMALL_UB_OUT if small_tier else _MAX_UB_OUT

    with torch_device_fn.device(x.device):
        if not is_fp64 and in_l <= _MAX_UB_IN and out_l <= _MAX_UB_OUT:
            max_in = min(_MAX_UB_IN, max(ub_in_budget, _next_pow2(in_l)))
            max_out = min(_MAX_UB_OUT, max(ub_out_budget, _next_pow2(out_l)))
            target_rows = max(1, (nc + nvec - 1) // nvec)
            rows_per_tile = min(
                target_rows, max(1, max_in // in_l), max(1, max_out // out_l)
            )
            in_cap = min(max_in, max(64, _next_pow2(rows_per_tile * in_l)))
            out_cap = min(max_out, max(64, _next_pow2(rows_per_tile * out_l)))
            rows_per_tile = min(rows_per_tile, in_cap // in_l, out_cap // out_l)

            n_tiles = (nc + rows_per_tile - 1) // rows_per_tile
            if total_in >= in_cap:
                max_full_row0 = (total_in - in_cap) // in_l
                full_tiles = min(
                    nc // rows_per_tile, max_full_row0 // rows_per_tile + 1
                )
            else:
                full_tiles = 0
            grid = (min(n_tiles, nvec),)
            k_static = kernel_w if kernel_w in (2, 3) else 0
            full_out = (rows_per_tile * out_l) == out_cap

            _max_pool1d_row_pack_kernel[grid](
                x,
                output,
                nc,
                in_l,
                out_l,
                float(1.0 / out_l),
                rows_per_tile,
                n_tiles,
                full_tiles,
                kernel_w,
                stride_w,
                padding_w,
                dilation_w,
                IN_CAP=in_cap,
                OUT_CAP=out_cap,
                K_STATIC=k_static,
                IS_BF16=is_bf16,
                FULL_OUT=full_out,
            )
        else:
            # Try long-sequence UB-staged tiling when a tile's input span fits in UB.
            eff_k = (kernel_w - 1) * dilation_w + 1
            chosen_out_tile = 0
            chosen_in_cap = 0
            if not is_fp64:
                for cand_out in (512, 256, 128, 64):
                    span = (cand_out - 1) * stride_w + eff_k
                    if span <= _MAX_UB_IN:
                        chosen_out_tile = cand_out
                        chosen_in_cap = max(64, _next_pow2(span))
                        break

            if chosen_out_tile > 0:
                ol_tiles = (out_l + chosen_out_tile - 1) // chosen_out_tile
                # Interior ol_idx satisfy:
                #   ol0 * stride - padding >= 0
                #   ol0 * stride - padding + IN_CAP <= in_l
                #   ol0 + OUT_TILE <= out_l
                full_ol_start = (padding_w + stride_w * chosen_out_tile - 1) // (
                    stride_w * chosen_out_tile
                )
                max_ol0_by_in = (in_l + padding_w - chosen_in_cap) // stride_w
                max_ol0_by_out = out_l - chosen_out_tile
                max_ol0 = min(max_ol0_by_in, max_ol0_by_out)
                if max_ol0 >= 0:
                    full_ol_end = min(ol_tiles, max_ol0 // chosen_out_tile + 1)
                else:
                    full_ol_end = 0
                full_ol_start = min(full_ol_start, ol_tiles)
                full_ol_count = max(0, full_ol_end - full_ol_start)
                total_full_tiles = nc * full_ol_count
                total_edge_tiles = nc * (ol_tiles - full_ol_count)
                grid = (min(nc * ol_tiles, nvec),)

                _max_pool1d_long_seq_kernel[grid](
                    x,
                    output,
                    nc,
                    in_l,
                    out_l,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    ol_tiles,
                    full_ol_start,
                    full_ol_count,
                    total_full_tiles,
                    total_edge_tiles,
                    IN_CAP=chosen_in_cap,
                    OUT_TILE=chosen_out_tile,
                    IS_BF16=is_bf16,
                )
            else:
                block = 256 if is_fp64 else 512
                n_blocks = (total_out + block - 1) // block
                grid = (min(n_blocks, nvec),)
                in_arg = x.view(torch.int64) if is_fp64 else x
                out_arg = output.view(torch.int64) if is_fp64 else output
                _max_pool1d_general_kernel[grid](
                    in_arg,
                    out_arg,
                    in_l,
                    out_l,
                    total_out,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    BLOCK=block,
                    IS_BF16=is_bf16,
                    IS_FP64=is_fp64,
                )

    if unbatched:
        output = output.squeeze(0)
    return output
