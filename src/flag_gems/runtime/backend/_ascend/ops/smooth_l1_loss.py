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

"""Ascend TLE implementation of ``aten::smooth_l1_loss`` and ``smooth_l1_loss.out``.

Active dynamic kernel set (3 kernels, zero shape/stride constexpr):
  1. ``_smooth_l1_loss_contig_tle_kernel``: flat 1-D contiguous fast path for
     ``none``/``mean``/``sum`` reductions using ``tle.dsa`` explicit UB
     allocation, double-buffered ``tle.dsa.pipeline``, ``tle.dsa.hint``, and
     ``tle.dsa.copy`` DMA. For ``mean``/``sum`` with normal ``beta``, hoists
     ``0.5 / beta`` out of the tile loop via split linear/quadratic FP32
     accumulators (``acc_lin += d - q``, ``acc_sq += q * q`` where
     ``q = where(d < beta, d, beta)``).
  2. ``_smooth_l1_loss_finalize_kernel``: single-program reduction finalize
     kernel summing per-core FP32 partial sums and applying ``scale``.
  3. ``_smooth_l1_loss_strided_kernel``: zero-copy N-D broadcast path using
     scalar outer-row decoding and contiguous-inner burst DMA / scalar
     broadcast loads (zero vector gather).
"""

import logging
import math

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import device as flag_gems_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_DEVICE_TYPE = flag_gems_device.name
_NCORES = {}
_MAX_OUTER_RANK = 7
_STRIDED_BLOCK = 2048
_SPLIT_BETA_MIN = 1e-15
_SPLIT_BETA_MAX = 1e12


def _vector_cores(dev_obj):
    dev = dev_obj.index
    if dev is None:
        dev = torch.npu.current_device()
    n = _NCORES.get(dev)
    if n is None:
        n = 0
        try:
            n = int(torch.npu.get_device_properties(dev).vector_core_num or 0)
        except Exception:
            n = 0
        if n <= 0:
            try:
                props = triton.runtime.driver.active.utils.get_device_properties(dev)
                n = int(props.get("num_vectorcore", props.get("num_aicore", 0)) or 0)
            except Exception:
                n = 0
        if n <= 0:
            n = 20
        _NCORES[dev] = n
    return n


def _normalize_reduction(reduction):
    if isinstance(reduction, str):
        if reduction == "none":
            return 0
        if reduction == "mean":
            return 1
        if reduction == "sum":
            return 2
    elif isinstance(reduction, int) and reduction in (0, 1, 2):
        return reduction
    raise ValueError("reduction must be one of 'none', 'mean', or 'sum'")


def _collapse_broadcast(shape, x_strides, y_strides):
    """Collapse adjacent contiguous dimensions without materializing copies."""
    dims = []
    xs = []
    ys = []
    for d, s_x, s_y in zip(shape, x_strides, y_strides):
        if d == 1:
            continue
        if (
            dims
            and s_x == xs[-1] // d
            and (xs[-1] == 0 or xs[-1] == d * s_x)
            and s_y == ys[-1] // d
            and (ys[-1] == 0 or ys[-1] == d * s_y)
        ):
            dims[-1] *= d
            xs[-1] = s_x
            ys[-1] = s_y
        else:
            dims.append(d)
            xs.append(s_x)
            ys.append(s_y)
    if not dims:
        return [1], [0], [0]
    return dims, xs, ys


def _select_contig_block(n_elements, elem_bytes, ncores):
    """Select power-of-two UB tile capacity tier based on hardware UB & waves."""
    max_block = 2048 if elem_bytes >= 8 else 4096
    block = max_block
    while block > 1024 and n_elements < ncores * block:
        block //= 2
    return block


def _tensors_alias(a, b):
    """Conservative storage overlap check between two tensors on the same device."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


@libentry()
@triton.jit(do_not_specialize=["n", "beta", "inv_2beta", "half_beta", "scale"])
def _smooth_l1_loss_contig_tle_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n,
    beta,
    inv_2beta,
    half_beta,
    scale,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    SINGLE: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    USE_SPLIT: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n64 = n.to(tl.int64)
    lanes = tl.arange(0, BLOCK)

    nfull = n64 // BLOCK
    rem_el = n64 - nfull * BLOCK
    q_tiles = nfull // nprog
    r_tiles = nfull % nprog
    start_tile = pid * q_tiles + tl.minimum(pid, r_tiles)
    cnt = q_tiles + tl.where(pid < r_tiles, 1, 0)

    x_dt = x_ptr.dtype.element_ty
    y_dt = y_ptr.dtype.element_ty
    out_dt = out_ptr.dtype.element_ty

    x_ub = tle.dsa.alloc([BLOCK], dtype=x_dt, mem_addr_space=tle.dsa.ascend.UB)
    y_ub = tle.dsa.alloc([BLOCK], dtype=y_dt, mem_addr_space=tle.dsa.ascend.UB)

    if MODE == 0:
        for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
            base = (start_tile + i.to(tl.int64)) * BLOCK
            xp = (x_ptr + base) + lanes
            yp = (y_ptr + base) + lanes
            op = (out_ptr + base) + lanes
            with tle.dsa.hint(inter_no_alias=True):
                tle.dsa.copy(xp, x_ub, [BLOCK])
                tle.dsa.copy(yp, y_ub, [BLOCK])
            xf = tle.dsa.to_tensor(x_ub, writable=False).to(tl.float32)
            yf = tle.dsa.to_tensor(y_ub, writable=False).to(tl.float32)
            d = tl.abs(xf - yf)
            if BETA_ZERO:
                loss = d
            else:
                loss = tl.where(d < beta, d * (d * inv_2beta), d - half_beta)
            out_buf = tle.dsa.to_buffer(loss.to(out_dt), tle.dsa.ascend.UB)
            tle.dsa.copy(out_buf, op, [BLOCK])

        if HAS_TAIL:
            if (pid == 0) and (rem_el > 0):
                base = nfull * BLOCK
                mask = lanes < rem_el
                xf = tl.load((x_ptr + base) + lanes, mask=mask, other=0.0).to(
                    tl.float32
                )
                yf = tl.load((y_ptr + base) + lanes, mask=mask, other=0.0).to(
                    tl.float32
                )
                d = tl.abs(xf - yf)
                if BETA_ZERO:
                    loss = d
                else:
                    loss = tl.where(d < beta, d * (d * inv_2beta), d - half_beta)
                tl.store((out_ptr + base) + lanes, loss.to(out_dt), mask=mask)
    else:
        acc_lin = tl.zeros([BLOCK], dtype=tl.float32)
        if USE_SPLIT and (not BETA_ZERO):
            acc_sq = tl.zeros([BLOCK], dtype=tl.float32)
            for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
                base = (start_tile + i.to(tl.int64)) * BLOCK
                with tle.dsa.hint(inter_no_alias=True):
                    tle.dsa.copy((x_ptr + base) + lanes, x_ub, [BLOCK])
                    tle.dsa.copy((y_ptr + base) + lanes, y_ub, [BLOCK])
                xf = tle.dsa.to_tensor(x_ub, writable=False).to(tl.float32)
                yf = tle.dsa.to_tensor(y_ub, writable=False).to(tl.float32)
                d = tl.abs(xf - yf)
                q = tl.where(d < beta, d, beta)
                acc_lin += d - q
                acc_sq += q * q

            if HAS_TAIL:
                if (pid == 0) and (rem_el > 0):
                    base = nfull * BLOCK
                    mask = lanes < rem_el
                    xf = tl.load((x_ptr + base) + lanes, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    yf = tl.load((y_ptr + base) + lanes, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    d = tl.abs(xf - yf)
                    q = tl.where(d < beta, d, beta)
                    acc_lin += tl.where(mask, d - q, 0.0)
                    acc_sq += tl.where(mask, q * q, 0.0)

            total = tl.sum(acc_lin, axis=0) + tl.sum(acc_sq, axis=0) * inv_2beta
        else:
            for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
                base = (start_tile + i.to(tl.int64)) * BLOCK
                with tle.dsa.hint(inter_no_alias=True):
                    tle.dsa.copy((x_ptr + base) + lanes, x_ub, [BLOCK])
                    tle.dsa.copy((y_ptr + base) + lanes, y_ub, [BLOCK])
                xf = tle.dsa.to_tensor(x_ub, writable=False).to(tl.float32)
                yf = tle.dsa.to_tensor(y_ub, writable=False).to(tl.float32)
                d = tl.abs(xf - yf)
                if BETA_ZERO:
                    acc_lin += d
                else:
                    acc_lin += tl.where(d < beta, d * (d * inv_2beta), d - half_beta)

            if HAS_TAIL:
                if (pid == 0) and (rem_el > 0):
                    base = nfull * BLOCK
                    mask = lanes < rem_el
                    xf = tl.load((x_ptr + base) + lanes, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    yf = tl.load((y_ptr + base) + lanes, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    d = tl.abs(xf - yf)
                    if BETA_ZERO:
                        tail_loss = d
                    else:
                        tail_loss = tl.where(
                            d < beta, d * (d * inv_2beta), d - half_beta
                        )
                    acc_lin += tl.where(mask, tail_loss, 0.0)

            total = tl.sum(acc_lin, axis=0)

        if SINGLE:
            tl.store(out_ptr, (total * scale).to(out_dt))
        else:
            tl.store(out_ptr + pid, total)


@libentry()
@triton.jit(do_not_specialize=["mid_size", "scale"])
def _smooth_l1_loss_finalize_kernel(
    mid_ptr,
    out_ptr,
    mid_size,
    scale,
    BLOCK_MID: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_MID)
    mask = offs < mid_size
    vals = tl.load(mid_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(vals, axis=0) * scale
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit(
    do_not_specialize=[
        "outer_rows",
        "cols",
        "beta",
        "inv_2beta",
        "half_beta",
        "scale",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "xs0",
        "xs1",
        "xs2",
        "xs3",
        "xs4",
        "xs5",
        "xs6",
        "ys0",
        "ys1",
        "ys2",
        "ys3",
        "ys4",
        "ys5",
        "ys6",
    ]
)
def _smooth_l1_loss_strided_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    outer_rows,
    cols,
    beta,
    inv_2beta,
    half_beta,
    scale,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    ys0,
    ys1,
    ys2,
    ys3,
    ys4,
    ys5,
    ys6,
    OUTER_RANK: tl.constexpr,
    X_INNER_BCAST: tl.constexpr,
    Y_INNER_BCAST: tl.constexpr,
    MODE: tl.constexpr,
    SINGLE: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    rows64 = outer_rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    out_dt = out_ptr.dtype.element_ty

    col_tiles = (cols64 + BLOCK - 1) // BLOCK
    ntiles = rows64 * col_tiles
    q_tiles = ntiles // nprog
    r_tiles = ntiles % nprog
    start_tile = pid * q_tiles + tl.minimum(pid, r_tiles)
    cnt = q_tiles + tl.where(pid < r_tiles, 1, 0)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, cnt):
        tid = start_tile + i.to(tl.int64)
        row = tid // col_tiles
        ct = tid - row * col_tiles
        c_base = ct * BLOCK
        col_offs = c_base + lanes
        mask = col_offs < cols64

        rem = row
        x_base = tl.zeros((), dtype=tl.int64)
        y_base = tl.zeros((), dtype=tl.int64)
        if OUTER_RANK >= 1:
            c = rem % p6
            rem = rem // p6
            x_base += c * xs6
            y_base += c * ys6
        if OUTER_RANK >= 2:
            c = rem % p5
            rem = rem // p5
            x_base += c * xs5
            y_base += c * ys5
        if OUTER_RANK >= 3:
            c = rem % p4
            rem = rem // p4
            x_base += c * xs4
            y_base += c * ys4
        if OUTER_RANK >= 4:
            c = rem % p3
            rem = rem // p3
            x_base += c * xs3
            y_base += c * ys3
        if OUTER_RANK >= 5:
            c = rem % p2
            rem = rem // p2
            x_base += c * xs2
            y_base += c * ys2
        if OUTER_RANK >= 6:
            c = rem % p1
            rem = rem // p1
            x_base += c * xs1
            y_base += c * ys1
        if OUTER_RANK >= 7:
            x_base += rem * xs0
            y_base += rem * ys0

        if X_INNER_BCAST:
            xf = tl.load(x_ptr + x_base).to(tl.float32)
        else:
            xf = tl.load((x_ptr + x_base) + col_offs, mask=mask, other=0.0).to(
                tl.float32
            )
        if Y_INNER_BCAST:
            yf = tl.load(y_ptr + y_base).to(tl.float32)
        else:
            yf = tl.load((y_ptr + y_base) + col_offs, mask=mask, other=0.0).to(
                tl.float32
            )

        d = tl.abs(xf - yf)
        if BETA_ZERO:
            loss = d
        else:
            loss = tl.where(d < beta, d * (d * inv_2beta), d - half_beta)

        if MODE == 0:
            tl.store((out_ptr + row * cols64) + col_offs, loss.to(out_dt), mask=mask)
        else:
            acc += tl.where(mask, loss, 0.0)

    if MODE != 0:
        total = tl.sum(acc, axis=0)
        if SINGLE:
            tl.store(out_ptr, (total * scale).to(out_dt))
        else:
            tl.store(out_ptr + pid, total)


def _check_inputs(input, target, beta):
    b = float(beta)
    if b < 0.0:
        raise RuntimeError("smooth_l1_loss does not support negative values for beta.")
    if input.device.type != _DEVICE_TYPE or target.device.type != _DEVICE_TYPE:
        raise AssertionError(
            "smooth_l1_loss: input and target must be on the active device."
        )
    if input.device != target.device:
        raise AssertionError(
            "smooth_l1_loss: input and target must be on the same device."
        )
    return b


def _launch_contig(
    x_v,
    y_v,
    dst,
    n_elements,
    b,
    inv_2beta,
    half_beta,
    scale,
    red,
    beta_zero,
    use_split,
    ncores,
):
    elem_bytes = max(x_v.element_size(), y_v.element_size())
    block = _select_contig_block(n_elements, elem_bytes, ncores)
    has_tail = (n_elements % block) != 0
    ntiles = max(1, n_elements // block)
    nprog = min(ncores, ntiles)
    if red == 0:
        _smooth_l1_loss_contig_tle_kernel[(nprog,)](
            x_v,
            y_v,
            dst,
            n_elements,
            b,
            inv_2beta,
            half_beta,
            scale,
            BLOCK=block,
            MODE=0,
            SINGLE=True,
            BETA_ZERO=beta_zero,
            USE_SPLIT=False,
            HAS_TAIL=has_tail,
        )
    elif nprog == 1:
        _smooth_l1_loss_contig_tle_kernel[(1,)](
            x_v,
            y_v,
            dst,
            n_elements,
            b,
            inv_2beta,
            half_beta,
            scale,
            BLOCK=block,
            MODE=1,
            SINGLE=True,
            BETA_ZERO=beta_zero,
            USE_SPLIT=use_split,
            HAS_TAIL=has_tail,
        )
    else:
        mid = torch.empty((nprog,), device=x_v.device, dtype=torch.float32)
        _smooth_l1_loss_contig_tle_kernel[(nprog,)](
            x_v,
            y_v,
            mid,
            n_elements,
            b,
            inv_2beta,
            half_beta,
            scale,
            BLOCK=block,
            MODE=1,
            SINGLE=False,
            BETA_ZERO=beta_zero,
            USE_SPLIT=use_split,
            HAS_TAIL=has_tail,
        )
        block_mid = triton.next_power_of_2(max(nprog, 16))
        _smooth_l1_loss_finalize_kernel[(1,)](
            mid, dst, nprog, scale, BLOCK_MID=block_mid
        )


def _launch_broadcast(
    x_v,
    y_v,
    dst,
    out_shape,
    n_elements,
    b,
    inv_2beta,
    half_beta,
    scale,
    red,
    beta_zero,
    use_split,
    ncores,
):
    dims, xs, ys = _collapse_broadcast(out_shape, x_v.stride(), y_v.stride())
    if len(dims) == 1 and xs[0] == 1 and ys[0] == 1:
        _launch_contig(
            x_v,
            y_v,
            dst,
            n_elements,
            b,
            inv_2beta,
            half_beta,
            scale,
            red,
            beta_zero,
            use_split,
            ncores,
        )
        return

    outer_dims = dims[:-1]
    outer_xs = xs[:-1]
    outer_ys = ys[:-1]
    if (
        len(outer_dims) > _MAX_OUTER_RANK
        or xs[-1] not in (0, 1)
        or ys[-1] not in (0, 1)
    ):
        _launch_contig(
            x_v.contiguous(),
            y_v.contiguous(),
            dst,
            n_elements,
            b,
            inv_2beta,
            half_beta,
            scale,
            red,
            beta_zero,
            use_split,
            ncores,
        )
        return

    cols = dims[-1]
    outer_rows = 1
    for d in outer_dims:
        outer_rows *= d

    outer_rank = len(outer_dims)
    pad = _MAX_OUTER_RANK - outer_rank
    p = [1] * pad + outer_dims
    xsp = [0] * pad + outer_xs
    ysp = [0] * pad + outer_ys

    x_inner_bcast = xs[-1] == 0
    y_inner_bcast = ys[-1] == 0
    block = _STRIDED_BLOCK if cols > 1024 else 1024
    col_tiles = triton.cdiv(cols, block)
    ntiles = outer_rows * col_tiles
    nprog = min(ncores, ntiles)
    mode = 0 if red == 0 else 1

    if mode == 0 or nprog == 1:
        _smooth_l1_loss_strided_kernel[(nprog,)](
            x_v,
            y_v,
            dst,
            outer_rows,
            cols,
            b,
            inv_2beta,
            half_beta,
            scale,
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            xsp[0],
            xsp[1],
            xsp[2],
            xsp[3],
            xsp[4],
            xsp[5],
            xsp[6],
            ysp[0],
            ysp[1],
            ysp[2],
            ysp[3],
            ysp[4],
            ysp[5],
            ysp[6],
            OUTER_RANK=outer_rank,
            X_INNER_BCAST=x_inner_bcast,
            Y_INNER_BCAST=y_inner_bcast,
            MODE=mode,
            SINGLE=True,
            BETA_ZERO=beta_zero,
            BLOCK=block,
        )
    else:
        mid = torch.empty((nprog,), device=x_v.device, dtype=torch.float32)
        _smooth_l1_loss_strided_kernel[(nprog,)](
            x_v,
            y_v,
            mid,
            outer_rows,
            cols,
            b,
            inv_2beta,
            half_beta,
            scale,
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            xsp[0],
            xsp[1],
            xsp[2],
            xsp[3],
            xsp[4],
            xsp[5],
            xsp[6],
            ysp[0],
            ysp[1],
            ysp[2],
            ysp[3],
            ysp[4],
            ysp[5],
            ysp[6],
            OUTER_RANK=outer_rank,
            X_INNER_BCAST=x_inner_bcast,
            Y_INNER_BCAST=y_inner_bcast,
            MODE=1,
            SINGLE=False,
            BETA_ZERO=beta_zero,
            BLOCK=block,
        )
        block_mid = triton.next_power_of_2(max(nprog, 16))
        _smooth_l1_loss_finalize_kernel[(1,)](
            mid, dst, nprog, scale, BLOCK_MID=block_mid
        )


def _run_smooth_l1_loss(input, target, reduction, beta, out=None):
    red = _normalize_reduction(reduction)
    b = _check_inputs(input, target, beta)

    if out is not None and out.device != input.device:
        raise AssertionError("smooth_l1_loss.out: out must be on the same device.")

    in_shape = input.shape
    tg_shape = target.shape
    out_shape = (
        in_shape if in_shape == tg_shape else torch.broadcast_shapes(in_shape, tg_shape)
    )
    # result_type preserves ATen's wrapped-number/scalar promotion.  A 0-D
    # FP32 target with an FP16 vector therefore keeps the FP16 result dtype,
    # while promote_types would incorrectly allocate FP32.
    out_dtype = out.dtype if out is not None else torch.result_type(input, target)

    n_elements = 1
    for s in out_shape:
        n_elements *= s

    if n_elements == 0:
        if red == 0:
            if out is None:
                return torch.empty(out_shape, device=input.device, dtype=out_dtype)
            if tuple(out.shape) != tuple(out_shape):
                out.resize_(out_shape)
            return out
        val = float("nan") if red == 1 else 0.0
        res = torch.full((), val, device=input.device, dtype=out_dtype)
        if out is None:
            return res
        if out.dim() != 0:
            out.resize_(())
        out.copy_(res)
        return out

    beta_zero = b == 0.0
    inv_2beta = 0.0 if beta_zero else (0.5 / b)
    if (not beta_zero) and (not math.isfinite(inv_2beta)):
        beta_zero = True
        inv_2beta = 0.0
    half_beta = 0.5 * b
    use_split = (not beta_zero) and (_SPLIT_BETA_MIN <= b <= _SPLIT_BETA_MAX)
    scale = (1.0 / n_elements) if red == 1 else 1.0
    ncores = _vector_cores(input.device)

    need_copy = False
    if red == 0:
        if out is None:
            dst = torch.empty(out_shape, device=input.device, dtype=out_dtype)
        else:
            aliased = _tensors_alias(out, input) or _tensors_alias(out, target)
            if tuple(out.shape) != tuple(out_shape) and not aliased:
                out.resize_(out_shape)
            if out.is_contiguous() and not aliased:
                dst = out
            else:
                dst = torch.empty(out_shape, device=input.device, dtype=out_dtype)
                need_copy = True
    else:
        aliased = out is not None and (
            _tensors_alias(out, input) or _tensors_alias(out, target)
        )
        if out is None or aliased:
            dst = torch.empty((), device=input.device, dtype=out_dtype)
            need_copy = aliased
        else:
            if out.dim() != 0:
                out.resize_(())
            dst = out

    # Normalize non-contiguous base tensors BEFORE broadcast expansion so we
    # never materialize broadcasts while avoiding slow scalar-gather loads.
    x_base = input if input.is_contiguous() else input.contiguous()
    y_base = target if target.is_contiguous() else target.contiguous()
    x_v = x_base if in_shape == out_shape else x_base.expand(out_shape)
    y_v = y_base if tg_shape == out_shape else y_base.expand(out_shape)

    with torch_device_fn.device(input.device):
        if x_v.is_contiguous() and y_v.is_contiguous():
            _launch_contig(
                x_v,
                y_v,
                dst,
                n_elements,
                b,
                inv_2beta,
                half_beta,
                scale,
                red,
                beta_zero,
                use_split,
                ncores,
            )
        else:
            _launch_broadcast(
                x_v,
                y_v,
                dst,
                out_shape,
                n_elements,
                b,
                inv_2beta,
                half_beta,
                scale,
                red,
                beta_zero,
                use_split,
                ncores,
            )

    if need_copy:
        target_shape = out_shape if red == 0 else ()
        if tuple(out.shape) != tuple(target_shape):
            out.resize_(target_shape)
        out.copy_(dst)
        return out
    return dst


def smooth_l1_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction=1,
    beta: float = 1.0,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND SMOOTH_L1_LOSS")
    return _run_smooth_l1_loss(input, target, reduction, beta, out=None)


def smooth_l1_loss_out(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction=1,
    beta: float = 1.0,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND SMOOTH_L1_LOSS_OUT")
    return _run_smooth_l1_loss(input, target, reduction, beta, out=out)
