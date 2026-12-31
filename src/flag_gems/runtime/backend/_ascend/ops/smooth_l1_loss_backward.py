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

"""Ascend Triton implementation of aten::smooth_l1_loss_backward."""

import logging
import math
import numbers

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_MAX_RANK = 8
_BLOCK_FLAT = 4096
_BLOCK_GENERIC = 2048
_VC_CACHE: dict[int, int] = {}


@libentry()
@triton.jit(do_not_specialize=["n_elements", "scale", "sob"])
def _sl1_backward_flat_kernel(
    g_ptr,
    i_ptr,
    t_ptr,
    o_ptr,
    n_elements,
    scale,
    sob,
    GRAD_SCALAR: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    UNIT: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if WIDE:
        lane = tl.arange(0, BLOCK).to(tl.int64)
        pid_i = pid.to(tl.int64)
        nprog_i = nprog.to(tl.int64)
        n_el = n_elements.to(tl.int64)
    else:
        lane = tl.arange(0, BLOCK)
        pid_i = pid
        nprog_i = nprog
        n_el = n_elements

    out_ty = o_ptr.dtype.element_ty
    n_tiles = n_el // BLOCK
    n_full = n_tiles * BLOCK

    if GRAD_SCALAR:
        go_scalar = tl.load(g_ptr).to(tl.float32)

    for off in range(pid_i * BLOCK, n_full, nprog_i * BLOCK):
        offs = off + lane
        iv = tl.load(i_ptr + offs).to(tl.float32)
        tv = tl.load(t_ptr + offs).to(tl.float32)
        z = iv - tv

        if BETA_ZERO:
            gs = tl.where(z > 0.0, scale, tl.where(z < 0.0, -scale, 0.0))
        elif UNIT:
            gs = tl.where(z < -1.0, -1.0, tl.where(z > 1.0, 1.0, z))
        else:
            t = z * sob
            gs = tl.where(t < -scale, -scale, tl.where(t > scale, scale, t))

        if GRAD_SCALAR:
            res = gs * go_scalar
        else:
            go = tl.load(g_ptr + offs).to(tl.float32)
            res = gs * go
        tl.store(o_ptr + offs, res.to(out_ty))

    if n_full < n_el and (n_tiles % nprog_i) == pid_i:
        offs = n_full + lane
        mask = offs < n_el
        iv = tl.load(i_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tv = tl.load(t_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = iv - tv

        if BETA_ZERO:
            gs = tl.where(z > 0.0, scale, tl.where(z < 0.0, -scale, 0.0))
        elif UNIT:
            gs = tl.where(z < -1.0, -1.0, tl.where(z > 1.0, 1.0, z))
        else:
            t = z * sob
            gs = tl.where(t < -scale, -scale, tl.where(t > scale, scale, t))

        if GRAD_SCALAR:
            res = gs * go_scalar
        else:
            go = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            res = gs * go
        tl.store(o_ptr + offs, res.to(out_ty), mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "n_elements",
        "scale",
        "sob",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "is0",
        "is1",
        "is2",
        "is3",
        "is4",
        "is5",
        "is6",
        "is7",
        "ts0",
        "ts1",
        "ts2",
        "ts3",
        "ts4",
        "ts5",
        "ts6",
        "ts7",
        "gs0",
        "gs1",
        "gs2",
        "gs3",
        "gs4",
        "gs5",
        "gs6",
        "gs7",
    ],
)
def _sl1_backward_generic_kernel(
    g_ptr,
    i_ptr,
    t_ptr,
    o_ptr,
    n_elements,
    scale,
    sob,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    is0,
    is1,
    is2,
    is3,
    is4,
    is5,
    is6,
    is7,
    ts0,
    ts1,
    ts2,
    ts3,
    ts4,
    ts5,
    ts6,
    ts7,
    gs0,
    gs1,
    gs2,
    gs3,
    gs4,
    gs5,
    gs6,
    gs7,
    RANK: tl.constexpr,
    GRAD_SCALAR: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    n_el = n_elements.to(tl.int64)
    out_ty = o_ptr.dtype.element_ty

    if GRAD_SCALAR:
        go_scalar = tl.load(g_ptr).to(tl.float32)

    for start in range(pid.to(tl.int64) * BLOCK, n_el, nprog.to(tl.int64) * BLOCK):
        offsets = start + lane
        mask = offsets < n_el
        rem = tl.minimum(offsets, n_el - 1)
        ioff = tl.zeros([BLOCK], dtype=tl.int64)
        toff = tl.zeros([BLOCK], dtype=tl.int64)
        if not GRAD_SCALAR:
            goff = tl.zeros([BLOCK], dtype=tl.int64)

        if RANK >= 1:
            d = rem % p7
            rem = rem // p7
            ioff += d * is7
            toff += d * ts7
            if not GRAD_SCALAR:
                goff += d * gs7
        if RANK >= 2:
            d = rem % p6
            rem = rem // p6
            ioff += d * is6
            toff += d * ts6
            if not GRAD_SCALAR:
                goff += d * gs6
        if RANK >= 3:
            d = rem % p5
            rem = rem // p5
            ioff += d * is5
            toff += d * ts5
            if not GRAD_SCALAR:
                goff += d * gs5
        if RANK >= 4:
            d = rem % p4
            rem = rem // p4
            ioff += d * is4
            toff += d * ts4
            if not GRAD_SCALAR:
                goff += d * gs4
        if RANK >= 5:
            d = rem % p3
            rem = rem // p3
            ioff += d * is3
            toff += d * ts3
            if not GRAD_SCALAR:
                goff += d * gs3
        if RANK >= 6:
            d = rem % p2
            rem = rem // p2
            ioff += d * is2
            toff += d * ts2
            if not GRAD_SCALAR:
                goff += d * gs2
        if RANK >= 7:
            d = rem % p1
            rem = rem // p1
            ioff += d * is1
            toff += d * ts1
            if not GRAD_SCALAR:
                goff += d * gs1
        if RANK >= 8:
            d = rem % p0
            rem = rem // p0
            ioff += d * is0
            toff += d * ts0
            if not GRAD_SCALAR:
                goff += d * gs0

        iv = tl.load(i_ptr + ioff, mask=mask, other=0.0).to(tl.float32)
        tv = tl.load(t_ptr + toff, mask=mask, other=0.0).to(tl.float32)
        z = iv - tv

        if BETA_ZERO:
            gs = tl.where(z > 0.0, scale, tl.where(z < 0.0, -scale, 0.0))
        else:
            t = z * sob
            gs = tl.where(t < -scale, -scale, tl.where(t > scale, scale, t))

        if GRAD_SCALAR:
            res = gs * go_scalar
        else:
            go = tl.load(g_ptr + goff, mask=mask, other=0.0).to(tl.float32)
            res = gs * go
        tl.store(o_ptr + offsets, res.to(out_ty), mask=mask)


def _normalize_reduction(reduction):
    if isinstance(reduction, str):
        key = reduction.lower()
        if key == "none":
            return 0
        if key == "mean":
            return 1
        if key == "sum":
            return 2
        raise ValueError("reduction must be one of 'none', 'mean', or 'sum'")
    if isinstance(reduction, numbers.Integral) and not isinstance(reduction, bool):
        value = int(reduction)
        if value in (0, 1, 2):
            return value
    raise ValueError("reduction must be one of 'none', 'mean', or 'sum'")


def _vector_core_count(device_index):
    idx = (
        int(torch_device_fn.current_device())
        if device_index is None
        else int(device_index)
    )
    cached = _VC_CACHE.get(idx)
    if cached is not None:
        return cached
    props = triton.runtime.driver.active.utils.get_device_properties(idx)
    raw = int(props.get("num_vectorcore") or props.get("num_aicore") or 1)
    max_grid = int(get_codegen_config().max_grid_size[0])
    count = max(1, min(raw, max_grid))
    _VC_CACHE[idx] = count
    return count


def _program_count(tiles, device_index):
    if tiles <= 0:
        return 0
    return min(tiles, _vector_core_count(device_index))


def _expanded_strides(tensor, shape):
    if tensor.dim() > len(shape):
        raise RuntimeError(
            f"The expanded size of the tensor ({len(shape)}D) must match "
            f"the existing dimensions ({tensor.dim()}D)."
        )
    pad = len(shape) - tensor.dim()
    strides = (0,) * pad + tuple(tensor.stride())
    sizes = (1,) * pad + tuple(tensor.shape)
    out = []
    for dim, (size, out_size, stride) in enumerate(zip(sizes, shape, strides)):
        if size == out_size:
            out.append(stride)
        elif size == 1:
            out.append(0)
        else:
            raise RuntimeError(
                f"The size of tensor a ({out_size}) must match the size of "
                f"tensor b ({size}) at non-singleton dimension {dim}"
            )
    return tuple(out)


def _collapse_dims(shape, i_strides, t_strides, g_strides):
    dims = [
        (int(size), int(is_), int(ts_), int(gs_))
        for size, is_, ts_, gs_ in zip(shape, i_strides, t_strides, g_strides)
        if int(size) != 1
    ]
    if not dims:
        return [(1, 0, 0, 0)]
    merged = [dims[-1]]
    for size, is_, ts_, gs_ in reversed(dims[:-1]):
        inner_size, inner_i, inner_t, inner_g = merged[-1]
        if (
            is_ == inner_i * inner_size
            and ts_ == inner_t * inner_size
            and gs_ == inner_g * inner_size
        ):
            merged[-1] = (size * inner_size, inner_i, inner_t, inner_g)
        else:
            merged.append((size, is_, ts_, gs_))
    merged.reverse()
    return merged


def _generic_args(dims):
    rank = len(dims)
    pad = _MAX_RANK - rank
    sizes = [1] * pad + [d[0] for d in dims]
    i_strides = [0] * pad + [d[1] for d in dims]
    t_strides = [0] * pad + [d[2] for d in dims]
    g_strides = [0] * pad + [d[3] for d in dims]
    return rank, sizes + i_strides + t_strides + g_strides


def smooth_l1_loss_backward(grad_output, input, target, reduction=1, beta=1.0):
    logger.debug("GEMS_ASCEND SMOOTH_L1_LOSS_BACKWARD")
    red = _normalize_reduction(reduction)
    b = float(beta)
    if b < 0.0:
        raise RuntimeError("smooth_l1_loss does not support negative values for beta.")
    if input.device != target.device:
        raise AssertionError(
            "smooth_l1_loss_backward: input and target must be on the same device."
        )
    if grad_output.device != input.device:
        raise AssertionError(
            "smooth_l1_loss_backward: grad_output must be on the same device."
        )

    in_shape = tuple(input.shape)
    tg_shape = tuple(target.shape)
    go_shape = tuple(grad_output.shape)
    if in_shape == tg_shape and (
        go_shape == in_shape or go_shape == () or go_shape == (1,)
    ):
        out_shape = in_shape
    else:
        out_shape = torch.broadcast_shapes(in_shape, tg_shape, go_shape)

    out = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    n = out.numel()
    if n == 0:
        return out

    scale = (1.0 / input.numel()) if red == 1 else 1.0
    beta_zero = b == 0.0
    sob = 0.0 if beta_zero else (scale / b)
    if (not beta_zero) and (not math.isfinite(sob)):
        beta_zero = True
        sob = 0.0
    unit = (not beta_zero) and scale == 1.0 and sob == 1.0
    wide = n >= (1 << 31)

    g_scalar = grad_output.numel() == 1
    fast = (
        in_shape == out_shape
        and tg_shape == out_shape
        and input.is_contiguous()
        and target.is_contiguous()
        and (
            g_scalar
            or (tuple(grad_output.shape) == out_shape and grad_output.is_contiguous())
        )
    )

    device = input.device
    with torch_device_fn.device(device):
        if fast:
            tiles = (n + _BLOCK_FLAT - 1) // _BLOCK_FLAT
            n_progs = _program_count(tiles, device.index)
            _sl1_backward_flat_kernel[(n_progs,)](
                grad_output,
                input,
                target,
                out,
                n,
                scale,
                sob,
                GRAD_SCALAR=g_scalar,
                BETA_ZERO=beta_zero,
                UNIT=unit,
                WIDE=wide,
                BLOCK=_BLOCK_FLAT,
            )
            return out

        i_str = _expanded_strides(input, out_shape)
        t_str = _expanded_strides(target, out_shape)
        g_str = (
            (0,) * len(out_shape)
            if g_scalar
            else _expanded_strides(grad_output, out_shape)
        )
        dims = _collapse_dims(out_shape, i_str, t_str, g_str)
        if len(dims) > _MAX_RANK:
            i_c, t_c = torch.broadcast_tensors(input, target)
            i_c = i_c.contiguous()
            t_c = t_c.contiguous()
            g_c = (
                grad_output
                if g_scalar
                else torch.broadcast_to(grad_output, out_shape).contiguous()
            )
            tiles = (n + _BLOCK_FLAT - 1) // _BLOCK_FLAT
            n_progs = _program_count(tiles, device.index)
            _sl1_backward_flat_kernel[(n_progs,)](
                g_c,
                i_c,
                t_c,
                out,
                n,
                scale,
                sob,
                GRAD_SCALAR=g_scalar,
                BETA_ZERO=beta_zero,
                UNIT=unit,
                WIDE=wide,
                BLOCK=_BLOCK_FLAT,
            )
            return out

        rank, extra = _generic_args(dims)
        tiles = (n + _BLOCK_GENERIC - 1) // _BLOCK_GENERIC
        n_progs = _program_count(tiles, device.index)
        _sl1_backward_generic_kernel[(n_progs,)](
            grad_output,
            input,
            target,
            out,
            n,
            scale,
            sob,
            *extra,
            RANK=rank,
            GRAD_SCALAR=g_scalar,
            BETA_ZERO=beta_zero,
            BLOCK=_BLOCK_GENERIC,
        )
        return out
