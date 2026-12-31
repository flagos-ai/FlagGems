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

"""Ascend Triton implementation of aten::smooth_l1_loss and aten::smooth_l1_loss.out."""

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
_BLOCK_NONE = 4096
_BLOCK_REDUCE = 4096
_BLOCK_GENERIC = 2048
_FINALIZE_BLOCK = 64
_VC_CACHE: dict[int, int] = {}


@libentry()
@triton.jit(
    do_not_specialize=["n_elements", "beta", "inv_2beta", "half_beta"],
)
def _smooth_l1_loss_none_flat_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    beta,
    inv_2beta,
    half_beta,
    BETA_ZERO: tl.constexpr,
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

    n_tiles = n_el // BLOCK
    n_full = n_tiles * BLOCK
    out_ty = out_ptr.dtype.element_ty

    for off in range(pid_i * BLOCK, n_full, nprog_i * BLOCK):
        offs = off + lane
        x = tl.load(x_ptr + offs).to(tl.float32)
        y = tl.load(y_ptr + offs).to(tl.float32)
        diff = tl.abs(x - y)
        if BETA_ZERO:
            loss = diff
        else:
            loss = tl.where(diff < beta, diff * diff * inv_2beta, diff - half_beta)
        tl.store(out_ptr + offs, loss.to(out_ty))

    if n_full < n_el and (n_tiles % nprog_i) == pid_i:
        offs = n_full + lane
        mask = offs < n_el
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        diff = tl.abs(x - y)
        if BETA_ZERO:
            loss = diff
        else:
            loss = tl.where(diff < beta, diff * diff * inv_2beta, diff - half_beta)
        tl.store(out_ptr + offs, loss.to(out_ty), mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=["n_elements", "beta", "inv_2beta", "half_beta", "scale"],
)
def _smooth_l1_loss_reduce_flat_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    beta,
    inv_2beta,
    half_beta,
    scale,
    BETA_ZERO: tl.constexpr,
    SINGLE: tl.constexpr,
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

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    n_tiles = n_el // BLOCK
    n_full = n_tiles * BLOCK

    for off in range(pid_i * BLOCK, n_full, nprog_i * BLOCK):
        offs = off + lane
        x = tl.load(x_ptr + offs).to(tl.float32)
        y = tl.load(y_ptr + offs).to(tl.float32)
        diff = tl.abs(x - y)
        if BETA_ZERO:
            loss = diff
        else:
            loss = tl.where(diff < beta, diff * diff * inv_2beta, diff - half_beta)
        acc += loss

    if n_full < n_el and (n_tiles % nprog_i) == pid_i:
        offs = n_full + lane
        mask = offs < n_el
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        diff = tl.abs(x - y)
        if BETA_ZERO:
            loss = diff
        else:
            loss = tl.where(diff < beta, diff * diff * inv_2beta, diff - half_beta)
        acc += tl.where(mask, loss, 0.0)

    total = tl.sum(acc, axis=0)
    if SINGLE:
        tl.store(out_ptr, (total * scale).to(out_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + pid, total)


@libentry()
@triton.jit(
    do_not_specialize=[
        "n_elements",
        "beta",
        "inv_2beta",
        "half_beta",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "xs0",
        "xs1",
        "xs2",
        "xs3",
        "xs4",
        "xs5",
        "xs6",
        "xs7",
        "ys0",
        "ys1",
        "ys2",
        "ys3",
        "ys4",
        "ys5",
        "ys6",
        "ys7",
    ],
)
def _smooth_l1_loss_generic_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    beta,
    inv_2beta,
    half_beta,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    ys0,
    ys1,
    ys2,
    ys3,
    ys4,
    ys5,
    ys6,
    ys7,
    RANK: tl.constexpr,
    MODE: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    n_el = n_elements.to(tl.int64)
    out_ty = out_ptr.dtype.element_ty

    if MODE != 0:
        acc = tl.zeros([BLOCK], dtype=tl.float32)

    for start in range(pid.to(tl.int64) * BLOCK, n_el, nprog.to(tl.int64) * BLOCK):
        offsets = start + lane
        mask = offsets < n_el
        rem = tl.minimum(offsets, n_el - 1)
        xoff = tl.zeros([BLOCK], dtype=tl.int64)
        yoff = tl.zeros([BLOCK], dtype=tl.int64)
        if RANK >= 1:
            d = rem % p7
            rem = rem // p7
            xoff += d * xs7
            yoff += d * ys7
        if RANK >= 2:
            d = rem % p6
            rem = rem // p6
            xoff += d * xs6
            yoff += d * ys6
        if RANK >= 3:
            d = rem % p5
            rem = rem // p5
            xoff += d * xs5
            yoff += d * ys5
        if RANK >= 4:
            d = rem % p4
            rem = rem // p4
            xoff += d * xs4
            yoff += d * ys4
        if RANK >= 5:
            d = rem % p3
            rem = rem // p3
            xoff += d * xs3
            yoff += d * ys3
        if RANK >= 6:
            d = rem % p2
            rem = rem // p2
            xoff += d * xs2
            yoff += d * ys2
        if RANK >= 7:
            d = rem % p1
            rem = rem // p1
            xoff += d * xs1
            yoff += d * ys1
        if RANK >= 8:
            d = rem % p0
            rem = rem // p0
            xoff += d * xs0
            yoff += d * ys0

        x = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + yoff, mask=mask, other=0.0).to(tl.float32)
        diff = tl.abs(x - y)
        if BETA_ZERO:
            loss = diff
        else:
            loss = tl.where(diff < beta, diff * diff * inv_2beta, diff - half_beta)
        if MODE == 0:
            tl.store(out_ptr + offsets, loss.to(out_ty), mask=mask)
        else:
            acc += tl.where(mask, loss, 0.0)

    if MODE != 0:
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@libentry()
@triton.jit(do_not_specialize=["n_parts", "scale"])
def _smooth_l1_loss_finalize_kernel(
    part_ptr, out_ptr, n_parts, scale, BLOCK: tl.constexpr
):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_parts, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_parts
        acc += tl.load(part_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(acc, axis=0) * scale
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["value"])
def _smooth_l1_loss_fill_kernel(out_ptr, value):
    tl.store(out_ptr, value.to(out_ptr.dtype.element_ty))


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


def _tensors_alias(a, b):
    """Conservative storage overlap check between two tensors on the same device."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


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


def _collapse_dims(shape, x_strides, y_strides):
    dims = [
        (int(size), int(xs), int(ys))
        for size, xs, ys in zip(shape, x_strides, y_strides)
        if int(size) != 1
    ]
    if not dims:
        return [(1, 0, 0)]
    merged = [dims[-1]]
    for size, xs, ys in reversed(dims[:-1]):
        inner_size, inner_xs, inner_ys = merged[-1]
        if xs == inner_xs * inner_size and ys == inner_ys * inner_size:
            merged[-1] = (size * inner_size, inner_xs, inner_ys)
        else:
            merged.append((size, xs, ys))
    merged.reverse()
    return merged


def _generic_args(dims):
    rank = len(dims)
    pad = _MAX_RANK - rank
    sizes = [1] * pad + [d[0] for d in dims]
    x_strides = [0] * pad + [d[1] for d in dims]
    y_strides = [0] * pad + [d[2] for d in dims]
    return rank, sizes + x_strides + y_strides


def _smooth_l1_loss_impl(input, target, reduction, beta, out=None):
    red = _normalize_reduction(reduction)
    b = float(beta)
    if b < 0.0:
        raise RuntimeError("smooth_l1_loss does not support negative values for beta.")
    if input.device != target.device:
        raise AssertionError(
            "smooth_l1_loss: input and target must be on the same device."
        )
    if out is not None and out.device != input.device:
        raise AssertionError("smooth_l1_loss.out: out must be on the same device.")

    # result_type preserves ATen wrapped-scalar promotion (e.g., 0-D FP32 target
    # with FP16 input keeps FP16 output, matching torch.ops.aten.smooth_l1_loss).
    out_dtype = out.dtype if out is not None else torch.result_type(input, target)
    shape = torch.broadcast_shapes(tuple(input.shape), tuple(target.shape))
    n_elements = 1
    for size in shape:
        n_elements *= int(size)

    device = input.device
    beta_zero = b == 0.0
    inv_2beta = 0.0 if beta_zero else (0.5 / b)
    if (not beta_zero) and (not math.isfinite(inv_2beta)):
        beta_zero = True
        inv_2beta = 0.0
    half_beta = 0.5 * b
    wide = n_elements >= (1 << 31)

    fast = (
        tuple(input.shape) == shape
        and tuple(target.shape) == shape
        and input.is_contiguous()
        and target.is_contiguous()
    )
    aliased = out is not None and (
        _tensors_alias(out, input) or _tensors_alias(out, target)
    )

    with torch_device_fn.device(device):
        if red == 0:
            if out is None:
                out = torch.empty(shape, dtype=out_dtype, device=device)
                out_contig = out
                need_copy = False
            else:
                if tuple(out.shape) != shape and not aliased:
                    out.resize_(shape)
                if out.is_contiguous() and not aliased:
                    out_contig = out
                    need_copy = False
                else:
                    out_contig = torch.empty(shape, dtype=out.dtype, device=device)
                    need_copy = True

            if n_elements == 0:
                if tuple(out.shape) != shape:
                    out.resize_(shape)
                return out

            if fast:
                tiles = (n_elements + _BLOCK_NONE - 1) // _BLOCK_NONE
                n_progs = _program_count(tiles, device.index)
                _smooth_l1_loss_none_flat_kernel[(n_progs,)](
                    input,
                    target,
                    out_contig,
                    n_elements,
                    b,
                    inv_2beta,
                    half_beta,
                    BETA_ZERO=beta_zero,
                    WIDE=wide,
                    BLOCK=_BLOCK_NONE,
                )
            else:
                dims = _collapse_dims(
                    shape,
                    _expanded_strides(input, shape),
                    _expanded_strides(target, shape),
                )
                if len(dims) > _MAX_RANK:
                    x_c, y_c = torch.broadcast_tensors(input, target)
                    x_c = x_c.contiguous()
                    y_c = y_c.contiguous()
                    tiles = (n_elements + _BLOCK_NONE - 1) // _BLOCK_NONE
                    n_progs = _program_count(tiles, device.index)
                    _smooth_l1_loss_none_flat_kernel[(n_progs,)](
                        x_c,
                        y_c,
                        out_contig,
                        n_elements,
                        b,
                        inv_2beta,
                        half_beta,
                        BETA_ZERO=beta_zero,
                        WIDE=wide,
                        BLOCK=_BLOCK_NONE,
                    )
                else:
                    rank, extra = _generic_args(dims)
                    tiles = (n_elements + _BLOCK_GENERIC - 1) // _BLOCK_GENERIC
                    n_progs = _program_count(tiles, device.index)
                    _smooth_l1_loss_generic_kernel[(n_progs,)](
                        input,
                        target,
                        out_contig,
                        n_elements,
                        b,
                        inv_2beta,
                        half_beta,
                        *extra,
                        RANK=rank,
                        MODE=0,
                        BETA_ZERO=beta_zero,
                        BLOCK=_BLOCK_GENERIC,
                    )

            if need_copy:
                if tuple(out.shape) != shape:
                    out.resize_(shape)
                out.copy_(out_contig)
            return out

        if out is None or aliased:
            dst = torch.empty((), dtype=out_dtype, device=device)
            need_copy = aliased
        else:
            if out.dim() != 0:
                out.resize_(())
            dst = out
            need_copy = False

        if n_elements == 0:
            fill = float("nan") if red == 1 else 0.0
            _smooth_l1_loss_fill_kernel[(1,)](dst, fill)
            if need_copy:
                if out.dim() != 0:
                    out.resize_(())
                out.copy_(dst)
                return out
            return dst

        scale = (1.0 / n_elements) if red == 1 else 1.0
        if fast:
            tiles = (n_elements + _BLOCK_REDUCE - 1) // _BLOCK_REDUCE
            if tiles <= 2:
                _smooth_l1_loss_reduce_flat_kernel[(1,)](
                    input,
                    target,
                    dst,
                    n_elements,
                    b,
                    inv_2beta,
                    half_beta,
                    scale,
                    BETA_ZERO=beta_zero,
                    SINGLE=True,
                    WIDE=wide,
                    BLOCK=_BLOCK_REDUCE,
                )
                if need_copy:
                    if out.dim() != 0:
                        out.resize_(())
                    out.copy_(dst)
                    return out
                return dst
            n_parts = _program_count(tiles, device.index)
            partials = torch.empty((n_parts,), dtype=torch.float32, device=device)
            _smooth_l1_loss_reduce_flat_kernel[(n_parts,)](
                input,
                target,
                partials,
                n_elements,
                b,
                inv_2beta,
                half_beta,
                1.0,
                BETA_ZERO=beta_zero,
                SINGLE=False,
                WIDE=wide,
                BLOCK=_BLOCK_REDUCE,
            )
        else:
            dims = _collapse_dims(
                shape,
                _expanded_strides(input, shape),
                _expanded_strides(target, shape),
            )
            if len(dims) > _MAX_RANK:
                x_c, y_c = torch.broadcast_tensors(input, target)
                x_c = x_c.contiguous()
                y_c = y_c.contiguous()
                tiles = (n_elements + _BLOCK_REDUCE - 1) // _BLOCK_REDUCE
                n_parts = _program_count(tiles, device.index)
                partials = torch.empty((n_parts,), dtype=torch.float32, device=device)
                _smooth_l1_loss_reduce_flat_kernel[(n_parts,)](
                    x_c,
                    y_c,
                    partials,
                    n_elements,
                    b,
                    inv_2beta,
                    half_beta,
                    1.0,
                    BETA_ZERO=beta_zero,
                    SINGLE=False,
                    WIDE=wide,
                    BLOCK=_BLOCK_REDUCE,
                )
            else:
                rank, extra = _generic_args(dims)
                tiles = (n_elements + _BLOCK_GENERIC - 1) // _BLOCK_GENERIC
                n_parts = _program_count(tiles, device.index)
                partials = torch.empty((n_parts,), dtype=torch.float32, device=device)
                _smooth_l1_loss_generic_kernel[(n_parts,)](
                    input,
                    target,
                    partials,
                    n_elements,
                    b,
                    inv_2beta,
                    half_beta,
                    *extra,
                    RANK=rank,
                    MODE=1,
                    BETA_ZERO=beta_zero,
                    BLOCK=_BLOCK_GENERIC,
                )

        _smooth_l1_loss_finalize_kernel[(1,)](
            partials,
            dst,
            n_parts,
            scale,
            BLOCK=_FINALIZE_BLOCK,
        )
        if need_copy:
            if out.dim() != 0:
                out.resize_(())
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
    return _smooth_l1_loss_impl(input, target, reduction, beta, out=None)


def smooth_l1_loss_out(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction=1,
    beta: float = 1.0,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND SMOOTH_L1_LOSS_OUT")
    return _smooth_l1_loss_impl(input, target, reduction, beta, out=out)
