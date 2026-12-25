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
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

_ASCEND_STACK_MAX_BLOCK_SIZE = 4096
_ASCEND_STACK_LASTDIM_MAX_BLOCK = 1024
_ASCEND_STACK_2D_MAX_ELEMS = 2048
_ASCEND_MAX_CORE_DIM = 65535


def _stack_grid_size(num_tiles: int) -> int:
    return min(num_tiles, _ASCEND_MAX_CORE_DIM)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "out_offset"])
def _stack_copy_flat_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    out_offset,
    BLOCK_SIZE: tl.constexpr,
):
    n_i64 = tl.cast(n_elements, tl.int64)
    off_i64 = tl.cast(out_offset, tl.int64)
    num_tiles = tl.cdiv(n_i64, BLOCK_SIZE)
    for pid in range(ext.program_id(0), num_tiles, ext.num_programs(0)):
        offsets = tl.cast(pid, tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_i64
        values = tl.load(in_ptr + offsets, mask=mask)
        tl.store(out_ptr + off_i64 + offsets, values, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["outer_size", "num_tensors", "dim_idx"])
def _stack_copy_lastdim_kernel(
    in_ptr,
    out_ptr,
    outer_size,
    num_tensors,
    dim_idx,
    BLOCK_SIZE: tl.constexpr,
):
    outer_i64 = tl.cast(outer_size, tl.int64)
    k_i64 = tl.cast(num_tensors, tl.int64)
    idx_i64 = tl.cast(dim_idx, tl.int64)
    out_base = out_ptr + idx_i64
    num_tiles = tl.cdiv(outer_i64, BLOCK_SIZE)
    for pid in range(ext.program_id(0), num_tiles, ext.num_programs(0)):
        offsets = tl.cast(pid, tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < outer_i64
        values = tl.load(in_ptr + offsets, mask=mask)
        tl.store(out_base + offsets * k_i64, values, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["outer_size", "inner_size", "num_tensors", "dim_idx"])
def _stack_copy_2d_kernel(
    in_ptr,
    out_ptr,
    outer_size,
    inner_size,
    num_tensors,
    dim_idx,
    BLOCK_O: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    outer_i64 = tl.cast(outer_size, tl.int64)
    inner_i64 = tl.cast(inner_size, tl.int64)
    k_i64 = tl.cast(num_tensors, tl.int64)
    idx_i64 = tl.cast(dim_idx, tl.int64)
    out_row_stride = k_i64 * inner_i64
    out_base = out_ptr + idx_i64 * inner_i64
    n_i_tiles = tl.cdiv(inner_i64, BLOCK_I)
    n_o_tiles = tl.cdiv(outer_i64, BLOCK_O)
    total_tiles = n_o_tiles * n_i_tiles
    o_lanes = tl.arange(0, BLOCK_O)[:, None]
    i_lanes = tl.arange(0, BLOCK_I)[None, :]
    for tile in range(ext.program_id(0), total_tiles, ext.num_programs(0)):
        tile_i64 = tl.cast(tile, tl.int64)
        o_tile = tile_i64 // n_i_tiles
        i_tile = tile_i64 - o_tile * n_i_tiles
        o_offs = o_tile * BLOCK_O + o_lanes
        i_offs = i_tile * BLOCK_I + i_lanes
        mask = (o_offs < outer_i64) & (i_offs < inner_i64)
        src_offs = o_offs * inner_i64 + i_offs
        dst_offs = o_offs * out_row_stride + i_offs
        values = tl.load(in_ptr + src_offs, mask=mask)
        tl.store(out_base + dst_offs, values, mask=mask)


def _validate_stack_args(tensors: Tuple[torch.Tensor, ...], dim: int) -> int:
    if len(tensors) == 0:
        raise RuntimeError("stack expected a non-empty TensorList")

    if isinstance(dim, bool):
        raise TypeError("stack(): argument 'dim' must be int, not bool")
    try:
        dim = operator.index(dim)
    except TypeError as exc:
        raise TypeError(
            f"stack(): argument 'dim' must be int, not {type(dim).__name__}"
        ) from exc

    for i, t in enumerate(tensors):
        if not torch.is_tensor(t):
            raise TypeError(
                f"expected Tensor as element {i} in argument 0, but got {type(t).__name__}"
            )

    inp0 = tensors[0]
    inp0_ndim = inp0.ndim
    if dim < -inp0_ndim - 1 or dim > inp0_ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{-inp0_ndim - 1}, {inp0_ndim}], but got {dim})"
        )

    inp0_shape = list(inp0.shape)
    device = inp0.device
    for i, t in enumerate(tensors[1:], start=1):
        s = list(t.shape)
        if s != inp0_shape:
            raise RuntimeError(
                f"stack expects each tensor to be equal size, but got {inp0_shape} "
                f"at entry 0 and {s} at entry {i}"
            )
        if t.device != device:
            raise RuntimeError(
                "Expected all tensors to be on the same device, but found at least "
                f"two devices, {device} and {t.device}!"
            )

    if dim < 0:
        dim = dim + inp0_ndim + 1
    return dim


def _materialize_input(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Resolve lazy conj/neg views, cast to promoted dtype, and ensure contiguous layout."""
    if t.dtype != dtype:
        return t.to(dtype=dtype).contiguous()
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return t.contiguous()


def _view_for_triton_copy(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Return a BiShengHIR-safe contiguous bit-view and per-element multiplier.

    Ascend BiShengHIR does not natively lower f64/f8/complex/i1 memory ops uniformly,
    so bool/f8/f64/complex tensors are carried as exact integer bit views while the
    caller retains the original dtype tensor.
    """
    dtype = t.dtype
    if dtype == torch.bool or (dtype.itemsize == 1 and dtype.is_floating_point):
        return t.view(torch.uint8), 1
    if dtype in (torch.float64, torch.complex64):
        return t.view(torch.int64), 1
    if hasattr(torch, "complex32") and dtype == torch.complex32:
        return t.view(torch.int32), 1
    if dtype == torch.complex128:
        return torch.view_as_real(t).view(torch.int64), 2
    return t, 1


def _stack_impl(tensors: Tuple[torch.Tensor, ...], norm_dim: int) -> torch.Tensor:
    inp0_shape = list(tensors[0].shape)
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    device = tensors[0].device

    num_tensors = len(tensors)
    out_shape = inp0_shape[:norm_dim] + [num_tensors] + inp0_shape[norm_dim:]
    out = torch.empty(out_shape, dtype=dtype, device=device)
    if out.numel() == 0:
        return out

    out_view, elem_mult = _view_for_triton_copy(out)
    elem_size = out_view.element_size()

    outer = math.prod(inp0_shape[:norm_dim])
    inner = math.prod(inp0_shape[norm_dim:]) * elem_mult
    n_elem = outer * inner

    with torch_device_fn.device(device):
        if outer == 1:
            max_flat = 2048 if elem_size >= 8 else _ASCEND_STACK_MAX_BLOCK_SIZE
            block_size = min(max_flat, triton.next_power_of_2(max(32, n_elem)))
            grid = (_stack_grid_size(triton.cdiv(n_elem, block_size)),)
            for dim_idx, t in enumerate(tensors):
                t_cont = _materialize_input(t, dtype)
                t_view, _ = _view_for_triton_copy(t_cont)
                _stack_copy_flat_kernel[grid](
                    t_view,
                    out_view,
                    n_elem,
                    dim_idx * n_elem,
                    BLOCK_SIZE=block_size,
                )
        elif inner == 1:
            max_lastdim = 512 if elem_size >= 8 else _ASCEND_STACK_LASTDIM_MAX_BLOCK
            block_size = min(max_lastdim, triton.next_power_of_2(max(32, outer)))
            grid = (_stack_grid_size(triton.cdiv(outer, block_size)),)
            for dim_idx, t in enumerate(tensors):
                t_cont = _materialize_input(t, dtype)
                t_view, _ = _view_for_triton_copy(t_cont)
                _stack_copy_lastdim_kernel[grid](
                    t_view,
                    out_view,
                    outer,
                    num_tensors,
                    dim_idx,
                    BLOCK_SIZE=block_size,
                )
        else:
            max_2d = 1024 if elem_size >= 8 else _ASCEND_STACK_2D_MAX_ELEMS
            block_i = min(128 if elem_size >= 8 else 256, triton.next_power_of_2(inner))
            block_o = min(triton.next_power_of_2(outer), max(1, max_2d // block_i), 256)
            total_tiles = triton.cdiv(outer, block_o) * triton.cdiv(inner, block_i)
            grid = (_stack_grid_size(total_tiles),)
            for dim_idx, t in enumerate(tensors):
                t_cont = _materialize_input(t, dtype)
                t_view, _ = _view_for_triton_copy(t_cont)
                _stack_copy_2d_kernel[grid](
                    t_view,
                    out_view,
                    outer,
                    inner,
                    num_tensors,
                    dim_idx,
                    BLOCK_O=block_o,
                    BLOCK_I=block_i,
                )

    return out


class _Stack(torch.autograd.Function):
    """stack backward: each input receives grad_output.select(dim, i) in its dtype."""

    @staticmethod
    def forward(ctx, norm_dim, *tensors):
        ctx.dim = norm_dim
        ctx.num_tensors = len(tensors)
        ctx.input_dtypes = tuple(t.dtype for t in tensors)
        return _stack_impl(tensors, norm_dim)

    @staticmethod
    def backward(ctx, grad_output):
        grads = []
        for i in range(ctx.num_tensors):
            if ctx.needs_input_grad[i + 1]:
                g = grad_output.select(ctx.dim, i)
                target_dtype = ctx.input_dtypes[i]
                if g.dtype != target_dtype:
                    if g.is_complex() and not target_dtype.is_complex:
                        g = g.real
                    g = g.to(target_dtype)
                grads.append(g)
            else:
                grads.append(None)
        return (None,) + tuple(grads)


def stack(
    tensors: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND STACK")
    if isinstance(tensors, torch.Tensor):
        raise TypeError(
            "stack(): argument 'tensors' (position 1) must be tuple of Tensors, not Tensor"
        )
    tensors = tuple(tensors)
    norm_dim = _validate_stack_args(tensors, dim)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _Stack.apply(norm_dim, *tensors)
    return _stack_impl(tensors, norm_dim)


stack.attaches_autograd = True
