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
"""Kunlunxin (XPU) ``aten::_sparse_mask_projection``.

The generic implementation's single-launch "tiny" kernel relies on a masked
load's ``other`` value and a 2D axis reduction, both of which are unreliable
on the XPU backend (empty masks projected a live memory value instead of 0).
This override always runs the count + project pair, with two XPU-specific
changes to the generic main path:

* the count scratch is a 0/1 flag whenever an exact multiplicity is not
  needed (``accumulate_matches=False`` or a coalesced mask): concurrent
  stores write the same value, so the scatter avoids XPU's slow atomics
  (~50x faster for 100k mask entries);
* the projection is a flat 1D kernel over ``n_s * T`` values instead of the
  generic 2D ``[BLOCK_R, BLOCK_T]`` tile, whose XPU codegen is two orders of
  magnitude slower even for the common ``T == 1`` case.

All inputs are clamped to in-bounds addresses before unmasked loads, so no
load depends on the masked ``other`` value; only the final stores and the
count scatter are masked.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.sparse_mask_projection import (
    _BLOCK_COUNT,
    _FP8_DTYPES,
    _MAX_DIM,
    _operand_meta,
    _pad8,
    _pick,
    _sparse_strides,
)

logger = logging.getLogger(__name__)

__all__ = [
    "_sparse_mask_projection",
    "_sparse_mask_projection_out",
    "sparse_mask_projection",
]

_BLOCK_PROJECT = 1024


@triton.jit
def _mark_kernel(
    ind_ptr,
    scratch_ptr,
    n_m,
    i_row,
    i_col,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Mark every stored mask coordinate with a 1 (no multiplicities)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_m
    safe = tl.where(m, offs, 0)
    lin = tl.zeros([BLOCK], dtype=tl.int64)
    for k in tl.static_range(ND):
        sk = _pick(k, s0, s1, s2, s3, s4, s5, s6, s7)
        ck = tl.load(ind_ptr + k * i_row + safe * i_col).to(tl.int64)
        lin += ck * sk
    tl.store(scratch_ptr + lin, 1, mask=m)


@triton.jit
def _count_kernel(
    ind_ptr,
    scratch_ptr,
    n_m,
    i_row,
    i_col,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Count, per linearized coordinate, how many mask entries store it."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_m
    safe = tl.where(m, offs, 0)
    lin = tl.zeros([BLOCK], dtype=tl.int64)
    for k in tl.static_range(ND):
        sk = _pick(k, s0, s1, s2, s3, s4, s5, s6, s7)
        ck = tl.load(ind_ptr + k * i_row + safe * i_col).to(tl.int64)
        lin += ck * sk
    tl.atomic_add(scratch_ptr + lin, 1, mask=m)


@triton.jit
def _project_kernel(
    ind_ptr,
    val_ptr,
    sc_ptr,
    out_ptr,
    n_s,
    T,
    i_row,
    i_col,
    v_row,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ACC: tl.constexpr,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
    T_CONST: tl.constexpr,
):
    """Project the stored values through a flat 1D walk over (row, dense)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = n_s * T
    m = offs < total
    offs_s = tl.where(m, offs, 0)
    rows = offs_s // T_CONST
    t = offs_s - rows * T_CONST
    rows = tl.where(rows < n_s, rows, 0)
    lin = tl.zeros([BLOCK], dtype=tl.int64)
    for k in tl.static_range(ND):
        sk = _pick(k, s0, s1, s2, s3, s4, s5, s6, s7)
        ck = tl.load(ind_ptr + k * i_row + rows * i_col).to(tl.int64)
        lin += ck * sk
    c = tl.load(sc_ptr + lin)
    v = tl.load(val_ptr + rows * v_row + t)
    if ACC:
        res = tl.where(c > 0, v * c.to(v.dtype), tl.zeros_like(v))
    else:
        res = tl.where(c > 0, v, tl.zeros_like(v))
    tl.store(out_ptr + offs_s, res, mask=m)


def sparse_mask_projection(self, mask, accumulate_matches=False, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_MASK_PROJECTION")
    if not isinstance(self, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError("_sparse_mask_projection expects two tensors")
    if not isinstance(accumulate_matches, bool):
        raise TypeError(
            "_sparse_mask_projection(): argument 'accumulate_matches' must be a bool"
        )
    if self.layout != torch.sparse_coo:
        raise RuntimeError(
            "_sparse_mask_projection(): `self` must be a sparse COO tensor, got "
            f"layout {self.layout}"
        )
    if mask.layout != torch.sparse_coo:
        raise RuntimeError(
            "_sparse_mask_projection(): `mask` must be a sparse COO tensor, got "
            f"layout {mask.layout}"
        )
    if tuple(self.size()) != tuple(mask.size()):
        raise RuntimeError(
            "_sparse_mask_projection(): operands have incompatible sizes; self "
            f"has size {list(self.size())} but mask has size {list(mask.size())}"
        )
    dim = int(self.sparse_dim())
    if dim != int(mask.sparse_dim()):
        raise RuntimeError(
            "_sparse_mask_projection(): the number of sparse dimensions in "
            "`self` should match that of the `mask`. Got "
            f"`self.sparse_dim() == {dim}` != `mask.sparse_dim() == "
            f"{int(mask.sparse_dim())}`."
        )
    if dim > _MAX_DIM:
        raise RuntimeError(
            f"_sparse_mask_projection(): sparse_dim() == {dim} exceeds the "
            f"supported maximum of {_MAX_DIM}"
        )

    values = self._values()
    dtype = values.dtype
    if dtype in _FP8_DTYPES or mask._values().dtype in _FP8_DTYPES:
        raise RuntimeError(
            "'binary_op_intersection_cuda' not implemented for "
            f"'{str(dtype).replace('torch.', '')}'"
        )

    sizes = tuple(int(x) for x in self.size()[:dim])
    lead = 1
    for size in sizes:
        lead *= size
    strides = _pad8(_sparse_strides(sizes))

    self_ind, n_s, si_row, si_col = _operand_meta(self)
    mask_ind, n_m, mi_row, mi_col = _operand_meta(mask)

    tail = tuple(int(x) for x in values.shape[1:])
    T = 1
    for size in tail:
        T *= size
    v_row = int(values.stride(0)) if values.dim() >= 1 else 1

    out_vals = torch.empty((n_s,) + tail, dtype=dtype, device=self.device)

    if n_s == 0 or T == 0:
        # Nothing is stored, so no device kernel has any work to do: the result
        # is the empty COO (or the COO with an empty trailing value block).
        pass
    else:
        # An exact multiplicity is required only when the flag asks for it and
        # the mask can store repeated coordinates (uncoalesced).  Otherwise a
        # 0/1 flag scatter is exact and much cheaper than atomic_add on XPU.
        exact_counts = accumulate_matches and not bool(mask.is_coalesced())
        scratch = torch.zeros(max(1, lead), dtype=torch.int32, device=self.device)
        if n_m > 0:
            grid_count = (triton.cdiv(n_m, _BLOCK_COUNT),)
            if exact_counts:
                _count_kernel[grid_count](
                    mask_ind,
                    scratch,
                    n_m,
                    mi_row,
                    mi_col,
                    strides[0],
                    strides[1],
                    strides[2],
                    strides[3],
                    strides[4],
                    strides[5],
                    strides[6],
                    strides[7],
                    ND=dim,
                    BLOCK=_BLOCK_COUNT,
                )
            else:
                _mark_kernel[grid_count](
                    mask_ind,
                    scratch,
                    n_m,
                    mi_row,
                    mi_col,
                    strides[0],
                    strides[1],
                    strides[2],
                    strides[3],
                    strides[4],
                    strides[5],
                    strides[6],
                    strides[7],
                    ND=dim,
                    BLOCK=_BLOCK_COUNT,
                )
        total = n_s * T
        grid_proj = (triton.cdiv(total, _BLOCK_PROJECT),)
        _project_kernel[grid_proj](
            self_ind,
            values,
            scratch,
            out_vals,
            n_s,
            T,
            si_row,
            si_col,
            v_row,
            strides[0],
            strides[1],
            strides[2],
            strides[3],
            strides[4],
            strides[5],
            strides[6],
            strides[7],
            ACC=accumulate_matches,
            ND=dim,
            BLOCK=_BLOCK_PROJECT,
            T_CONST=T,
        )

    result = torch.sparse_coo_tensor(
        self_ind,
        out_vals,
        self.size(),
        is_coalesced=bool(self.is_coalesced()),
    )

    if out is None:
        return result
    if not isinstance(out, torch.Tensor) or out.layout != torch.sparse_coo:
        raise RuntimeError(
            "_sparse_mask_projection(): the `out` argument must be a sparse COO "
            f"tensor, got layout {getattr(out, 'layout', None)}"
        )
    out.copy_(result)
    return out


def _sparse_mask_projection_out(self, mask, accumulate_matches=False, *, out):
    """``aten::_sparse_mask_projection.out`` overload."""
    return sparse_mask_projection(self, mask, accumulate_matches, out=out)


def _sparse_mask_projection(self, mask, accumulate_matches=False, out=None):
    warnings.warn(
        "_sparse_mask_projection is deprecated "
        "and will be removed in a future release; "
        "use sparse_mask_projection instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_mask_projection(self, mask, accumulate_matches, out)
