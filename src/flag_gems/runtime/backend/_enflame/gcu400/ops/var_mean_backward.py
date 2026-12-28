# Copyright 2026, The FlagOS Contributors.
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
#

"""Backward kernel for ``var_mean``.

Gradient of ``torch.var_mean``: the variance term
``2 * grad_var * (x - mean) / (N - correction)`` plus the mean term
``grad_mean / N``.

There is no standalone ``aten::var_mean_backward`` schema for this gradient, so
``var_mean_backward`` is not a dispatcher entry. It is reached through
``VarMeanFunction``, the autograd bridge of the forward operator in
``flag_gems.ops.var_mean``, and this backend optimises it directly.

The centred difference is formed before the division, exactly like ATen, so a
non-positive ``N - correction`` degenerates to ``+-inf`` (and to ``nan`` for the
element that equals the mean) instead of ``inf - inf``.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils.reduction_helpers import normalize_dims
from flag_gems.utils.variance import variance_center_coordinates, variance_shift

logger = logging.getLogger(__name__)

# Upper bound on the tile one program keeps in flight. Longer reductions loop
# over the row instead of materialising the whole thing in registers.
_MAX_BLOCK = 4096

_MAX_GRID_X = 65535


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _tile(n):
    """Tile width for a reduction of length ``n``.

    The clamp happens *before* the exact-tile test in the callers: testing
    ``block == K`` on the unclamped power of two tagged a row longer than
    ``_MAX_BLOCK`` as ``EXACT``, so the kernel read, summed and stored only the
    first ``_MAX_BLOCK`` elements and left the rest uninitialised.
    """
    return min(_MAX_BLOCK, max(16, _next_pow2(n)))


@triton.jit
def _vm_bwd_coefficients(
    gv, gm, N, NVAR, correction: tl.constexpr, ACC64: tl.constexpr
):
    # An untyped Python float argument would round correction to fp32 at launch.
    dtype: tl.constexpr = tl.float64 if ACC64 else tl.float32
    gv = gv.to(dtype)
    gm = gm.to(dtype)
    n = tl.full((), N, dtype)
    nvar = tl.full((), NVAR, dtype)
    dof = nvar - tl.full((), correction, dtype)
    return gv, (2.0 * gv) / dof, gm / n


@triton.jit
def _vm_bwd_row_kernel(
    x_ptr,
    out_ptr,
    gv_ptr,
    gm_ptr,
    N,
    NVAR,
    NROWS,
    correction: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT: tl.constexpr,
    I64: tl.constexpr,
    ACC64: tl.constexpr,
    DEGEN: tl.constexpr,
):
    """One contiguous reduction row per program.

    ``EXACT`` means ``BLOCK_K == N``: the tile needs no mask. It is only ever
    set when the tile really covers the whole row.

    ``DEGEN`` selects ATen's ``dof <= 0`` full-reduction formula
    ``grad_var * where(x == mean, nan, inf)``, which drops the mean term.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    et = out_ptr.dtype.element_ty

    for row in tl.range(pid, NROWS, num_progs):
        if I64:
            base = row.to(tl.int64) * N
        else:
            base = row * N

        gv, a, c0 = _vm_bwd_coefficients(
            tl.load(gv_ptr + row), tl.load(gm_ptr + row), N, NVAR, correction, ACC64
        )

        # Keep the mean in coordinates relative to a safe row origin.
        # Reconstructing the rounded absolute FP32 mean loses the residual
        # that the variance gradient needs for a large common offset.
        raw_origin = tl.load(x_ptr + base)
        origin = raw_origin.to(tl.float64) if ACC64 else raw_origin.to(tl.float32)
        if DEGEN:
            # Preserve ATen's existing nonpositive-dof equality convention.
            origin = tl.full((), 0.0, tl.float64 if ACC64 else tl.float32)
        else:
            origin = variance_shift(origin)
        if EXACT:
            cols = tl.arange(0, BLOCK_K)
            raw = tl.load(x_ptr + base + cols)
            raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            x = raw_x - origin
            offset_mean = tl.sum(x, 0) / N
            if not DEGEN:
                origin, offset_mean = variance_center_coordinates(
                    origin, offset_mean, tl.sum(raw_x, 0) / N
                )
                x = raw_x - origin
            if DEGEN:
                res = gv * tl.where(x == offset_mean, float("nan"), float("inf"))
            else:
                res = a * (x - offset_mean) + c0
            tl.store(out_ptr + base + cols, res.to(et))
        else:
            if ACC64:
                acc = tl.zeros([BLOCK_K], dtype=tl.float64)
            else:
                acc = tl.zeros([BLOCK_K], dtype=tl.float32)
            if not DEGEN:
                direct_acc = tl.zeros(
                    [BLOCK_K], dtype=tl.float64 if ACC64 else tl.float32
                )
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                raw = tl.load(x_ptr + base + cols, mask=cols < N, other=0.0)
                raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
                acc = acc + tl.where(cols < N, raw_x - origin, 0.0)
                if not DEGEN:
                    direct_acc = direct_acc + tl.where(cols < N, raw_x, 0.0)
            offset_mean = tl.sum(acc, 0) / N
            if not DEGEN:
                origin, offset_mean = variance_center_coordinates(
                    origin, offset_mean, tl.sum(direct_acc, 0) / N
                )
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < N
                raw = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
                x = (raw.to(tl.float64) if ACC64 else raw.to(tl.float32)) - origin
                if DEGEN:
                    res = gv * tl.where(x == offset_mean, float("nan"), float("inf"))
                else:
                    res = a * (x - offset_mean) + c0
                tl.store(out_ptr + base + cols, res.to(et), mask=mask)


@triton.jit
def _vm_bwd_gen_kernel(
    x_ptr,
    out_ptr,
    gv_ptr,
    gm_ptr,
    N,
    NVAR,
    NGROUPS,
    correction: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NKEEP: tl.constexpr,
    NRED: tl.constexpr,
    KEEP_SHAPE: tl.constexpr,
    KEEP_STRIDE: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDE: tl.constexpr,
    ACC64: tl.constexpr,
    DEGEN: tl.constexpr,
):
    """One kept-axis group per program, any stride pattern."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    et = out_ptr.dtype.element_ty

    for j in tl.range(pid, NGROUPS, num_progs):
        gv, a, c0 = _vm_bwd_coefficients(
            tl.load(gv_ptr + j), tl.load(gm_ptr + j), N, NVAR, correction, ACC64
        )

        # Flat offset of this group's first element. KEEP_SHAPE/KEEP_STRIDE are
        # supplied reversed (last kept axis first) so this row-major decode picks
        # the same group ordering as grad_var's layout.
        base = 0
        rem = j
        for i in tl.static_range(NKEEP):
            s = KEEP_SHAPE[i]
            st = KEEP_STRIDE[i]
            base = base + (rem % s).to(tl.int64) * st
            rem = rem // s

        # Keep the mean in coordinates relative to a safe row origin.
        # Reconstructing the rounded absolute FP32 mean loses the residual
        # that the variance gradient needs for a large common offset.
        raw_origin = tl.load(x_ptr + base)
        origin = raw_origin.to(tl.float64) if ACC64 else raw_origin.to(tl.float32)
        if DEGEN:
            # Preserve ATen's existing nonpositive-dof equality convention.
            origin = tl.full((), 0.0, tl.float64 if ACC64 else tl.float32)
        else:
            origin = variance_shift(origin)
        if ACC64:
            acc = tl.zeros([BLOCK_K], dtype=tl.float64)
        else:
            acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        if not DEGEN:
            direct_acc = tl.zeros([BLOCK_K], dtype=tl.float64 if ACC64 else tl.float32)
        for k0 in range(0, N, BLOCK_K):
            t = k0 + tl.arange(0, BLOCK_K)
            rt = t
            off = base + tl.zeros([BLOCK_K], dtype=tl.int64)
            for i in tl.static_range(NRED):
                s = RED_SHAPE[i]
                st = RED_STRIDE[i]
                off = off + (rt % s).to(tl.int64) * st
                rt = rt // s
            raw = tl.load(x_ptr + off, mask=t < N, other=0.0)
            raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            acc = acc + tl.where(t < N, raw_x - origin, 0.0)
            if not DEGEN:
                direct_acc = direct_acc + tl.where(t < N, raw_x, 0.0)

        offset_mean = tl.sum(acc, 0) / N
        if not DEGEN:
            origin, offset_mean = variance_center_coordinates(
                origin, offset_mean, tl.sum(direct_acc, 0) / N
            )

        for k0 in range(0, N, BLOCK_K):
            t = k0 + tl.arange(0, BLOCK_K)
            rt = t
            off = base + tl.zeros([BLOCK_K], dtype=tl.int64)
            for i in tl.static_range(NRED):
                s = RED_SHAPE[i]
                st = RED_STRIDE[i]
                off = off + (rt % s).to(tl.int64) * st
                rt = rt // s
            m = t < N
            raw = tl.load(x_ptr + off, mask=m, other=0.0)
            xv = (raw.to(tl.float64) if ACC64 else raw.to(tl.float32)) - origin
            if DEGEN:
                res = gv * tl.where(xv == offset_mean, float("nan"), float("inf"))
            else:
                res = a * (xv - offset_mean) + c0
            tl.store(out_ptr + off, res.to(et), mask=m)


def var_mean_backward(
    grad_var: torch.Tensor,
    grad_mean: torch.Tensor,
    self: torch.Tensor,
    dim=None,
    correction: float = 1.0,
    keepdim: bool = False,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 VAR_MEAN_BACKWARD")
    x = self
    ndim = x.ndim
    shape = list(x.shape)

    # Keep ATen's separate variance extent for an empty explicit axis list.
    nvar = 1 if isinstance(dim, (tuple, list)) and not dim else None
    red = sorted(normalize_dims(x, dim))
    full_reduction = dim is None or ndim == 0
    red_set = set(red)
    keep = [d for d in range(ndim) if d not in red_set]

    N = 1
    for d in red:
        N *= shape[d]
    nvar_val = N if nvar is None else nvar

    out = torch.empty_like(x)
    if out.numel() == 0:
        return out
    # ``reshape(-1)`` of a broadcast (stride-0) upstream gradient keeps stride 0,
    # so a flat read of it returns the *first* element for every group and walks
    # past the end of its one-element storage. Materialise any non-dense upstream
    # tensor first, so the flat read follows its real layout.
    gv = grad_var.contiguous().reshape(-1)
    gm = grad_mean.contiguous().reshape(-1)

    # ``correction=None`` is ``torch.var_mean``'s default and ATen reads it as the
    # legacy ``unbiased=True`` (``correction=1``).
    corr = 1.0 if correction is None else float(correction)
    # fp64 inputs keep fp64 accumulation; every other dtype accumulates in fp32.
    acc64 = x.dtype == torch.float64

    # ATen's autograd takes ``dof = N - correction`` from the *reduction extent*
    # and, when ``dof <= 0`` on a full reduction, returns
    # ``grad_var * where(x == mean, nan, inf)`` without the mean term. An explicit
    # ``dim`` instead keeps the regular formula with the signed infinities that
    # IEEE division by a non-positive denominator produces.
    degen = full_reduction and (nvar_val - corr) <= 0

    # The general kernel walks the input *and* writes the output with ``x``'s
    # strides, which is only valid when ``empty_like`` reproduced that exact
    # layout. It does for a dense permutation (transpose/permute keep their
    # memory format), but a view with holes (``x[:, ::2]``) or a broadcast axis
    # (``expand``, stride 0) gets a *contiguous* output, so the stores would land
    # at the input's offsets -- leaving every other element at the ``empty_like``
    # fill and, for a step > 1 slice along the leading axis, past the end of
    # ``out``. Densify those layouts; a dense contiguous copy then agrees with
    # the contiguous gradient ATen returns for exactly these inputs.
    if x.stride() != out.stride():
        x = x.contiguous()
        out = torch.empty_like(x)

    # Trailing contiguous reduction -> single fused row kernel, no copies.
    p = len(red)
    if x.is_contiguous() and red == list(range(ndim - p, ndim)):
        block = _tile(N)
        rows = out.numel() // N
        _vm_bwd_row_kernel[(min(rows, _MAX_GRID_X),)](
            x,
            out,
            gv,
            gm,
            N,
            nvar_val,
            rows,
            corr,
            BLOCK_K=block,
            EXACT=block == N,  # unmasked tile must match the row length exactly
            I64=bool(out.numel() >= 2**31),
            ACC64=acc64,
            DEGEN=degen,
            num_warps=4,
        )
        return out

    # Reversed so the kernel's forward (row-major) decode matches grad_var's
    # group ordering.
    keep_shape = tuple(shape[d] for d in reversed(keep))
    keep_stride = tuple(x.stride(d) for d in reversed(keep))
    red_shape = tuple(shape[d] for d in red)
    red_stride = tuple(x.stride(d) for d in red)

    groups = out.numel() // N
    _vm_bwd_gen_kernel[(min(groups, _MAX_GRID_X),)](
        x,
        out,
        gv,
        gm,
        N,
        nvar_val,
        groups,
        corr,
        BLOCK_K=_tile(N) if N <= 1024 else 1024,
        NKEEP=len(keep),
        NRED=len(red),
        KEEP_SHAPE=keep_shape,
        KEEP_STRIDE=keep_stride,
        RED_SHAPE=red_shape,
        RED_STRIDE=red_stride,
        ACC64=acc64,
        DEGEN=degen,
        num_warps=4,
    )
    return out
