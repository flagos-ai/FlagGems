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
"""Backward kernel for ``copysign``: ``grad_output * sign(self) * sign(other)``.

There is no ``aten::copysign_backward`` operator, so this kernel is not
registered with the dispatcher. It is reached through the autograd of the
forward ``flag_gems.copysign`` (see ``CopysignFunction`` in
``flag_gems.ops.copysign``).
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _neg_sign(x, BITWIDTH: tl.constexpr):
    """True sign bit of x, including -0.0 (float `< 0` compares cannot see it)."""
    if BITWIDTH == 16:
        return x.to(tl.int16, bitcast=True) < 0
    elif BITWIDTH == 32:
        return x.to(tl.int32, bitcast=True) < 0
    else:
        return x.to(tl.int64, bitcast=True) < 0


@triton.jit
def _bwd_expr(g, s, flip):
    # torch.copysign autograd: grad * sign(self) * signbit(other); 0 where self == 0.
    r = tl.where(flip, -g, g)
    r = tl.where(s == 0, 0.0, r)
    r = tl.where(s != s, s, r)
    return r


@triton.autotune(
    configs=runtime.get_tuned_config("_copysign_backward"),
    key=["n_elem", "SCALAR_OTHER", "OTHER_NEG", "BITWIDTH", "IDX64"],
)
@triton.jit
def _copysign_bwd_flat(
    g_ptr,
    s_ptr,
    o_ptr,
    out_ptr,
    n_elem,
    SCALAR_OTHER: tl.constexpr,
    OTHER_NEG: tl.constexpr,
    BITWIDTH: tl.constexpr,
    IDX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # The launcher caps grid.x at 65535, so one program can cover several BLOCKs.
    for tile_id in tl.range(pid, tl.cdiv(n_elem, BLOCK), tl.num_programs(0)):
        if IDX64:
            offs = tile_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        else:
            offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        # All base pointers come from torch allocations and every program starts at a
        # BLOCK multiple, so the offsets are contiguous and BLOCK-aligned. Stating it
        # explicitly lets the compiler emit the widest vectorized accesses instead of
        # conservatively proving alignment under the mask.
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)

        g = tl.load(g_ptr + offs, mask=mask)
        s = tl.load(s_ptr + offs, mask=mask)
        s_neg = _neg_sign(s, BITWIDTH)

        if SCALAR_OTHER:
            flip = s_neg != OTHER_NEG
        else:
            b = tl.load(o_ptr + offs, mask=mask)
            flip = s_neg != _neg_sign(b, BITWIDTH)

        tl.store(out_ptr + offs, _bwd_expr(g, s, flip), mask=mask)


@triton.jit
def _copysign_bwd_generic(
    g_ptr,
    s_ptr,
    o_ptr,
    out_ptr,
    n_elem,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    gs0,
    gs1,
    gs2,
    gs3,
    gs4,
    gs5,
    gs6,
    gs7,
    ss0,
    ss1,
    ss2,
    ss3,
    ss4,
    ss5,
    ss6,
    ss7,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    os6,
    os7,
    SCALAR_OTHER: tl.constexpr,
    OTHER_NEG: tl.constexpr,
    BITWIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Broadcast / non-contiguous path.

    Dimension 0 here is the INNERMOST (fastest-varying) dimension of the output;
    `run()` reverses the shape/strides before launching, so this straight-line
    decomposition is row-major. Kept free of Python list indexing so it traces.
    """
    pid = tl.program_id(0)
    for tile_id in tl.range(pid, tl.cdiv(n_elem, BLOCK), tl.num_programs(0)):
        idx = tile_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elem

        rem0 = idx
        c0 = rem0 % d0
        rem1 = rem0 // d0
        c1 = rem1 % d1
        rem2 = rem1 // d1
        c2 = rem2 % d2
        rem3 = rem2 // d2
        c3 = rem3 % d3
        rem4 = rem3 // d3
        c4 = rem4 % d4
        rem5 = rem4 // d4
        c5 = rem5 % d5
        rem6 = rem5 // d5
        c6 = rem6 % d6
        c7 = (rem6 // d6) % d7

        g_off = (
            c0 * gs0
            + c1 * gs1
            + c2 * gs2
            + c3 * gs3
            + c4 * gs4
            + c5 * gs5
            + c6 * gs6
            + c7 * gs7
        )
        s_off = (
            c0 * ss0
            + c1 * ss1
            + c2 * ss2
            + c3 * ss3
            + c4 * ss4
            + c5 * ss5
            + c6 * ss6
            + c7 * ss7
        )
        o_off = (
            c0 * os0
            + c1 * os1
            + c2 * os2
            + c3 * os3
            + c4 * os4
            + c5 * os5
            + c6 * os6
            + c7 * os7
        )

        g = tl.load(g_ptr + g_off, mask=mask)
        s = tl.load(s_ptr + s_off, mask=mask)
        s_neg = _neg_sign(s, BITWIDTH)

        if SCALAR_OTHER:
            flip = s_neg != OTHER_NEG
        else:
            b = tl.load(o_ptr + o_off, mask=mask)
            flip = s_neg != _neg_sign(b, BITWIDTH)

        tl.store(out_ptr + idx, _bwd_expr(g, s, flip), mask=mask)


# Tile size for the generic (non-contiguous) fallback path. It has no autotune
# because irregular strides make BLOCK sweep benefits negligible; 1024 keeps
# four 128-bit vector loads in flight per warp.
_BLOCK = 1024
# Highest tensor rank the generic (non-contiguous) path handles. Matches the
# 8-dim ceiling used by the other Gems elementwise fallbacks.
_MAXDIM = 8
_INT32_LIMIT = 2**31
_MAX_GRID = 65535


def _broadcast_shapes(*shapes):
    """Shape-only broadcast (metadata, no tensor work)."""
    ndim = max((len(s) for s in shapes), default=0)
    padded = [[1] * (ndim - len(s)) + list(s) for s in shapes]
    result = []
    for dims in zip(*padded):
        size = 1
        for d in dims:
            if d == 1:
                continue
            if size == 1:
                size = d
            elif d != size:
                raise RuntimeError(
                    "shape mismatch: objects cannot be broadcast to a single shape"
                )
        result.append(size)
    return tuple(result)


def _bitwidth(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return 16
    if dtype == torch.float32:
        return 32
    return 64


def _aligned_strides(t, ndim):
    """Strides of `t` aligned to `ndim` output dims, 0 where broadcast."""
    off = ndim - t.dim()
    st = t.stride()
    res = []
    for i in range(ndim):
        j = i - off
        if j < 0 or t.shape[j] == 1:
            res.append(0)
        else:
            res.append(st[j])
    return res


def copysign_backward(grad_output, self, other):
    """Gradient of ``copysign`` w.r.t. ``self``.

    ``grad_output * sign(self) * sign(other)``, with the sign of ``other`` read
    from its sign bit so ``-0.0`` counts as negative. ``sign(self)`` is zero at
    both zeros. ``other`` may be a tensor or a Python scalar.
    """
    logger.debug("GEMS_ENFLAME_GCU400 COPYSIGN_BACKWARD")
    if isinstance(other, torch.Tensor):
        other_t = other
        other_neg = False
        out_shape = _broadcast_shapes(grad_output.shape, self.shape, other.shape)
    else:
        other_t = None
        other_neg = math.copysign(1.0, float(other)) < 0.0
        out_shape = _broadcast_shapes(grad_output.shape, self.shape)

    out = torch.empty(out_shape, dtype=self.dtype, device=self.device)
    n = out.numel()
    if n == 0:
        return out

    bw = _bitwidth(self.dtype)
    use_scalar = other_t is None

    if (
        grad_output.shape == out_shape
        and self.shape == out_shape
        and grad_output.is_contiguous()
        and self.is_contiguous()
        and (use_scalar or (other_t.shape == out_shape and other_t.is_contiguous()))
    ):
        with torch_device_fn.device(self.device):
            _copysign_bwd_flat[
                lambda meta: (min(triton.cdiv(n, meta["BLOCK"]), _MAX_GRID),)
            ](
                grad_output,
                self,
                grad_output if use_scalar else other_t,
                out,
                n,
                SCALAR_OTHER=use_scalar,
                OTHER_NEG=other_neg,
                BITWIDTH=bw,
                IDX64=n >= _INT32_LIMIT,
            )
        return out

    ndim = len(out_shape)
    if ndim > _MAXDIM:
        raise ValueError("copysign_backward supports rank <= 8")

    # Reverse to innermost-first so the kernel's ascending loop is row-major.
    dims = list(out_shape)[::-1] + [1] * (_MAXDIM - ndim)
    g_st = _aligned_strides(grad_output, ndim)[::-1] + [0] * (_MAXDIM - ndim)
    s_st = _aligned_strides(self, ndim)[::-1] + [0] * (_MAXDIM - ndim)
    if use_scalar:
        o_st = [0] * _MAXDIM
        o_arg = grad_output
    else:
        o_st = _aligned_strides(other_t, ndim)[::-1] + [0] * (_MAXDIM - ndim)
        o_arg = other_t

    with torch_device_fn.device(self.device):
        _copysign_bwd_generic[(min(triton.cdiv(n, _BLOCK), _MAX_GRID),)](
            grad_output,
            self,
            o_arg,
            out,
            n,
            *dims,
            *g_st,
            *s_st,
            *o_st,
            SCALAR_OTHER=use_scalar,
            OTHER_NEG=other_neg,
            BITWIDTH=bw,
            BLOCK=_BLOCK,
            num_warps=4,
        )
    return out
