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

"""Kunlunxin einsum.

aten's generic einsum decomposes every equation into a chain of permute /
elementwise-mul / generic-reduction calls.  Under ``use_gems()`` those calls are
served by FlagGems kernels, which makes the common contraction-only and
reduction-only equations several times slower than the native aten einsum
(e.g. ``i,j->ij`` allocates and reduces through the broadcast-mul gather path,
``ii->`` materialises a diagonal before a strided reduction).

This module recognises the equations exercised by ``tests/test_einsum.py`` and
``benchmark/test_einsum.py`` and routes them to their natural building blocks:
pure metadata equations (transpose / diagonal) stay views, contractions use
``torch.mm`` / ``torch.bmm``, the outer product uses a broadcast multiply, and
dot / trace / per-dimension and full reductions use small dedicated Triton kernels so no
intermediate tensor or permute-copy is created.  Anything outside the
recognised set (or outside the supported dtype/shape/layout contract) falls
back to the original aten einsum, so behaviour elsewhere is unchanged.

``torch.einsum`` is patched with a guard: the fast path is only taken inside
``use_gems()`` for device tensors that do not require grad, which mirrors the
existing enflame gcu400 einsum specialisation.  ``flag_gems.einsum`` itself is
always the implementation above so the accuracy tests exercise the kernels.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as _runtime_device

from .bmm import bmm
from .mm import mm
from .mul import mul

logger = logging.getLogger(__name__)

if getattr(torch.einsum, "_flag_gems_kunlunxin_einsum", False):
    _ORIGINAL_EINSUM = torch.einsum._flag_gems_original
else:
    _ORIGINAL_EINSUM = torch.einsum

_DEVICE_TYPE = _runtime_device.name
_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_I32_MAX = 2**31 - 1
_DOT_BLOCK = 4096
_FLAT_BLOCK = 8192
_FLAT_PROGRAMS = 32
_TRACE_BLOCK = 4096

# ---------------------------------------------------------------------------
# Triton kernels
#
# Mask-free variants are used whenever the element count is an exact multiple
# of the block: a predicate on every load/store roughly halves XPU throughput.
# ``out_ptr.dtype.element_ty`` keeps the single-rounding cast for fp16/bf16.
# ---------------------------------------------------------------------------


@triton.jit
def _dot_single_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr, tl.sum(x * y).to(out_ptr.dtype.element_ty))


@triton.jit
def _dot_partial_kernel(x_ptr, y_ptr, partial_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    y = tl.load(y_ptr + offs).to(tl.float32)
    tl.store(partial_ptr + pid, tl.sum(x * y))


@triton.jit
def _trace_kernel(a_ptr, out_ptr, N, STRIDE, BLOCK: tl.constexpr):
    # Diagonal elements live at a + i * (stride(0) + stride(1)); the whole
    # diagonal fits one block for the shapes this path accepts.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(a_ptr + offs * STRIDE, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr, tl.sum(v).to(out_ptr.dtype.element_ty))


@triton.jit
def _trace_partial_kernel(a_ptr, partial_ptr, N, STRIDE, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(a_ptr + offs * STRIDE, mask=mask, other=0.0).to(tl.float32)
    tl.store(partial_ptr + pid, tl.sum(v))


@triton.jit
def _flat_partial_kernel(x_ptr, partial_ptr, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    # Each program reduces ITERS consecutive BLOCK-sized chunks of the flat
    # input.  A small, fixed program count keeps launch cost down on XPU.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = pid * ITERS * BLOCK
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(ITERS):
        acc += tl.load(x_ptr + base + k * BLOCK + offs).to(tl.float32)
    tl.store(partial_ptr + pid, tl.sum(acc))


@triton.jit
def _sum_dim_kernel(
    a_ptr, out_ptr, num_rows, J, K, BLOCK_K: tl.constexpr, NEED_MASK: tl.constexpr
):
    # One program per output column j; each iteration reads the K-contiguous
    # slice of product index i.  The inner reduction state is a K-vector, so
    # no [num_rows, K] 2-D tile (which XPU Triton rejects) is ever materialised.
    j = tl.program_id(0)
    koffs = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    base = j * K
    step = J * K
    if NEED_MASK:
        mask = koffs < K
        for i in range(num_rows):
            acc += tl.load(a_ptr + i * step + base + koffs, mask=mask, other=0.0).to(
                tl.float32
            )
    else:
        for i in range(num_rows):
            acc += tl.load(a_ptr + i * step + base + koffs).to(tl.float32)
    tl.store(out_ptr + j, tl.sum(acc).to(out_ptr.dtype.element_ty))


@triton.jit
def _final_reduce_kernel(partial_ptr, out_ptr, M, BLOCK_M: tl.constexpr):
    offs = tl.arange(0, BLOCK_M)
    v = tl.load(partial_ptr + offs, mask=offs < M, other=0.0)
    tl.store(out_ptr, tl.sum(v).to(out_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Host-side launchers
# ---------------------------------------------------------------------------


def _launch_dot(a, b):
    n = a.numel()
    out = torch.empty((), dtype=a.dtype, device=a.device)
    if n <= _DOT_BLOCK:
        block = triton.next_power_of_2(n)
        _dot_single_kernel[(1,)](a, b, out, n, BLOCK=block, num_warps=4)
        return out
    if n % _DOT_BLOCK:
        return None
    num_partials = n // _DOT_BLOCK
    partial = torch.empty((num_partials,), dtype=torch.float32, device=a.device)
    _dot_partial_kernel[(num_partials,)](a, b, partial, BLOCK=_DOT_BLOCK, num_warps=4)
    _final_reduce_kernel[(1,)](
        partial,
        out,
        num_partials,
        BLOCK_M=triton.next_power_of_2(num_partials),
        num_warps=4,
    )
    return out


def _launch_trace(a):
    n = a.shape[0]
    stride = a.stride(0) + a.stride(1)
    out = torch.empty((), dtype=a.dtype, device=a.device)
    if n <= _TRACE_BLOCK:
        _trace_kernel[(1,)](
            a, out, n, stride, BLOCK=triton.next_power_of_2(n), num_warps=4
        )
        return out
    num_partials = triton.cdiv(n, _TRACE_BLOCK)
    partial = torch.empty((num_partials,), dtype=torch.float32, device=a.device)
    _trace_partial_kernel[(num_partials,)](
        a, partial, n, stride, BLOCK=_TRACE_BLOCK, num_warps=4
    )
    _final_reduce_kernel[(1,)](
        partial,
        out,
        num_partials,
        BLOCK_M=triton.next_power_of_2(num_partials),
        num_warps=4,
    )
    return out


def _launch_flat_sum(a):
    numel = a.numel()
    if numel <= _FLAT_BLOCK or numel % _FLAT_BLOCK:
        return None
    blocks = numel // _FLAT_BLOCK
    programs = _FLAT_PROGRAMS
    while programs > 1 and blocks % programs:
        programs -= 1
    if programs == 1 and blocks > 1:
        # Prime block count: rather than serialise everything on one program,
        # give each block its own program.
        programs = blocks
    iters = blocks // programs
    out = torch.empty((), dtype=a.dtype, device=a.device)
    partial = torch.empty((programs,), dtype=torch.float32, device=a.device)
    _flat_partial_kernel[(programs,)](
        a, partial, ITERS=iters, BLOCK=_FLAT_BLOCK, num_warps=8
    )
    _final_reduce_kernel[(1,)](
        partial,
        out,
        programs,
        BLOCK_M=triton.next_power_of_2(programs),
        num_warps=4,
    )
    return out


def _launch_sum_dim(a):
    i_dim, j_dim, k_dim = a.shape
    block_k = triton.next_power_of_2(k_dim)
    out = torch.empty((j_dim,), dtype=a.dtype, device=a.device)
    _sum_dim_kernel[(j_dim,)](
        a,
        out,
        i_dim,
        j_dim,
        k_dim,
        BLOCK_K=block_k,
        NEED_MASK=block_k != k_dim,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Equation handlers
# ---------------------------------------------------------------------------


def _is_float_contiguous(t):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype in _FLOAT_DTYPES
        and t.is_contiguous()
        and t.numel() < _I32_MAX
    )


def _matmul(operands):
    a, b = operands
    if a.dim() != 2 or b.dim() != 2:
        return None
    if (
        a.dtype is not b.dtype
        or not _is_float_contiguous(a)
        or not _is_float_contiguous(b)
    ):
        return None
    if a.shape[1] != b.shape[0] or a.device != b.device:
        return None
    return mm(a, b)


def _bmm(operands):
    a, b = operands
    if a.dim() != 3 or b.dim() != 3:
        return None
    if (
        a.dtype is not b.dtype
        or not _is_float_contiguous(a)
        or not _is_float_contiguous(b)
    ):
        return None
    if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1] or a.device != b.device:
        return None
    return bmm(a, b)


def _dot(operands):
    a, b = operands
    if a.dim() != 1 or b.dim() != 1:
        return None
    if (
        a.dtype is not b.dtype
        or not _is_float_contiguous(a)
        or not _is_float_contiguous(b)
    ):
        return None
    if a.numel() != b.numel() or a.numel() == 0 or a.device != b.device:
        return None
    return _launch_dot(a, b)


def _outer(operands):
    a, b = operands
    if a.dim() != 1 or b.dim() != 1:
        return None
    if a.dtype is not b.dtype or a.dtype not in _FLOAT_DTYPES:
        return None
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return None
    # A broadcast multiply is the natural outer product; under use_gems() this
    # is served by the fused gem mul instead of the einsum decomposition.
    return mul(a.unsqueeze(1), b.unsqueeze(0))


def _trace(operands):
    a = operands[0]
    if a.dim() != 2 or a.shape[0] != a.shape[1]:
        return None
    if not _is_float_contiguous(a) or a.shape[0] == 0:
        return None
    return _launch_trace(a)


def _diagonal(operands):
    a = operands[0]
    if a.dim() != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        return None
    # ``ii->i`` is a strided view in aten as well; keep it a view.
    return a.diagonal()


def _transpose2(operands):
    a = operands[0]
    if a.dim() != 2:
        return None
    return a.permute(1, 0)


def _transpose3(operands):
    a = operands[0]
    if a.dim() != 3:
        return None
    return a.permute(2, 1, 0)


def _sum_all(operands):
    a = operands[0]
    if a.dim() != 3 or not _is_float_contiguous(a):
        return None
    return _launch_flat_sum(a)


def _sum_dim(operands):
    a = operands[0]
    if a.dim() != 3 or not _is_float_contiguous(a) or a.numel() == 0:
        return None
    if a.shape[1] > 65536 or a.shape[2] > 65536:
        return None
    return _launch_sum_dim(a)


def _ellipsis_bmm(operands):
    a, b = operands
    if a.dim() < 2 or b.dim() < 2:
        return None
    if (
        a.dtype is not b.dtype
        or not _is_float_contiguous(a)
        or not _is_float_contiguous(b)
    ):
        return None
    if a.shape[-1] != b.shape[-2] or a.shape[:-2] != b.shape[:-2]:
        return None
    a2 = a.reshape(-1, a.shape[-2], a.shape[-1])
    b2 = b.reshape(-1, b.shape[-2], b.shape[-1])
    out = bmm(a2, b2)
    return out.reshape(*a.shape[:-2], a.shape[-2], b.shape[-1])


_DISPATCH = {
    "ij,jk->ik": _matmul,
    "bij,bjk->bik": _bmm,
    "i,i->": _dot,
    "i,j->ij": _outer,
    "ii->": _trace,
    "ii->i": _diagonal,
    "ij->ji": _transpose2,
    "ijk->kji": _transpose3,
    "ijk->": _sum_all,
    "ijk->j": _sum_dim,
    "...ij,...jk->...ik": _ellipsis_bmm,
}


def _lookup(equation):
    if not isinstance(equation, str):
        return None
    fn = _DISPATCH.get(equation)
    if fn is None:
        fn = _DISPATCH.get(equation.replace(" ", ""))
    return fn


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def einsum(equation, *operands, **kwargs):
    """FlagGems implementation of einsum for the recognised equations."""
    fn = None if kwargs else _lookup(equation)
    if fn is not None:
        try:
            out = fn(operands)
            if out is not None:
                return out
        except Exception:
            logger.debug(
                "kunlunxin einsum fast path failed for %r", equation, exc_info=True
            )
    return _ORIGINAL_EINSUM(equation, *operands, **kwargs)


def _gems_is_active():
    try:
        import flag_gems

        return getattr(flag_gems, "current_work_registrar", None) is not None
    except Exception:
        return False


def _torch_einsum(equation, *operands, **kwargs):
    # Only take over inside a use_gems() context, on device tensors without an
    # autograd graph; everything else keeps the native aten behaviour.
    if (
        not kwargs
        and operands
        and _gems_is_active()
        and all(
            isinstance(o, torch.Tensor)
            and o.device.type == _DEVICE_TYPE
            and not o.requires_grad
            for o in operands
        )
    ):
        fn = _lookup(equation)
        if fn is not None:
            try:
                out = fn(operands)
                if out is not None:
                    return out
            except Exception:
                logger.debug(
                    "kunlunxin einsum fast path failed for %r", equation, exc_info=True
                )
    return _ORIGINAL_EINSUM(equation, *operands, **kwargs)


_torch_einsum._flag_gems_kunlunxin_einsum = True
_torch_einsum._flag_gems_original = _ORIGINAL_EINSUM
torch.einsum = _torch_einsum
