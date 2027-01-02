# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``matmul_backward``.

The generic implementation upcasts float16/bfloat16 operands to float32 and
makes both matmul operands contiguous before calling the tuner-backed ``mm``.
On Ascend the Cube kernel already handles non-contiguous operands through
explicit strides, so the two canonical 2-D gradients of ``torch.matmul``
(``grad @ other.T`` and ``self.T @ grad``) can read the transposed views in
place.  For those shapes this override launches the Ascend ``mm_kernel``
directly with a fixed tile and a persistent grid capped at the cube core
count, which avoids the copies and removes the tuning dispatch overhead.
Other layouts (batched, broadcast, 1-D operands, other dtypes) keep the
generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .bmm import _blockified

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _ascend_mm():
    return importlib.import_module("flag_gems.runtime.backend._ascend.ops.mm")


def _generic():
    return importlib.import_module("flag_gems.ops.matmul_backward")


def _operand_ok(t):
    if t.dim() != 2 or t.dtype not in _SUPPORTED_DTYPES:
        return False
    if t.stride(0) < 0 or t.stride(1) < 0:
        return False
    # Contiguous or transposed-contiguous storage only; the kernel multiplies
    # explicit strides so both layouts can be read without a copy.
    return t.is_contiguous() or t.t().is_contiguous()


def _pick_tile(dtype, m, n, k):
    if dtype == torch.float32:
        if k <= 2048:
            return 128, 128, 64, 1
        return 128, 128, 128, 4
    if k >= 1024:
        return 128, 256, 256, 1
    return 128, 128, 128, 1


def _cube_cores(device):
    cores = _ascend_mm()._mm_cube_cores(device)
    return cores if cores else 24


def _mm_2d(a, b):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, group_m = _pick_tile(a.dtype, m, n, k)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    tasks = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (min(tasks, _cube_cores(a.device), 65535),)
    # The tuner wrapper around mm_kernel (LibEntry -> flagtune tuner ->
    # heuristics) hides the JIT function at .fn.fn.fn.
    jit = _ascend_mm().mm_kernel.fn.fn.fn
    with torch_device_fn.device(a.device), _blockified():
        jit[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            dot_out_dtype=tl.float32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            SPLIT_K=1,
            EVEN_K=(k % bk == 0),
            DIVISIBLE_M=(m % bm == 0),
            DIVISIBLE_N=(n % bn == 0),
            multibuffer=True,
            unit_flag=True,
            sync_solver=False,
        )
    return out


def _try_fast(grad, self, other, need_self, need_other):
    if self.dim() != 2 or other.dim() != 2 or grad.dim() != 2:
        return None
    if not (self.dtype == other.dtype == grad.dtype):
        return None
    if self.dtype not in _SUPPORTED_DTYPES:
        return None
    m, k = self.shape
    k2, n = other.shape
    if k != k2 or grad.shape != (m, n) or min(m, k, n) == 0:
        return None
    gs_operands = (grad, other.t())
    go_operands = (self.t(), grad)
    for operand in gs_operands + go_operands:
        if not _operand_ok(operand):
            return None
    if max(m * k, n * k, m * n) >= 2**31:
        return None
    grad_self = _mm_2d(*gs_operands) if need_self else None
    grad_other = _mm_2d(*go_operands) if need_other else None
    return grad_self, grad_other


def matmul_backward(grad, self, other, mask):
    logger.debug("GEMS_ASCEND MATMUL_BACKWARD")
    need_self, need_other = bool(mask[0]), bool(mask[1])
    result = _try_fast(grad, self, other, need_self, need_other)
    if result is not None:
        return result
    return _generic().matmul_backward(grad, self, other, mask)
