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
"""Kunlunxin matmul_backward.

The generic implementation in ``flag_gems.ops.matmul_backward`` is correct on
this backend because that module resolves ``sum_dim`` through the backend
namespace at call time. It is kept as the fallback for every case the 2-D fast
path below does not cover.

Fast path (2-D, contiguous, fp16/fp32, tile-aligned): the generic code
materialises both transposed operands with ``.contiguous()`` so the vendor
``mm`` kernel sees a row-major pair, and upcasts fp16 to fp32 before the GEMMs.
On KL3 those copies cost 7.7us at 512^3 and 91us at 4096^3 per call, and the
fp32 GEMM is half the fp16 throughput. The two kernels here take ``grad``,
``self`` and ``other`` in their original layout and do the transpose of the
reduced operand inside the dot (``tl.dot(a, tl.trans(b))`` / ``tl.trans(a),
tl.dot``), so no transpose copy is needed, and they accumulate in fp32 so the
fp16 path needs no host upcast: products are exact in fp32 and the output is
rounded once, exactly like the upcast path.

Tiling is exact: the kernels load/store full tiles without masks (TritonXPU
mis-lowers masked loads/stores whose addresses leave the allocation), so the
fast path only runs when the M/N/K of both products are positive multiples of
the selected block sizes. Empty inputs (any zero extent) are handled as
explicit zero/empty gradients because the XPU compiler leaves the accumulator
undefined for a zero-trip K loop. Everything else -- ragged shapes, other
dtypes (bf16's ``tl.trans`` dot miscompiles at 128/256-tile width), vectors and
broadcast batches -- keeps the generic semantics (including its fp32 upcast,
which the broadcast reductions need for accuracy).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.matmul_backward import matmul_backward as _generic_matmul_backward
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _mm_nt_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """C[M, N] = A[M, K] @ B[N, K]^T with all operands row-major."""
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rn[:, None] * stride_bn + rk[None, :] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _mm_tn_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_ak,
    stride_am,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """C[M, N] = A[K, M]^T @ B[K, N] with all operands row-major."""
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rk[:, None] * stride_ak + rm[None, :] * stride_am
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(tl.trans(a), b, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


def _block_config(M, N, dtype):
    """Tile sizes for an MxN product, from the vendor mm heuristics.

    fp32 keeps BLOCK_K at 128 even for large tiles: with the in-register
    transpose the 256x256x256 tile overruns the local-memory budget
    ("out of resource: uni_sram").
    """
    small = M <= 512 and N <= 512
    block_m = 128 if M <= 512 else 256
    block_n = 128 if N <= 512 else 256
    block_k = 128 if small or dtype == torch.float32 else 256
    num_warps = 4 if small else 8
    return block_m, block_n, block_k, num_warps


def _fast_path_config(self, other, grad):
    """Tile configs for both products, or None if the fast path cannot run."""
    if self.dim() != 2 or other.dim() != 2 or grad.dim() != 2:
        return None
    if self.dtype not in (torch.float16, torch.float32):
        return None
    if not (self.dtype == other.dtype == grad.dtype):
        return None
    if not (self.is_contiguous() and other.is_contiguous() and grad.is_contiguous()):
        return None

    m, k = self.shape
    n = other.shape[1]
    if max(m * k, k * n, m * n) > 2**31 - 1:
        return None
    if m == 0 or k == 0 or n == 0:
        return None
    # grad_self: (m, k) = grad (m, n) @ other (k, n)^T, contraction n
    # grad_other: (k, n) = self (m, k)^T @ grad (m, n), contraction m
    cfg_self = _block_config(m, k, self.dtype)
    cfg_other = _block_config(k, n, self.dtype)
    bm, bn, bk, _ = cfg_self
    if m % bm or k % bn or n % bk:
        return None
    bm, bn, bk, _ = cfg_other
    if k % bm or n % bn or m % bk:
        return None
    return cfg_self, cfg_other


def _group_m(block_m, block_n, rows):
    return 1 if block_m > block_n else triton.cdiv(rows, block_m)


def _launch(ker, a, b, c, m, n, k, cfg):
    block_m, block_n, block_k, num_warps = cfg
    # Large FP16 products benefit from different tiles depending on
    # which input is transposed. Keep exact divisibility for unmasked loads.
    group = _group_m(block_m, block_n, m)
    if a.dtype == torch.float16 and min(m, n, k) >= 2048 and (m | n | k) % 512 == 0:
        if max(m, n, k) <= 3072:
            block_k = 512
            if ker is _mm_tn_kernel:
                block_m = 128
            group = m // block_m
        elif ker is _mm_nt_kernel:
            block_m, block_n = 512, 128
            group = m // block_m
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    ker[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        block_m,
        block_n,
        block_k,
        group,
        num_warps=num_warps,
    )


def _matmul_backward_2d(grad, self, other, mask, cfg):
    cfg_self, cfg_other = cfg
    need_self, need_other = bool(mask[0]), bool(mask[1])
    grad_self = grad_other = None
    device = self.device
    with torch_device_fn.device(device):
        if need_self:
            m, k = self.shape
            n = other.shape[1]
            grad_self = torch.empty((m, k), dtype=self.dtype, device=device)
            # C[m, k] = grad (m, n) @ other (k, n)^T
            _launch(_mm_nt_kernel, grad, other, grad_self, m, k, n, cfg_self)
        if need_other:
            m, k = self.shape
            n = other.shape[1]
            grad_other = torch.empty((k, n), dtype=self.dtype, device=device)
            # C[k, n] = self (m, k)^T @ grad (m, n)
            _launch(_mm_tn_kernel, self, grad, grad_other, k, n, m, cfg_other)
    return grad_self, grad_other


def _empty_matmul_grad_shapes_match(grad, self, other):
    """Whether ``grad`` has the forward ``matmul(self, other)`` shape."""
    dim_self, dim_other = self.dim(), other.dim()
    if dim_self == 0 or dim_other == 0:
        return False
    a = self.unsqueeze(-2) if dim_self == 1 else self
    b = other.unsqueeze(-1) if dim_other == 1 else other
    if a.shape[-1] != b.shape[-2]:
        return False
    try:
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except RuntimeError:
        return False
    tail = []
    if dim_self != 1:
        tail.append(a.shape[-2])
    if dim_other != 1:
        tail.append(b.shape[-1])
    return tuple(grad.shape) == tuple(batch) + tuple(tail)


def _matmul_backward_zero_extent(self, other, mask):
    """Explicit zero/empty gradients when an operand or grad is empty.

    A zero extent makes every gradient either empty or an all-zero tensor.
    The tiled GEMM kernels (and the vendor ``mm`` fallback) cannot produce the
    empty sum when K == 0 because the XPU compiler leaves the accumulator
    undefined for a zero-trip K loop, so materialise the result directly.
    """
    need_self, need_other = bool(mask[0]), bool(mask[1])
    grad_self = grad_other = None
    device = self.device
    with torch_device_fn.device(device):
        if need_self:
            grad_self = torch.zeros(self.shape, dtype=self.dtype, device=device)
        if need_other:
            grad_other = torch.zeros(other.shape, dtype=other.dtype, device=device)
    return grad_self, grad_other


def matmul_backward(grad, self, other, mask):
    logger.debug("GEMS_KUNLUNXIN MATMUL_BACKWARD")
    if self.dim() == other.dim() == 2 and (
        self.shape[1] != other.shape[0] or grad.shape != (self.shape[0], other.shape[1])
    ):
        raise RuntimeError("matmul_backward: incompatible matrix or gradient shape")
    if (
        self.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and self.dtype == other.dtype == grad.dtype
        and (self.numel() == 0 or other.numel() == 0 or grad.numel() == 0)
        and _empty_matmul_grad_shapes_match(grad, self, other)
    ):
        return _matmul_backward_zero_extent(self, other, mask)
    cfg = _fast_path_config(self, other, grad)
    if cfg is None:
        return _generic_matmul_backward(grad, self, other, mask)
    return _matmul_backward_2d(grad, self, other, mask, cfg)
