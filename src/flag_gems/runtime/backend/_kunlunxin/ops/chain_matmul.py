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
"""Kunlunxin override for ``aten::chain_matmul`` / ``aten::chain_matmul.out``.

The generic implementation is a CUDA-tuned matrix-chain kernel whose mainloop
uses an inline-asm fp32 rounding boundary that this backend cannot legalize
(``tt.elementwise_inline_asm``), and its split-K merge kernel trips the
``TritonXPUUnrollControl`` pass on the benchmark chains.  The override keeps the
matrix-chain DP (pure host metadata, reused from the generic module) and runs
every node product with a compact gemm kernel:

* ``_gemm_kernel`` handles tile-aligned node shapes (tiles picked from the
  shape so every tile is complete and both operands are read without masks);
  the backend's general ``mm`` pads ragged/odd shapes through host copies,
  which costs several extra launches per node when the inner extent is narrow.
* every other node (odd extents, oversized K) falls back to the backend ``mm``.
* the ``.out`` overload writes the final product straight into the caller's
  buffer (``mm_out`` / the gemm kernel) instead of post-copying it.

Chain products launch one kernel per node, so the host launch path shows up in
the measured latency.  After a node's first compiled launch the kernel caches
the compiled launcher closure returned by ``libentry`` and reuses it (the JIT
binder costs ~29 us per launch here, the closure ~15 us).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.chain_matmul import _copy2d, _schedule
from flag_gems.runtime.backend._kunlunxin.ops.mm import mm, mm_out
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["chain_matmul", "chain_matmul_out"]

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_COPY_BLOCK = 8192
_GROUP_M = 8


@libentry(cache_binding=True)
@triton.jit
def _gemm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Tile-aligned gemm: every tile is complete, so the stores are unmasked
    and the loads stay inside the operand allocations (``rm % M`` wrap)."""
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(A)
        b = tl.load(B)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk
    acc = acc.to(C.dtype.element_ty)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    tl.store(C, acc)


@triton.jit
def _flat_copy_kernel(
    src_ptr,
    dst_ptr,
    n,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs))
    else:
        mask = offs < n
        tl.store(
            dst_ptr + offs,
            tl.load(src_ptr + offs, mask=mask, other=0),
            mask=mask,
        )


def _pick_block(n, cap, floor=16):
    b = cap
    while b > floor and n % b != 0:
        b //= 2
    return b if n % b == 0 else None


def _gemm_config(m, n, k, dtype):
    """Tiles dividing every extent, capped by the measured size/dtype class."""
    if m <= 0 or n <= 0 or k <= 0:
        return None
    wide = min(m, n) >= 1024
    cap_mn = 256 if wide else 128
    if dtype == torch.float32:
        cap_k = 128 if wide else 64
    else:
        # fp16/bf16 dots want a deeper K tile (measured on the chain shapes).
        cap_k = 256 if wide else 128
    bm = _pick_block(m, cap_mn)
    bn = _pick_block(n, cap_mn)
    bk = _pick_block(k, cap_k)
    if bm is None or bn is None or bk is None:
        return None
    return bm, bn, bk


_launcher_cache = {}
_plan_cache = {}


def _launch_gemm(a, b, c, m, n, k, cfg):
    bm, bn, bk = cfg
    warps = 4 if (m <= 512 and n <= 512) else 8
    grid_x = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    strides = (
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    # Pointers are specialized by their 16-byte alignment in the compile key.
    key = (
        a.dtype,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        warps,
        grid_x,
        strides,
        a.data_ptr() & 15,
        b.data_ptr() & 15,
        c.data_ptr() & 15,
    )
    runner = _launcher_cache.get(key)
    if runner is not None:
        runner(a, b, c, m, n, k, *strides, bm, bn, bk, _GROUP_M)
        return
    res = _gemm_kernel[(grid_x,)](
        a,
        b,
        c,
        m,
        n,
        k,
        *strides,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=_GROUP_M,
        num_warps=warps,
    )
    # libentry returns (CompiledKernel, constexprs); caching the compiled
    # launcher closure skips the JIT binder on later launches.  Harmless if a
    # different wrapper returns something else -- we just keep the slow path.
    try:
        compiled = res[0] if isinstance(res, tuple) else res
        _launcher_cache[key] = compiled[(grid_x, 1, 1)]
    except Exception:
        pass


def _gemm_or_mm(a, b):
    if a.dtype in _FAST_DTYPES:
        m, k = a.shape
        n = b.shape[1]
        cfg = _gemm_config(m, n, k, a.dtype)
        if cfg is not None:
            c = torch.empty((m, n), dtype=a.dtype, device=a.device)
            _launch_gemm(a, b, c, m, n, k, cfg)
            return c
    return mm(a, b)


def _gemm_or_mm_out(a, b, out):
    if a.dtype in _FAST_DTYPES and out.stride() == (b.shape[1], 1):
        m, k = a.shape
        n = b.shape[1]
        cfg = _gemm_config(m, n, k, a.dtype)
        if cfg is not None:
            _launch_gemm(a, b, out, m, n, k, cfg)
            return out
    return mm_out(a, b, out=out)


def _get_plan(dims):
    plan = _plan_cache.get(dims)
    if plan is None:
        order = _schedule(dims)
        nodes = tuple((i, j, k, dims[i], dims[j + 1], dims[k + 1]) for i, j, k in order)
        plan = (order, nodes)
        _plan_cache[dims] = plan
    return plan


def _node_gemm(a, b):
    return _gemm_or_mm(a, b)


def _copy_into(src, dst):
    """Copy ``src`` into the caller's buffer; flat kernel when contiguous."""
    if (
        src.is_contiguous()
        and dst.is_contiguous()
        and tuple(src.shape) == tuple(dst.shape)
    ):
        n = src.numel()
        if n:
            even = (n % _COPY_BLOCK) == 0
            _flat_copy_kernel[(triton.cdiv(n, _COPY_BLOCK),)](
                src, dst, n, BLOCK=_COPY_BLOCK, EVEN=even
            )
        return dst
    return _copy2d(src, dst)


def _forward(mats, out=None):
    if len(mats) == 1:
        if out is not None:
            return _copy_into(mats[0], out)
        return _copy2d(mats[0], torch.empty_like(mats[0]))
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    _, nodes = _get_plan(p)
    tensors = {(i, i): a for i, a in enumerate(mats)}
    last = len(nodes) - 1
    for idx, (i, j, k, m, n, kk) in enumerate(nodes):
        a = tensors[i, k]
        b = tensors[k + 1, j]
        if idx == last and out is not None:
            tensors[i, j] = _gemm_or_mm_out(a, b, out)
        else:
            tensors[i, j] = _gemm_or_mm(a, b)
    return tensors[0, len(mats) - 1]


class _Chain(torch.autograd.Function):
    @staticmethod
    def forward(*mats):
        return _forward(mats)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, grad):
        mats = ctx.saved_tensors
        n = len(mats)
        if n == 1:
            return (grad,)
        p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
        order, _ = _get_plan(p)
        tensors = {(i, i): a for i, a in enumerate(mats)}
        for i, j, k in order:
            tensors[i, j] = _node_gemm(tensors[i, k], tensors[k + 1, j])
        grads = {(0, n - 1): grad}
        for i, j, k in reversed(order):
            g = grads.pop((i, j))
            grads[i, k] = _node_gemm(g, tensors[k + 1, j].t())
            grads[k + 1, j] = _node_gemm(tensors[i, k].t(), g)
        return tuple(grads[i, i] for i in range(n))


def _run(matrices, *args, out=None):
    if isinstance(matrices, torch.Tensor):
        mats = [matrices, *args]
    elif isinstance(matrices, (list, tuple)):
        if args:
            raise TypeError("chain_matmul(): unexpected extra arguments")
        mats = list(matrices)
    else:
        raise TypeError("chain_matmul(): expected a list of tensors")
    if not mats:
        raise RuntimeError("chain_matmul(): Expected one or more matrices")
    if any(not isinstance(a, torch.Tensor) for a in mats):
        raise TypeError("expected tensors")
    dtype, device = mats[0].dtype, mats[0].device
    for i, a in enumerate(mats):
        if a.ndim != 2:
            raise RuntimeError(f"Tensor dimension is {a.ndim}, expected 2 instead.")
        if a.dtype != dtype or a.device != device:
            raise RuntimeError(
                "multi_dot(): all tensors must have the same dtype and device"
            )
        if not dtype.is_floating_point:
            raise RuntimeError("chain_matmul(): unsupported dtype")
        if i and mats[i - 1].shape[1] != a.shape[0]:
            raise RuntimeError("multi_dot(): tensors cannot be multiplied")
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise RuntimeError("out must be a Tensor")
        if out.dtype != dtype or out.device != device:
            raise RuntimeError("multi_dot(): out dtype or device mismatch")
        if tuple(out.shape) != (mats[0].shape[0], mats[-1].shape[1]):
            raise RuntimeError("multi_dot(): out shape mismatch")
    if torch.is_grad_enabled() and any(a.requires_grad for a in mats):
        result = _Chain.apply(*mats)
        return result if out is None else _copy_into(result, out)
    return _forward(mats, out=out)


def chain_matmul(matrices, *args, out=None):
    logger.debug("GEMS_KUNLUNXIN CHAIN_MATMUL")
    return _run(matrices, *args, out=out)


def chain_matmul_out(matrices, *args, out):
    """aten::chain_matmul.out — same product, written into the caller's buffer."""
    logger.debug("GEMS_KUNLUNXIN CHAIN_MATMUL_OUT")
    return _run(matrices, *args, out=out)
