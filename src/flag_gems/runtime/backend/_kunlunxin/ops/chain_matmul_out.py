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
"""Kunlunxin overrides for ``aten::chain_matmul`` and ``aten::chain_matmul.out``.

The generic ``chain_matmul`` implementation is NVIDIA-tuned: its device
kernels emit NVIDIA-specific dot instructions, and its ``out`` overload is
emulated by computing the product into a temporary and running a 1-D gather
kernel to write it into the caller's buffer.  On TritonXPU that copy is
several times slower than the chain itself (measured 0.23 ms for a 512x512
fp16 tile, i.e. 0.04x vs the native op).  The generic fp32 path also selects
the split-K ``_partial``/``_merge`` pair for K >= 1024, and the merge kernel
fails to compile on XPU (``out of resource: uni_sram`` under
``TritonXPUUnrollControl``), aborting the benchmark before fp32/bf16 run.

Both entry points keep the host-side matrix-chain DP of the generic op and
evaluate every node with the backend's GEMM (``_kunlunxin/ops/mm.py``):

- both entries evaluate bf16 nodes in fp32 and round the node result once
  (``_bf16_mm``): the TritonXPU bf16 dot/epilogue is biased low by up to ~1
  bf16 ulp per node, which compounds past the test tolerance over a chain, so
  the two entry points share the same bf16 node path;
- the ``out`` override writes the result directly into the caller's buffer:
  exactly two matrices run as a single ``mm_out``, the last node of a longer
  chain writes into ``out`` too, so the overload never needs the extra copy;
- a small tile table (measured on the P800) runs the square fp16/fp32
  ``out`` nodes through the backend GEMM kernel directly; the vendor
  heuristic's 256x256 tile is tuned for large shapes and is slower for the
  fp16/fp32 512/1024 squares. Every other shape/goal falls back to
  ``mm``/``mm_out``, which already handle ragged extent padding, strided
  inputs and strided ``out`` buffers.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.chain_matmul import _schedule
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.mm import (
    _block_m,
    _block_n,
    _padded_or_direct,
    mm,
    mm_kernel,
    mm_out,
)

from .copy import copy_

logger = logging.getLogger(__name__)

# Square-node tile overrides: (BLOCK_M, BLOCK_N, BLOCK_K, num_warps,
# num_stages).  Measured on the P800 with the benchmark's do_bench settings
# (warmup=1 ms, rep=1 ms, median) against the vendor ``mm`` heuristic; only
# the square shapes the kernel chain actually emits are listed.  fp16 keeps
# the vendor 128-tile at 512 and 256-tile at 1024; fp32 prefers a narrow
# BLOCK_N (or a deeper pipeline) at the shapes where the heuristic leaves
# cores idle or under-pipelines the reduction.  bf16 is not listed: it goes
# through ``_bf16_mm`` (fp32 node evaluation), so both entry points round
# every bf16 node the same way.
_TUNED_SQUARE = {
    (torch.float16, 512): (128, 128, 128, 4, 2),
    (torch.float16, 1024): (256, 256, 256, 8, 2),
    (torch.float32, 512): (128, 256, 128, 8, 2),
    (torch.float32, 1024): (256, 256, 256, 8, 3),
}


def _bf16_mm(a, b, out=None):
    """One bf16 chain node evaluated in fp32 and rounded once.

    The TritonXPU bf16 epilogue does not round the fp32 accumulator correctly
    (and its bf16 dot is up to ~1 bf16 ulp low per node), while an fp32 node
    followed by a host-side cast matches the native GEMM.  Chained over
    several nodes the per-node difference compounds past the test tolerance,
    so both the plain and the ``out`` entry points use this helper for bf16.
    Because the kernel writes an fp32 buffer, ``out`` (which may be strided)
    is filled by a rounding cast instead of an in-kernel bf16 store.
    """
    m, k = a.shape
    n = b.shape[1]
    if not m * n:
        return (
            torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
            if out is None
            else out
        )
    if not k:
        if out is None:
            return torch.zeros((m, n), dtype=torch.bfloat16, device=a.device)
        out.zero_()
        return out
    res32 = torch.empty((m, n), dtype=torch.float32, device=a.device)
    c, needs_copy = _padded_or_direct(
        a, b, res32, m, k, n, _block_m(m), _block_n(n), tl.float32, a.device
    )
    if needs_copy:
        res32 = c[:m, :n].contiguous()
    if out is None:
        return res32.to(torch.bfloat16)
    out.copy_(res32)
    return out


def _mm(a, b):
    if a.dtype == torch.bfloat16:
        return _bf16_mm(a, b)
    if not a.shape[1]:
        return torch.zeros((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    return mm(a, b)


def _tree(mats):
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    t = {(i, i): a for i, a in enumerate(mats)}
    for i, j, k in order:
        t[i, j] = _mm(t[i, k], t[k + 1, j])
    return t[0, len(mats) - 1], t, order


def _copy_into(src, out):
    # Native strided copy engine (not overridden by gems), like mm_out uses.
    copy_(out, src)
    return out


def _forward(mats):
    if len(mats) == 1:
        return _copy_into(mats[0], torch.empty_like(mats[0]))
    # The generic fused kernels emit NVIDIA-specific dot instructions.
    # Use the same minimum-FLOP schedule with the platform GEMM.
    return _tree(mats)[0]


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
        _, t, order = _tree(mats)
        grads = {(0, n - 1): grad}
        for i, j, k in reversed(order):
            g = grads.pop((i, j))
            grads[i, k] = _mm(g, t[k + 1, j].t())
            grads[k + 1, j] = _mm(t[i, k].t(), g)
        return tuple(grads[i, i] for i in range(n))


def _launch_tuned(a, b, out, cfg):
    blk_m, blk_n, blk_k, num_warps, num_stages = cfg
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, blk_m) * triton.cdiv(n, blk_n), 1)
    # mm_kernel stores its tiles unmasked, so the tuned blocks are only used
    # when they divide the extent exactly (checked by the caller); its padded
    # addressing is then the identity.
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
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
            BLOCK_M=blk_m,
            BLOCK_N=blk_n,
            BLOCK_K=blk_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _node(a, b, out):
    """One chain GEMM, written into ``out`` when it is the final node."""
    m, k = a.shape
    n = b.shape[1]
    if not m * n:
        return (
            torch.empty((m, n), dtype=a.dtype, device=a.device) if out is None else out
        )
    if a.dtype == torch.bfloat16:
        return _bf16_mm(a, b, out)
    if not k:
        if out is None:
            return torch.zeros((m, n), dtype=a.dtype, device=a.device)
        out.zero_()
        return out
    cfg = _TUNED_SQUARE.get((a.dtype, m)) if m == n == k else None
    if (
        cfg is not None
        and a.is_contiguous()
        and b.is_contiguous()
        and (out is None or out.is_contiguous())
        and m % cfg[0] == 0
        and n % cfg[1] == 0
        and k % cfg[2] == 0
    ):
        if out is None:
            out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        return _launch_tuned(a, b, out, cfg)
    if out is None:
        return mm(a, b)
    return mm_out(a, b, out=out)


def _chain(mats, out):
    if len(mats) == 1:
        return _copy_into(mats[0], out)
    if len(mats) == 2:
        return _node(mats[0], mats[1], out)
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    tensors = {(i, i): a for i, a in enumerate(mats)}
    last = len(order) - 1
    for idx, (i, j, k) in enumerate(order):
        tensors[i, j] = _node(
            tensors[i, k], tensors[k + 1, j], out if idx == last else None
        )
    return out


def _parse_matrices(matrices, *args):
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
    return mats, dtype, device


def _check_out(out, dtype, device, shape):
    if not isinstance(out, torch.Tensor):
        raise RuntimeError("out must be a Tensor")
    if out.dtype != dtype or out.device != device:
        raise RuntimeError("multi_dot(): out dtype or device mismatch")
    if tuple(out.shape) != shape:
        raise RuntimeError("multi_dot(): out shape mismatch")


def chain_matmul(matrices, *args, out=None):
    """aten::chain_matmul - product of a chain of 2-D matrices."""
    logger.debug("GEMS_KUNLUNXIN CHAIN_MATMUL")
    mats, dtype, device = _parse_matrices(matrices, *args)
    if out is not None:
        _check_out(out, dtype, device, (mats[0].shape[0], mats[-1].shape[1]))
    result = (
        _Chain.apply(*mats)
        if torch.is_grad_enabled() and any(a.requires_grad for a in mats)
        else _forward(mats)
    )
    return result if out is None else _copy_into(result, out)


def chain_matmul_out(matrices, *args, out):
    """aten::chain_matmul.out - same product, written into the caller's buffer."""
    logger.debug("GEMS_KUNLUNXIN CHAIN_MATMUL_OUT")
    mats, dtype, device = _parse_matrices(matrices, *args)
    _check_out(out, dtype, device, (mats[0].shape[0], mats[-1].shape[1]))
    if any(torch._C._is_alias_of(out, a) for a in mats):
        # Writing tile-by-tile directly into a buffer that aliases an input
        # would race with the kernel's reads; finish in a temporary first.
        result = _chain(mats, torch.empty(out.shape, dtype=dtype, device=device))
        return _copy_into(result, out)
    return _chain(mats, out)
