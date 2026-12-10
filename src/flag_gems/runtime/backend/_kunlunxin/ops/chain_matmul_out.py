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
"""Kunlunxin override for ``aten::chain_matmul.out``.

The generic ``chain_matmul`` implementation is NVIDIA-tuned and its ``out``
overload is emulated by computing the product into a temporary and running a
1-D gather kernel to write it into the caller's buffer.  On TritonXPU that
copy is several times slower than the chain itself (measured 0.23 ms for a
512x512 fp16 tile, i.e. 0.04x vs the native op).  The generic fp32 path also
selects the split-K ``_partial``/``_merge`` pair for K >= 1024, and the merge
kernel fails to compile on XPU (``out of resource: uni_sram`` under
``TritonXPUUnrollControl``), aborting the benchmark before fp32/bf16 run.

This override keeps the host-side matrix-chain DP of the generic op but
evaluates every node with the backend's tuned GEMM (``_kunlunxin/ops/mm.py``):

- exactly two matrices run as a single ``mm_out`` into the caller's buffer,
- the last node of a longer chain writes into ``out`` too, so the ``out``
  overload never needs the extra copy,
- a small tile table (measured on the P800) runs the square nodes through
  that backend GEMM kernel directly; the vendor heuristic's 256x256 tile is
  tuned for large shapes and is slower for the fp32/bf16 512/1024 squares.
  Every other shape/goal falls back to ``mm``/``mm_out``, which already handle
  ragged extent padding, strided inputs and strided ``out`` buffers.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.chain_matmul import _schedule
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.mm import mm, mm_kernel, mm_out

logger = logging.getLogger(__name__)

# Square-node tile overrides: (BLOCK_M, BLOCK_N, BLOCK_K, num_warps,
# num_stages).  Measured on the P800 with the benchmark's do_bench settings
# (warmup=1 ms, rep=1 ms, median) against the vendor ``mm`` heuristic; only
# the square shapes the kernel chain actually emits are listed.  fp16 keeps
# the vendor 128-tile at 512 and 256-tile at 1024; fp32/bf16 prefer a narrow
# BLOCK_N (or a deeper pipeline) at the shapes where the heuristic leaves
# cores idle or under-pipelines the reduction.
_TUNED_SQUARE = {
    (torch.float16, 512): (128, 128, 128, 4, 2),
    (torch.float16, 1024): (256, 256, 256, 8, 2),
    (torch.float32, 512): (128, 256, 128, 8, 2),
    (torch.float32, 1024): (256, 256, 256, 8, 3),
    (torch.bfloat16, 512): (256, 128, 128, 8, 2),
    (torch.bfloat16, 1024): (256, 128, 128, 8, 3),
}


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


def _copy_into(src, out):
    # Native strided copy engine (not overridden by gems), like mm_out uses.
    torch.ops.aten._copy_from(src, out, False)
    return out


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


def chain_matmul_out(matrices, *args, out):
    """aten::chain_matmul.out - same product, written into the caller's buffer."""
    logger.debug("GEMS_KUNLUNXIN CHAIN_MATMUL_OUT")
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
    dtype, device = mats[0].dtype, mats[0].device
    for i, a in enumerate(mats):
        if not isinstance(a, torch.Tensor):
            raise TypeError("expected tensors")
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
    if not isinstance(out, torch.Tensor):
        raise RuntimeError("out must be a Tensor")
    if out.dtype != dtype or out.device != device:
        raise RuntimeError("multi_dot(): out dtype or device mismatch")
    if tuple(out.shape) != (mats[0].shape[0], mats[-1].shape[1]):
        raise RuntimeError("multi_dot(): out shape mismatch")
    return _chain(mats, out)
