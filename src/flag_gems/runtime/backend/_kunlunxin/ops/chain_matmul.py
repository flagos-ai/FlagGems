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
"""Kunlunxin (XPU) specialization of ``aten::chain_matmul``.

Reuses the shared Triton kernels and DP helpers from
``flag_gems.ops.chain_matmul`` and owns the backend-specific dispatch and
fusion decisions:

* MODE 4 rounds each 8-wide split-K partial through a PTX inline-asm add,
  which this backend cannot legalize (``tt.elementwise_inline_asm`` is marked
  illegal), so every ragged-K fp16 node uses the MODE 5 residual-first
  mainloop.
* The fp32 split-K helpers (``_partial``/``_merge`` and the fused pair
  variants) fail the TritonXPU pass pipeline (``TritonXPUUnrollControl`` on the
  1-D merge reduction), so every fp32 node runs through the single-launch
  ``_gemm`` mainloop, which is numerically equivalent.
* The fused pair/tail launches and chain-step fusion are not enabled on this
  backend; every chain node is launched separately through ``_mm_known``.
* bf16 nodes use ascending-K MODE 0: MODE 5's residual-first ``tl.where``
  addressing with bf16 operands faults on ragged K tiles, and the K==16/tiny-N
  MODE 2 path overflows XPU local memory. The fp32 accumulator is rounded to
  bf16 once with the backend's RNE Triton conversion kernel, because the
  in-kernel fp32 -> bf16 store truncates by up to 4 bf16 ULPs and that
  compounds through a chain.
"""

import logging
from functools import lru_cache

import torch
import triton

from flag_gems.ops.chain_matmul import _cap_stages, _copy2d, _gemm, _schedule, _slots
from flag_gems.runtime import torch_device_fn

from .to import _to_copy_contiguous_to_bf16_kernel

logger = logging.getLogger(__name__)


def _cast_to_bf16(x, out):
    """fp32 -> bf16 round-to-nearest-even cast via a large-tile direct launch."""
    n = x.numel()
    if n == 0:
        return out
    block = 1 << (n - 1).bit_length() if n > 1 else 1
    if block > 16384:
        block = 16384
    grid = ((n + block - 1) // block,)
    if x.device.index == torch_device_fn.current_device():
        _to_copy_contiguous_to_bf16_kernel[grid](x, out, n, block)
    else:
        with torch_device_fn.device(x.device):
            _to_copy_contiguous_to_bf16_kernel[grid](x, out, n, block)
    return out


@lru_cache(maxsize=256)
def _config(dtype, m, n, k):
    """Pick XPU-safe tile sizes, MODE and num_stages for one gemm shape."""
    mode = 0
    tk = 64
    tm = 64
    tn = 64 if n >= 64 else max(16, triton.next_power_of_2(n))
    if dtype in (torch.float16, torch.bfloat16) and n <= 64 and k >= 1024:
        # Wide-K narrow-N: halve BLOCK_N so the grid has enough programs to
        # cover the SMs without a second launch.
        tn = 32
    stages = 7 if k >= 512 else 3
    if dtype == torch.float64:
        mode = 3
        tm = 32
        tn = 32
        stages = 1
    elif dtype == torch.float32:
        mode = 1 if k >= 1024 and k % 64 == 0 else 0
        tk = 32
        stages = 3
        if (m, n, k) == (512, 512, 512):
            tm = 32
    elif dtype == torch.bfloat16 and k == 16 and n <= 8:
        # Superseded by the bf16 override below on this backend; kept so the
        # shared tile/stage table stays in one place.
        mode = 2
        stages = 3
    if dtype == torch.float16 and n <= 32 and k >= 512 and k % 64 == 0:
        tm = 16
    if dtype in (torch.float16, torch.bfloat16) and k % 64 and mode != 2:
        # MODE 4's PTX inline-asm add is not legalizable on XPU; use MODE 5.
        mode = 5
        tk = 64
    if dtype == torch.bfloat16:
        # XPU: MODE 5's residual-first addressing with bf16 operands faults and
        # MODE 2 overflows local memory; ascending-K MODE 0 is safe here.
        mode = 0
        tk = 64
    itemsize = torch.empty((), dtype=dtype).element_size()
    stages = _cap_stages(stages, tm, tn, tk, itemsize)
    return tm, tn, tk, mode, stages, (triton.cdiv(m, tm), triton.cdiv(n, tn))


def _mm(a, b):
    m, k = a.shape
    n = b.shape[1]
    return _mm_known(a, b, m, n, k, a.dtype, a.device, _config(a.dtype, m, n, k))


def _mm_known(a, b, m, n, k, dtype, device, config):
    if not m * n:
        return torch.empty((m, n), dtype=dtype, device=device)
    tm, tn, tk, mode, stages, grid = config
    if dtype == torch.bfloat16:
        # Keep the accumulator in fp32 and round to bf16 with the backend's RNE
        # Triton conversion (the in-kernel bf16 store truncates). Use the
        # large-tile launch directly: _to_copy_contiguous routes bf16 targets
        # through a 256-element tile that is much slower on this device (same
        # finding as matrix_power._cast_to_bf16; the RNE kernel is verified
        # bit-identical to Tensor.to(bf16) at large tiles).
        out32 = torch.empty((m, n), dtype=torch.float32, device=device)
        _gemm[grid](
            a,
            b,
            out32,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            n,
            1,
            tm,
            tn,
            tk,
            mode,
            num_warps=4,
            num_stages=stages,
        )
        out = torch.empty((m, n), dtype=dtype, device=device)
        return _cast_to_bf16(out32, out)
    c = torch.empty((m, n), dtype=dtype, device=device)
    _gemm[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        n,
        1,
        tm,
        tn,
        tk,
        mode,
        num_warps=4,
        num_stages=stages,
    )
    return c


@lru_cache(maxsize=128)
def _plan(p, dtype):
    return tuple(
        (
            left,
            right,
            p[i],
            p[j + 1],
            p[k + 1],
            _config(dtype, p[i], p[j + 1], p[k + 1]),
        )
        for (left, right), (i, j, k) in zip(_slots(p), _schedule(p))
    )


def _tree(mats):
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    t = {(i, i): a for i, a in enumerate(mats)}
    for i, j, k in order:
        t[i, j] = _mm(t[i, k], t[k + 1, j])
    return t[0, len(mats) - 1], t, order


def _forward(mats):
    if len(mats) == 1:
        return _copy2d(mats[0], torch.empty_like(mats[0]))
    if len(mats) == 2:
        return _mm(mats[0], mats[1])
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    tensors = list(mats)
    dtype, device = mats[0].dtype, mats[0].device
    for left, right, m, n, k, config in _plan(p, dtype):
        tensors.append(
            _mm_known(tensors[left], tensors[right], m, n, k, dtype, device, config)
        )
    return tensors[-1]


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


def run(matrices, *args, out=None):
    logger.debug("GEMS CHAIN_MATMUL")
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
    result = (
        _Chain.apply(*mats)
        if torch.is_grad_enabled() and any(a.requires_grad for a in mats)
        else _forward(mats)
    )
    return result if out is None else _copy2d(result, out)


def chain_matmul_out(matrices, *args, out):
    """aten::chain_matmul.out - same product, written into the caller's buffer."""
    logger.debug("GEMS CHAIN_MATMUL_OUT")
    return run(matrices, *args, out=out)
