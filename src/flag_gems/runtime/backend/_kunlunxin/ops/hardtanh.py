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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_UNROLL = 8
_BUF = 4096


def _pick_block(n):
    if n >= 1_048_576 and n % 32768 == 0:
        return 32768, 8, False
    if n >= 262_144 and n % 16384 == 0:
        return 16384, 8, False
    if n >= 16384 and n % 16384 == 0:
        return 16384, 8, False
    if n <= 65536:
        return 2048, 4, True
    return 16384, 8, True


@triton.jit(do_not_specialize=["n_elements", "min_val", "max_val"])
def hardtanh_kernel(
    x_ptr, out_ptr, n_elements, min_val, max_val, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, min_val), max_val)
    # minnum/maxnum drop NaN; PyTorch hardtanh propagates it.
    y = tl.where(xf != xf, xf, y)
    tl.store(out_ptr + offsets, y.to(x.dtype), mask=mask)


@triton.jit(do_not_specialize=["min_val", "max_val"])
def hardtanh_kernel_unmasked(
    x_ptr, out_ptr, min_val, max_val, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, min_val), max_val)
    y = tl.where(xf != xf, xf, y)
    tl.store(out_ptr + offsets, y.to(x.dtype))


def _launch(x, out, min_val, max_val):
    # The launch size is the input length; ``out`` is validated/resized to
    # match ``x`` by the caller before reaching the kernel.
    n = x.numel()
    if n == 0:
        return
    block, warps, masked = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(x.device):
        if masked:
            hardtanh_kernel[grid](
                x,
                out,
                n,
                float(min_val),
                float(max_val),
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
        else:
            hardtanh_kernel_unmasked[(n // block,)](
                x,
                out,
                float(min_val),
                float(max_val),
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )


def hardtanh(A, min_val=-1.0, max_val=1.0):
    logger.debug("GEMS_KUNLUNXIN HARDTANH")
    x = A.contiguous()
    out = torch.empty_like(x)
    _launch(x, out, min_val, max_val)
    return out


def hardtanh_out(A, min_val=-1.0, max_val=1.0, *, out=None):
    logger.debug("GEMS_KUNLUNXIN HARDTANH_OUT")
    if out is None:
        return hardtanh(A, min_val, max_val)
    if out.device != A.device:
        raise RuntimeError(
            f"hardtanh.out: expected out on {A.device}, but got {out.device}"
        )
    if out.dtype != A.dtype:
        raise RuntimeError(
            f"hardtanh.out: Found dtype {out.dtype} but expected {A.dtype}"
        )
    # Match ATen's resize_output contract: a mismatched output (larger,
    # smaller, differently shaped or empty) is resized to the input shape
    # before the kernel runs, so reads/writes can never run past either end.
    if out.shape != A.shape:
        out.resize_(A.shape)
    x = A.contiguous()
    if out.is_contiguous():
        _launch(x, out, min_val, max_val)
    else:
        # The flat kernel writes linearly, so stage non-contiguous outputs in
        # a contiguous buffer and scatter through copy_, which honours
        # ``out``'s strides and leaves unrelated storage elements untouched.
        staged = torch.empty(x.shape, dtype=out.dtype, device=out.device)
        _launch(x, staged, min_val, max_val)
        out.copy_(staged)
    return out
