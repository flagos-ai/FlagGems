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


@triton.jit(do_not_specialize=["n_elements"])
def hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    inner = tl.minimum(tl.maximum(xf + 3.0, 0.0), 6.0)
    tl.store(out_ptr + offsets, (xf * inner * (1.0 / 6.0)).to(x.dtype), mask=mask)


@triton.jit
def hardswish_kernel_unmasked(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    xf = x.to(tl.float32)
    inner = tl.minimum(tl.maximum(xf + 3.0, 0.0), 6.0)
    tl.store(out_ptr + offsets, (xf * inner * (1.0 / 6.0)).to(x.dtype))


def _launch(x, out):
    n = x.numel()
    if out.numel() != n:
        raise ValueError(
            f"hardswish: out numel ({out.numel()}) must match input numel ({n})"
        )
    if n == 0:
        return
    block, warps, masked = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(x.device):
        if masked:
            hardswish_kernel[grid](
                x,
                out,
                n,
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
        else:
            hardswish_kernel_unmasked[(n // block,)](
                x,
                out,
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )


def hardswish(x):
    logger.debug("GEMS_KUNLUNXIN HARDSWISH")
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    _launch(x_contig, out)
    return out


def hardswish_out(x, out):
    logger.debug("GEMS_KUNLUNXIN HARDSWISH_OUT")
    if x.device != out.device:
        raise RuntimeError(
            f"Expected out tensor to be on device {x.device}, but got {out.device} instead"
        )
    if out.dtype != x.dtype:
        raise RuntimeError(f"Found dtype {out.dtype} but expected {x.dtype}")
    if torch._C._is_alias_of(x, out) and not (
        out.data_ptr() == x.data_ptr()
        and out.stride() == x.stride()
        and out.shape == x.shape
    ):
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the "
            "written-to tensor refer to a single memory location. "
            "Please clone() the tensor before performing the operation."
        )
    if out.shape != x.shape:
        out.resize_(x.shape)
    x_contig = x.contiguous()
    if out.is_contiguous():
        _launch(x_contig, out)
    else:
        tmp = torch.empty_like(x_contig)
        _launch(x_contig, tmp)
        out.copy_(tmp)
    return out
