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

BLOCK_SIZE = 4096


@triton.jit(do_not_specialize=["n_elements"])
def arctanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    u = tl.fdiv(1.0 + xf, 1.0 - xf, ieee_rounding=False)
    y = 0.5 * tl.log(u)
    tl.store(out_ptr + offsets, y.to(x.dtype), mask=mask)


def _launch(x, out, n):
    if n == 0:
        return
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    with torch_device_fn.device(x.device):
        arctanh_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)


def arctanh(x):
    logger.debug("GEMS_KUNLUNXIN ARCTANH")
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    _launch(x_contig, out, out.numel())
    return out


def arctanh_(x):
    logger.debug("GEMS_KUNLUNXIN ARCTANH_")
    if not x.is_contiguous():
        raise RuntimeError("arctanh_ requires a contiguous tensor")
    _launch(x, x, x.numel())
    return x


def arctanh_out(x, out):
    logger.debug("GEMS_KUNLUNXIN ARCTANH_OUT")
    x_contig = x.contiguous()
    _launch(x_contig, out, out.numel())
    return out
