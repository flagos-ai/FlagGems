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
_ALLOWED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit(do_not_specialize=["n_elements"])
def arctanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    u = tl.fdiv(1.0 + xf, 1.0 - xf, ieee_rounding=False)
    y = 0.5 * tl.log(u)
    # 1.0 + (-0.0) and 1.0 - (-0.0) both round to +1.0, so the log form
    # loses the sign bit of -0.0; preserve the input's signed zero like ATen.
    y = tl.where(xf == 0.0, xf, y)
    tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=mask)


def _check_float_dtype(dtype):
    if dtype not in _ALLOWED_FLOAT_DTYPES:
        raise RuntimeError(f"arctanh: unsupported dtype {dtype}")


def _launch(x, out, n):
    if n == 0:
        return
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    with torch_device_fn.device(x.device):
        arctanh_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)


def arctanh(x):
    logger.debug("GEMS_KUNLUNXIN ARCTANH")
    # Match ATen's INT_TO_FLOAT promotion: integer/bool inputs compute in and
    # return the default float dtype (the kernel itself only accepts fp16,
    # bf16 and fp32 outputs).
    out_dtype = x.dtype if x.dtype.is_floating_point else torch.get_default_dtype()
    _check_float_dtype(out_dtype)
    x_contig = x.contiguous()
    out = torch.empty(x_contig.shape, dtype=out_dtype, device=x_contig.device)
    _launch(x_contig, out, out.numel())
    return out


def arctanh_(x):
    logger.debug("GEMS_KUNLUNXIN ARCTANH_")
    _check_float_dtype(x.dtype)
    if not x.is_contiguous():
        raise RuntimeError("arctanh_ requires a contiguous tensor")
    _launch(x, x, x.numel())
    return x


def arctanh_out(x, out):
    logger.debug("GEMS_KUNLUNXIN ARCTANH_OUT")
    if not out.dtype.is_floating_point:
        raise RuntimeError(
            f"result type Float can't be cast to the desired output type {out.dtype}"
        )
    _check_float_dtype(out.dtype)
    if x.shape != out.shape:
        raise RuntimeError("arctanh_out: input and out shapes must match")
    n = out.numel()
    if n == 0:
        return out
    x_contig = x.contiguous()
    if out.is_contiguous():
        _launch(x_contig, out, n)
    else:
        # The kernel stores at flat offsets, so a non-contiguous out view
        # (e.g. buffer[::2]) would write through out.data_ptr() as if it were
        # dense and corrupt unrelated storage. Compute into a contiguous
        # temporary and copy it back through the strided view instead.
        tmp = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        _launch(x_contig, tmp, n)
        out.copy_(tmp)
    return out
