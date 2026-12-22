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

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SCALE = math.pi / 180.0
_SCALE_F64_BITS = struct.unpack("=q", struct.pack("=d", _SCALE))[0]


@triton.jit
def deg2rad_kernel(
    x_ptr, y_ptr, n_elements, scale, scale_f64_bits, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    if x.dtype == tl.float64:
        # Python float arguments are inferred as fp32 by the Triton launcher.
        scale_f64 = scale_f64_bits.to(tl.int64).to(tl.float64, bitcast=True)
        y = x * scale_f64
    else:
        y = x * scale
    tl.store(y_ptr + offsets, y, mask=mask)


def _launch(x_contig: torch.Tensor, out_contig: torch.Tensor):
    n_elements = out_contig.numel()
    if n_elements == 0:
        return
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(x_contig.device):
        deg2rad_kernel[grid](
            x_contig,
            out_contig,
            n_elements,
            _SCALE,
            _SCALE_F64_BITS,
            BLOCK_SIZE=1024,
        )


def _deg2rad_impl(x: torch.Tensor):
    """Forward kernel without the autograd bridge.

    ``Deg2RadFunction.forward`` calls this directly so the autograd wrapper does
    not re-enter itself.
    """
    if x.is_floating_point():
        result_dtype = x.dtype
    else:
        result_dtype = torch.float32

    x_contig = x.to(result_dtype).contiguous()
    out = torch.empty_like(x_contig)
    _launch(x_contig.view(-1), out.view(-1))
    return out.view_as(x)


def deg2rad(x: torch.Tensor):
    logger.debug("GEMS DEG2RAD")
    # This Torch build has no standalone ``aten::deg2rad_backward`` schema, so a
    # differentiable input is routed through the FlagGems ``autograd.Function``
    # bridge to reach the Triton backward kernel. Pure forward calls (and the
    # in-place / out variants) keep their previous behaviour.
    if (
        isinstance(x, torch.Tensor)
        and x.requires_grad
        and torch.is_grad_enabled()
        and not x.is_complex()
    ):
        from flag_gems.ops.deg2rad_backward import Deg2RadFunction

        return Deg2RadFunction.apply(x)
    return _deg2rad_impl(x)


def deg2rad_(x: torch.Tensor):
    logger.debug("GEMS DEG2RAD_")
    if not x.is_floating_point():
        x.mul_(_SCALE)
        return x

    if x.is_contiguous():
        _launch(x.view(-1), x.view(-1))
    else:
        x_contig = x.contiguous()
        _launch(x_contig.view(-1), x_contig.view(-1))
        x.copy_(x_contig)
    return x


def deg2rad_out(x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS DEG2RAD_OUT")
    x_contig = x.to(out.dtype).contiguous()

    if out.is_contiguous():
        _launch(x_contig.view(-1), out.view(-1))
    else:
        out_contig = torch.empty_like(out, memory_format=torch.contiguous_format)
        _launch(x_contig.view(-1), out_contig.view(-1))
        out.copy_(out_contig)
    return out
