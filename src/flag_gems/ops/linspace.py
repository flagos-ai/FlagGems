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

from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def linspace_kernel(
    out_ptr,
    out_stride0,
    start,
    mid,
    end,
    step_size,
    steps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < steps
    fw_mask = idx < mid
    fw_values = start + (step_size * idx)
    bd_values = end - step_size * (steps - idx - 1)

    out_val = tl.where(fw_mask, fw_values, bd_values)
    tl.store(out_ptr + idx * out_stride0, out_val, mask=mask)


def _linspace_empty(start, end, *, dtype, layout, device, pin_memory):
    # Native tensor-endpoint overloads validate rank before extracting Scalars,
    # even for an empty result. Keep this validation ahead of allocation.
    for endpoint in (start, end):
        if isinstance(endpoint, torch.Tensor):
            if endpoint.ndim != 0:
                raise RuntimeError(
                    "linspace only supports 0-dimensional start and end tensors"
                )
        elif not isinstance(endpoint, (int, float, complex)):
            raise TypeError(
                "linspace start and end must be numbers or 0-dimensional tensors"
            )
    # Meta dispatch never reads either endpoint, including a CPU tensor paired
    # with a meta tensor. Match its metadata-only dtype inference below.
    meta_endpoint = any(
        isinstance(endpoint, torch.Tensor) and endpoint.is_meta
        for endpoint in (start, end)
    )
    if not meta_endpoint:
        start = start.item() if isinstance(start, torch.Tensor) else start
        end = end.item() if isinstance(end, torch.Tensor) else end
    for endpoint in (start, end):
        if isinstance(endpoint, int) and not -(1 << 63) <= endpoint < (1 << 64):
            raise OverflowError("linspace scalar endpoint is out of range")

    if isinstance(start, complex) or isinstance(end, complex):
        if dtype is None:
            # Match the native default complex dtype, including default FP16.
            default_dtype = torch.get_default_dtype()
            if default_dtype == torch.float16:
                dtype = torch.complex32
            elif default_dtype == torch.float64:
                dtype = torch.complex128
            else:
                dtype = torch.complex64
        elif not isinstance(dtype, torch.dtype):
            raise TypeError("linspace dtype must be a torch.dtype")
        elif not dtype.is_complex:
            raise RuntimeError(
                "torch.linspace(): complex endpoints require a complex dtype"
            )

    # The public native API rejects sparse layouts even with meta endpoints;
    # the meta registration's allocation body alone does not enforce this.
    if meta_endpoint and isinstance(layout, torch.layout) and layout != torch.strided:
        raise RuntimeError("linspace only supports strided layout")

    out = torch.empty(
        (0,),
        dtype=dtype,
        layout=layout,
        device="meta" if meta_endpoint else device,
        pin_memory=pin_memory,
    )
    if out.layout != torch.strided:
        raise NotImplementedError("linspace only supports strided layout")
    return out


def linspace(
    start, end, steps, *, dtype=None, layout=None, device=None, pin_memory=None
) -> torch.Tensor:
    logger.debug("GEMS LINSPACE")
    # Limit this repair to ordinary Python integer zero. Other step types keep
    # their existing validation instead of accepting 0.0, False or index-like
    # objects merely because they compare equal to zero.
    if isinstance(steps, int) and not isinstance(steps, bool) and steps == 0:
        return _linspace_empty(
            start, end, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
        )
    assert steps >= 1, "steps must be >= 1"

    out = torch.empty(
        steps,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
    if steps == 1:
        return torch.fill(out, start)
    else:
        if isinstance(start, torch.Tensor):
            start = start.item()
        if isinstance(end, torch.Tensor):
            end = end.item()
        mid = steps // 2
        step_size = (float(end) - float(start)) / (steps - 1)
        # 128-element blocks launch one program per 256 bytes, and the MetaX
        # launch overhead makes that pathological for long sequences (a
        # 730M-step bf16 linspace spent ~17 ms mostly on the 5.7M-program
        # grid). Larger blocks cut it to ~5.8 ms (measured on C550: 4096
        # with 4 warps plateaus at 254 GB/s; small steps are unaffected).
        BLOCK_SIZE = 4096 if steps > 65536 else 128
        num_warps = 4 if BLOCK_SIZE > 128 else None
        grid = (triton.cdiv(steps, BLOCK_SIZE),)
        launch_kwargs = {"BLOCK_SIZE": BLOCK_SIZE}
        if num_warps is not None:
            launch_kwargs["num_warps"] = num_warps
        linspace_kernel[grid](
            out, out.stride(0), start, mid, end, step_size, steps, **launch_kwargs
        )
        return out
