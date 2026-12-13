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
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


# Keep scalar fills for inference dtypes on the single-kernel path.
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_kernel(inp, mask, value):
    return tl.where(mask, value.to(inp.dtype), inp)


def _masked_fill(inp, mask, value, *, out=None):
    if mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_fill only supports boolean masks, but got {mask.dtype}"
        )
    if mask.device != inp.device:
        raise RuntimeError("masked_fill requires input and mask on the same device")
    if torch.is_tensor(value):
        if value.ndim != 0:
            raise RuntimeError("masked_fill only supports a 0-dimensional value tensor")
        value = value.item()

    if inp.dtype in _FAST_DTYPES and not isinstance(value, complex):
        value = float(value)
        if math.isfinite(value) and abs(value) > torch.finfo(inp.dtype).max:
            raise RuntimeError(
                f"value cannot be converted to {inp.dtype} without overflow"
            )
        if out is None:
            return masked_fill_kernel(inp, mask, value)
        return masked_fill_kernel(inp, mask, value, out0=out)

    # Convert the fill before selection. In particular, do not promote untouched
    # int64 values to float, or pass float64 fills as Triton FP32 scalars.
    fill = torch.scalar_tensor(value, dtype=inp.dtype, device="cpu")
    if inp.is_complex():
        # Triton where operates on the real and imaginary components together.
        mask = mask.unsqueeze(-1)
        fill = torch.view_as_real(fill).to(inp.device)
        real_inp = torch.view_as_real(inp)
        if out is not None:
            torch.where(mask, fill, real_inp, out=real_inp)  # allow-torch-compute
            return out
        return torch.view_as_complex(
            torch.where(mask, fill, real_inp)  # allow-torch-compute
        )
    return torch.where(mask, fill.to(inp.device), inp, out=out)  # allow-torch-compute


def masked_fill(inp, mask, value):
    logger.debug("GEMS_METAX MASKED_FILL")
    return _masked_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    logger.debug("GEMS_METAX MASKED_FILL_")
    return _masked_fill(inp, mask.expand(inp.shape), value, out=inp)
