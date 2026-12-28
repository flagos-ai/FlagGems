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

from flag_gems.ops.upsample_nearest1d import (
    upsample_nearest1d as _generic_upsample_nearest1d,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _strided_nearest1d(
    x,
    out,
    channels,
    width,
    target,
    inv_scale,
    batch_stride,
    channel_stride,
    sample_stride,
    numel,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    line = idx // target
    batch = line // channels
    channel = line % channels
    pos = idx % target
    # Match nearest (not nearest-exact) and clamp the last partial interval.
    src = tl.minimum((pos.to(tl.float32) * inv_scale).to(tl.int64), width - 1)
    offset = batch * batch_stride + channel * channel_stride + src * sample_stride
    values = tl.load(x + offset, mask=idx < numel, other=0.0)
    tl.store(out + idx, values, mask=idx < numel)


def upsample_nearest1d(input: torch.Tensor, output_size=None, scales=None):
    """Read strided FP32 channel and sample views directly on MetaX."""
    logger.debug("GEMS_METAX UPSAMPLE_NEAREST1D")
    if input.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        input = resolve_neg(input)
    if not (
        input.is_cuda
        and input.dtype == torch.float32
        and input.ndim == 3
        and not input.is_contiguous()
        and input.numel() > 0
        and (output_size is not None or scales is not None)
    ):
        # The generic kernel reads flattened row-major input.
        return _generic_upsample_nearest1d(input.contiguous(), output_size, scales)

    batch, channels, width = input.shape
    target = output_size[0] if output_size is not None else int(width * scales)
    if target <= 0 or (scales is not None and scales <= 0):
        return _generic_upsample_nearest1d(input.contiguous(), output_size, scales)
    inv_scale = width / target if scales is None else 1.0 / scales
    if target == width:
        inv_scale = 1.0
    out = torch.empty((batch, channels, target), device=input.device, dtype=input.dtype)
    with torch_device_fn.device(input.device):
        _strided_nearest1d[(triton.cdiv(out.numel(), 256),)](
            input,
            out,
            channels,
            width,
            target,
            inv_scale,
            *input.stride(),
            out.numel(),
            BLOCK=256,
        )
    return out
