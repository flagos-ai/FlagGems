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

from flag_gems.ops.unfold_backward import unfold_backward as _generic_unfold_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _overlap_add_16(
    grad,
    out,
    width,
    frames,
    batch_stride,
    frame_stride,
    sample_stride,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    # At most four windows cover a sample. Walk them in frame order so
    # overlapping gradients do not require atomics or a zero-filled output.
    for i in tl.static_range(4):
        frame = pos // 4 - 3 + i
        sample = pos - 4 * frame
        valid = (pos < width) & (frame >= 0) & (frame < frames)
        offset = batch * batch_stride + frame * frame_stride + sample * sample_stride
        acc += tl.load(grad + offset, mask=valid, other=0.0)
    tl.store(out + batch * width + pos, acc, mask=pos < width)


def unfold_backward(grad_in: torch.Tensor, input_sizes, dim: int, size: int, step: int):
    """Read strided FP32 windows directly for 16-point, hop-four overlap-add."""
    logger.debug("GEMS_METAX UNFOLD_BACKWARD")
    if grad_in.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        grad_in = resolve_neg(grad_in)
    sizes = tuple(input_sizes)
    if not (
        grad_in.is_cuda
        and grad_in.dtype == torch.float32
        and len(sizes) == 2
        and dim in (1, -1)
        and size == 16
        and step == 4
        and sizes[1] >= 16
        and sizes[0] <= 65535
        and grad_in.shape == (sizes[0], (sizes[1] - 16) // 4 + 1, 16)
    ):
        # The generic kernel reads its input in flattened row-major order.
        return _generic_unfold_backward(grad_in.contiguous(), sizes, dim, size, step)

    batch, width = sizes
    out = torch.empty(sizes, device=grad_in.device, dtype=grad_in.dtype)
    if batch:
        with torch_device_fn.device(grad_in.device):
            _overlap_add_16[(triton.cdiv(width, 256), batch)](
                grad_in, out, width, grad_in.size(1), *grad_in.stride(), BLOCK=256
            )
    return out
