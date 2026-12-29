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

import flag_gems
from flag_gems.ops.zeros import zero_

logger = logging.getLogger(__name__)


def _launch_zero_kernel(tensor: torch.Tensor):
    # Foreach reductions share the contiguous in-place zeroing entry.
    assert isinstance(tensor, torch.Tensor), "Expected a torch.Tensor"
    if tensor.device.type != flag_gems.device:
        raise ValueError(f"Tensor must be on {flag_gems.device} device")
    assert tensor.is_contiguous(), "Tensor must be contiguous"
    return zero_(tensor)


def _prepare_zero_out(self, out):
    if out.dtype != self.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {self.dtype}, got {out.dtype}"
        )
    if out.device != self.device:
        raise RuntimeError("zero.out input and output must be on the same device")
    if out.shape != self.shape:
        out.resize_(self.shape)
    return out


def zero(self):
    """Return a fresh zero tensor and preserve the input's values."""
    logger.debug("GEMS ZERO")
    return zero_(torch.empty_like(self))


def zero_out(self, *, out):
    logger.debug("GEMS ZERO_OUT")
    return zero_(_prepare_zero_out(self, out))
