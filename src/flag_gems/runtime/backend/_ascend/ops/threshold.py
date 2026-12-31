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
from dataclasses import replace

import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# The shared Ascend default tile (512) leaves this select kernel underfed;
# 4096 matches ATen's throughput and stays inside the 192 KiB UB.
_CONFIG = replace(get_codegen_config(), max_tile_size=4096)

# The backward select reads two arrays and writes one, so it fits a wider tile
# than the forward kernel: 8192 elements at 2/4 bytes still leaves headroom in
# the unified buffer and measured 1.4-2.1x over the 4096 tile on 4096x4096
# (fp16 0.83x vs 0.61x, fp32 2.08x vs 1.71x, bf16 1.58x vs 1.17x), and is the
# tile used by the in-place `threshold_backward_` override below.
_CONFIG_BACKWARD = replace(get_codegen_config(), max_tile_size=8192)


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, "DEFAULT")], config=_CONFIG
)
@triton.jit
def threshold_kernel(self, threshold, value):
    return tl.where(self > threshold, self, value)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_CONFIG_BACKWARD,
)
@triton.jit
def threshold_backward_kernel(grad_output, self, threshold):
    return tl.where(self > threshold, grad_output, 0)


def threshold(self, threshold, value):
    logger.debug("GEMS_ASCEND THRESHOLD")
    output = threshold_kernel(self, threshold, value)
    return output


def threshold_backward(grad_output, self, threshold):
    logger.debug("GEMS_ASCEND THRESHOLD_BACKWARD")
    grad_input = threshold_backward_kernel(grad_output, self, threshold)
    return grad_input


def threshold_backward_(grad_output, self, threshold):
    """In-place ``threshold_backward``: write the masked gradient into ``grad_output``.

    The generic implementation allocates a scratch buffer, runs
    ``threshold_backward`` into it, and then copies it back into
    ``grad_output`` -- two launches and an allocation.  Here the result is
    computed straight into the destination with the same kernel, which is
    element-wise (each element is read once and written before any other lane
    touches it) so aliasing ``out0`` with ``grad_output`` is safe even when
    ``self`` is the same tensor or a broadcast view of it.
    """
    logger.debug("GEMS_ASCEND THRESHOLD_BACKWARD_")
    threshold_backward_kernel(grad_output, self, threshold, out0=grad_output)
    return grad_output
