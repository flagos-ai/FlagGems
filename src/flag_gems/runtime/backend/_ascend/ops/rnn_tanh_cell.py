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

"""Single-step tanh RNN cell, Ascend wrapper.

When input_size == 0 the shared kernel's tl.dot reduction makes zero trips
and the accumulator is undefined (the output tile is garbage on NPU).
Pad to a single dummy column of zeros so the kernel always executes at
least one trip, contributing nothing to the result — identical workaround
to the Kunlunxin backend.
"""

import logging

import torch

from flag_gems.ops.rnn_tanh_cell import rnn_tanh_cell as _rnn_tanh_cell

logger = logging.getLogger(__name__)


def rnn_tanh_cell(input, hx, w_ih, w_hh, b_ih=None, b_hh=None):
    logger.debug("GEMS_ASCEND RNN_TANH_CELL")
    if input.dim() >= 2 and input.shape[1] == 0:
        input = torch.zeros((input.shape[0], 1), dtype=input.dtype, device=input.device)
        w_ih = torch.zeros((w_ih.shape[0], 1), dtype=w_ih.dtype, device=w_ih.device)
    return _rnn_tanh_cell(input, hx, w_ih, w_hh, b_ih, b_hh)
