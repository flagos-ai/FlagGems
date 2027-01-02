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

from flag_gems.ops._standard_gamma_grad import (
    _check_standard_gamma_grad_inputs,
    _make_standard_gamma_grad_kernel,
)
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# The Taylor, Rice and rational branches all need live fp32 intermediates.
# Limit this kernel's tile to fit the 192 KiB UB on Ascend 910B.
_standard_gamma_grad_kernel = _make_standard_gamma_grad_kernel(
    replace(get_codegen_config(), max_tile_size=128)
)


def standard_gamma_grad(self_grad, output):
    logger.debug("GEMS_ASCEND STANDARD_GAMMA_GRAD")
    _check_standard_gamma_grad_inputs(self_grad, output)
    return _standard_gamma_grad_kernel(self_grad, output)
