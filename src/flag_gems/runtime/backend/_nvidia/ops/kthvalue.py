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
#
import logging
from functools import lru_cache

import torch

from flag_gems.ops.kth_order_stat import radix_kthvalue, use_radix_kthvalue
from flag_gems.ops.kthvalue import kthvalue as generic_kthvalue

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _is_sm90(device):
    return torch.cuda.get_device_capability(device) == (9, 0)


def kthvalue(inp, k, dim=-1, keepdim=False):
    logger.debug("GEMS_NVIDIA KTHVALUE")
    if use_radix_kthvalue(inp, k, dim) and _is_sm90(inp.device):
        return radix_kthvalue(inp, k, dim, keepdim)
    return generic_kthvalue(inp, k, dim, keepdim)
