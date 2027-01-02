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

from functools import lru_cache

import torch
import triton

from flag_gems.runtime import torch_device_fn


@lru_cache(maxsize=16)
def _supported(dev):
    props = torch_device_fn.get_device_properties(dev)
    return props.major == 9 and props.multi_processor_count == 132


def _eligible(*xs, training=False):
    if torch.compiler.is_compiling() or any(
        (
            type(t) is not torch.Tensor
            and not (training and type(t) is torch.nn.Parameter)
        )
        or t.layout != torch.strided
        or t.is_neg()
        or t.device != xs[0].device
        or t.data_ptr() == 0
        for t in xs
    ):
        return False
    dev = xs[0].device
    if dev.type not in ("cuda", "flagos") or triton.__version__ not in (
        "3.2.0",
        "3.6.0",
        "3.7.1",
    ):
        return False
    if (
        torch.is_autocast_enabled(dev.type)  # allow-torch-compute: TLS query
        or torch_device_fn.current_device() != dev.index
    ):
        return False
    return _supported(dev)
