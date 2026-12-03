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


import torch

from flag_gems.ops.sort import sort_stable as baseline
from flag_gems.runtime.backend.bf16_sort import load_bf16_sort

_sort = load_bf16_sort(__file__)
_devices = (
    frozenset(
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(i) == (9, 0)
    )
    if _sort
    else frozenset()
)


def sort_stable(inp, *, stable, dim=-1, descending=False):
    if (
        _sort is not None
        and stable
        and inp.dtype == torch.bfloat16
        and inp.ndim
        and -inp.ndim <= dim < inp.ndim
        and inp.device.index in _devices
    ):
        width = inp.shape[dim]
        rows = inp.numel() // width if width else 0
        if 0 < rows <= 65535 and (
            1 < width <= 4096 or (16384 <= width <= 262144 and rows >= 4)
        ):
            return _sort(inp, dim, descending)
    return baseline(inp, stable=stable, dim=dim, descending=descending)
