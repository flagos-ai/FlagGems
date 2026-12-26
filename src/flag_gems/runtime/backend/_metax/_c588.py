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

"""Launch small, contiguous, single-dtype C588 kernels on the current device."""

import os
from functools import lru_cache

import triton

from flag_gems.runtime import torch_device_fn

_LAUNCHERS = {}
_CAN_BIND = triton.__version__.startswith("3.6.") and not os.getenv("TRITON_INTERPRET")


@lru_cache(maxsize=16)
def is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


def launch(kernel, grid, tensors, scalars, num_warps=4):
    # Lite mode adds runtime parameters that only JITFunction.run supplies.
    if not _CAN_BIND or os.getenv("FLAGTREE_LITE_DIST"):
        kernel[grid](*tensors, *scalars, num_warps=num_warps)
        return

    # Callers use a fixed scalar signature per kernel. Include all constants,
    # grid dimensions and pointer alignment classes, including offset views.
    x = tensors[0]
    alignment = tuple(t.data_ptr() & 15 for t in tensors)
    key = (kernel, x.get_device(), x.dtype, alignment, grid, scalars, num_warps)
    run = _LAUNCHERS.get(key)
    if run is not None:
        # CompiledKernel[grid] resolves the current stream at each invocation.
        run(*tensors, *scalars)
        return

    compiled = kernel[grid](*tensors, *scalars, num_warps=num_warps)
    if compiled is not None:
        if len(_LAUNCHERS) >= 128:
            _LAUNCHERS.clear()
        _LAUNCHERS[key] = compiled[grid]
