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


"""Low-overhead launch of plain Ascend JIT kernels with a 1-D grid."""

import os

from triton.runtime import driver

from flag_gems.runtime import torch_device_fn

try:
    from triton import knobs
except ImportError:
    knobs = None

# Cache handles, never tensors, streams or results. Limit dynamic shape churn.
_CACHE = {}
_PID = os.getpid()


def launch(kernel, blocks, tensors, params):
    """Launch a plain @triton.jit kernel with tensor args then scalar args.

    All tensors are on one NPU. Specializations differ by device, dtype,
    pointer alignment and scalar values. The first launch uses Triton's own
    compilation path. Graph capture must always see the caller's stream.
    """
    device = tensors[0].device.index
    if device != torch_device_fn.current_device():
        with torch_device_fn.device(device):
            kernel[(blocks,)](*tensors, *params)
        return
    global _PID
    if _PID != os.getpid():
        _CACHE.clear()
        _PID = os.getpid()
    grid = (blocks, 1, 1)
    if knobs is None or getattr(kernel, "pre_run_hooks", None):
        kernel[grid](*tensors, *params)
        return
    key = (kernel, device, params, tuple((x.dtype, x.data_ptr() % 16) for x in tensors))
    cached = _CACHE.get(key)
    if cached is None:
        compiled = kernel[grid](*tensors, *params)
        if compiled is not None and hasattr(compiled, "packed_metadata"):
            if len(_CACHE) >= 256:
                _CACHE.clear()
            _CACHE[key] = compiled
        return
    stream = driver.active.get_current_stream(device)
    runtime = knobs.runtime
    metadata = (
        cached.launch_metadata(grid, stream, *tensors, *params)
        if runtime.launch_enter_hook
        else None
    )
    cached.run(
        blocks,
        1,
        1,
        stream,
        cached.function,
        cached.packed_metadata,
        metadata,
        runtime.launch_enter_hook,
        runtime.launch_exit_hook,
        *tensors,
        *params,
    )
