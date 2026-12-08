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
"""Kunlunxin (XPU) override for aten::multi_margin_loss.

The master kernels guard the indirect target access with ``tl.device_assert``,
which lowers to a ``__assert_fail`` call. The XPU linker does not provide that
symbol, so every launch fails with

    ld.lld: error: undefined symbol: __assert_fail

before any kernel runs. The shared implementation already has a backend escape
hatch for exactly this situation: ``_REQUIRES_SYNCHRONOUS_TARGET_CHECK``
validates the target range in a separate pre-launch kernel (and raises from the
host) instead of emitting a device assertion. Flipping the two module flags -
which the entry points read on every call - reuses that path without touching
the shared operator implementation.
"""

import importlib

_generic = importlib.import_module(
    "flag_gems.ops.multi_margin_loss"
)  # the module, not the kernel

_generic._REQUIRES_SYNCHRONOUS_TARGET_CHECK = True
_generic._USE_DEVICE_ASSERT = False

# ``debug=True`` makes Triton instrument every masked load/store with a device
# assertion, which is the same missing ``__assert_fail`` symbol. The kernels are
# launched through their module-level LibEntry wrappers, so clearing the flag on
# the wrapped JITFunction is enough; Triton reads it again on every launch.
for _name in ("_multi_margin_loss_kernel", "_multi_margin_loss_backward_kernel"):
    getattr(_generic, _name).jit_function.debug = False

multi_margin_loss = _generic.multi_margin_loss
multi_margin_loss_out = _generic.multi_margin_loss_out
multi_margin_loss_backward = _generic.multi_margin_loss_backward
multi_margin_loss_backward_out = _generic.multi_margin_loss_backward_out
