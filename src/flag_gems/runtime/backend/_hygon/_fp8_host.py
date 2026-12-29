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

"""Shared preload state for both public and vendor imports of gfx938 FP8 GEMM."""

import torch
import triton

operators = None
_fallback_library = None


def register_fallback(fn):
    # Vendor imports and fully qualified imports share this registration.
    global _fallback_library
    if _fallback_library is None and hasattr(
        torch.ops.flag_gems, "_hygon_fp8_fallback"
    ):
        lib = torch.library.Library("flag_gems", "IMPL", "CUDA")
        lib.impl("_hygon_fp8_fallback", fn)
        _fallback_library = lib


def _extension():
    # Older and non-HCU builds may provide c_operators without this adapter.
    from flag_gems import config

    if not config.use_c_extension:
        return None
    return getattr(config.c_operators, "_hygon_fp8_host", None)


def hooks_active():
    knobs = triton.knobs
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    chain = getattr(knobs, "HookChain", None)
    return (enter is not None and (type(enter) is not chain or enter.calls)) or (
        leave is not None and (type(leave) is not chain or leave.calls)
    )
