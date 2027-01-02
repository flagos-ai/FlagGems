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

from functools import cache

import torch


@cache
def _needs_fake_rule():
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Some Torch releases use a factory rule that adds a device argument to
    # this overload, whose schema has only self, size, and out.
    with FakeTensorMode(allow_fallback_kernels=False):
        src = torch.empty(1, device="cpu")
        out = torch.empty_like(src)
        try:
            torch.ops.aten.new_zeros.out(src, (1,), out=out)
        except RuntimeError as exc:
            return "expected at most 3 argument(s) but received 4 argument(s)" in str(
                exc
            )
    return False


def _fake_new_zeros_out(mode, _op, _types, args, kwargs):
    size = args[1] if len(args) > 1 else kwargs["size"]
    out = kwargs["out"]
    if tuple(out.shape) != tuple(size):
        with mode:
            out.resize_(size)
    return out


def register_new_zeros_out_fake(lib):
    register = getattr(torch.library, "register_torch_dispatch", None)
    if register is None:
        return

    try:
        from torch._library.simple_registry import find_torch_dispatch_rule
    except ImportError:
        return
    from torch._subclasses.fake_tensor import FakeTensorMode

    op = torch.ops.aten.new_zeros.out
    if find_torch_dispatch_rule(op, FakeTensorMode) is None and _needs_fake_rule():
        register(op, FakeTensorMode, _fake_new_zeros_out, lib=lib)
