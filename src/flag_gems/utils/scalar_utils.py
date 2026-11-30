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


def wrap_scalar_to_dtype(scalar, dtype):
    """Apply ATen's wrapped-number semantics to an integral scalar operand.

    ATen treats a Python scalar as a "wrapped number" whose dtype is the
    tensor's own dtype: before an elementwise op the scalar is converted to
    that dtype, so an out-of-range value wraps modulo 2**bits (e.g. an
    int8 tensor compared against 2147483647 actually compares against -1).
    Floating-point scalars are unaffected (they promote the comparison), and
    so are floating-point and bool tensors.

    Comparison operators convert silently; arithmetic operators follow the
    same rule (add(int8_tensor, 200) == -55), so this helper applies to any
    scalar entry point that must mirror native semantics.
    """
    if not isinstance(scalar, int) or isinstance(scalar, bool):
        return scalar
    if dtype.is_floating_point or dtype == torch.bool:
        return scalar
    info = torch.iinfo(dtype)
    bits = info.bits
    return (scalar - int(info.min)) % (2**bits) + int(info.min)
