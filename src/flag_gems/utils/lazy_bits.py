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

"""Tensors that carry a lazy conjugate or negative bit."""

import torch


def physical_view(tensor):
    """``tensor`` without its conjugate or negative bit, and the two bits.

    The storage of such a view holds the values without the bit, which a kernel reads as
    they are. The bits are cleared on a new metadata-only view, never on the caller's
    object: ``conj`` and ``resolve_conj`` may be registered compute operators.
    """
    conjugate, negative = tensor.is_conj(), tensor.is_neg()
    if conjugate or negative:
        tensor = tensor.as_strided(
            tensor.shape, tensor.stride(), tensor.storage_offset()
        )
        torch._C._set_conj(tensor, False)
        torch._C._set_neg(tensor, False)
    return tensor, conjugate, negative
