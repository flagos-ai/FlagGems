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
import logging

import torch

logger = logging.getLogger(__name__)


def _conj(input: torch.Tensor) -> torch.Tensor:
    """Complex conjugate of ``input`` as an eager-PyTorch view.

    ``aten::_conj`` is a pure view operation in eager PyTorch: it allocates a
    storage-sharing alias and toggles the tensor's conjugate bit, reading and
    writing no data (~0.001 ms regardless of size). The generic FlagGems
    implementation instead launches a Triton copy kernel; on BI-V150 the
    copy runs at full memory bandwidth (~540 GB/s) yet is thousands of times
    slower than the view at large sizes. complex64, complex128 and complex32
    all materialize conjugate-bit views correctly on this backend
    (``resolve_conj`` and arithmetic read the logical conjugate values), so
    reproduce the zero-copy view here, matching the THead and MThreads
    backends.
    """
    logger.debug("GEMS_ILUVATAR _CONJ")
    if not input.is_complex():
        raise RuntimeError("_conj only supports complex tensors")

    # conj(conj(x)) = x: toggling the bit on a storage-sharing alias is the
    # involution for both directions.
    out = input.as_strided(input.size(), input.stride(), input.storage_offset())
    torch._C._set_conj(out, not input.is_conj())
    return out
