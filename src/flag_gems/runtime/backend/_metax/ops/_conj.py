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

import logging

import torch

logger = logging.getLogger(__name__)


def _conj(input: torch.Tensor) -> torch.Tensor:
    """Complex conjugate of ``input`` as a zero-copy conjugate-bit view.

    ``aten::_conj`` is a pure view operation in eager PyTorch: it allocates a
    lightweight alias sharing the same storage and only toggles the tensor's
    conjugate bit (no element is read, moved or written). The generic FlagGems
    implementation instead launches a Triton kernel that materializes the
    conjugation with a full copy, which is both a semantic deviation from
    eager (``is_conj()``, shared storage, involution) and a large regression
    against the metadata-only native baseline: measured on MetaX C550, 11.4 ms
    for a 1G-element complex64 tensor where torch needs ~0.01 ms.

    Reproduce the zero-copy view with ``as_strided`` (shares storage) and flip
    the conjugate bit via ``torch._C._set_conj``, matching eager semantics:
    ``conj(x)`` sets the bit, ``conj(conj(x))`` clears it again, and the alias
    aliases ``x``'s storage so ``resolve_conj`` materializes on demand. This
    is the same approach already used by the MThreads and THead backends.
    """
    logger.debug("GEMS_METAX _CONJ")
    if not input.is_complex():
        raise RuntimeError("_conj only supports complex tensors")

    out = input.as_strided(input.size(), input.stride(), input.storage_offset())
    torch._C._set_conj(out, not input.is_conj())
    return out
