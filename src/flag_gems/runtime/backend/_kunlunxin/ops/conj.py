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

from ._conj import _conj

logger = logging.getLogger(__name__)


def conj(input: torch.Tensor) -> torch.Tensor:
    """``aten::conj`` as a zero-copy conjugate-bit view.

    Eager PyTorch answers ``conj`` with the same lazy view as ``_conj`` (for
    real dtypes it aliases ``input`` unchanged), so nothing is read, moved or
    written. The generic implementation materialises the conjugation with a
    Triton kernel, which turns a metadata-only op into a full copy and is a
    large regression against the native baseline (0.009x measured here for a
    4096x4096 complex64 tensor). Delegate to the backend ``_conj``, which
    builds the view from raw metadata instead.
    """
    logger.debug("GEMS_KUNLUNXIN CONJ")
    if not input.is_complex():
        # Mirrors aten::conj: a real tensor is returned as an alias of itself.
        return input
    return _conj(input)
