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

"""Rules of PyTorch's own autograd that an operator has to match."""

import torch
from packaging.version import parse as _parse_version


def fmin_fmax_tie_rule():
    """How PyTorch splits the gradient of ``fmin`` and ``fmax`` between two inputs.

    ``tools/autograd/derivatives.yaml`` of PyTorch changed the rule twice:

    * ``0``, before 2.14: the selected input takes the whole gradient. That is
      the smaller (``fmin``) or larger (``fmax``) value, else the input that is
      not NaN; two NaNs select ``self``.
    * ``1``, 2.14: two equal values share the gradient, and the selection is a
      plain comparison, so a NaN input takes the whole gradient on both sides.
    * ``2``, from 2.15 on: two equal values share it and the selection is back.
    """
    version = _parse_version(torch.__version__)
    if version < _parse_version("2.14"):
        return 0
    return 1 if version < _parse_version("2.15") else 2
