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
# TX81 sort: use the native torch implementation.

import logging

import torch

logger = logging.getLogger(__name__)


def sort(inp, dim=-1, descending=False):
    # Callers (including the test suite) compare against a stable reference and
    # require deterministic tie ordering, so always sort stably.
    logger.debug("GEMS_TSINGMICRO_TX81 SORT")
    return torch.sort(  # allow-torch-compute
        inp, dim=dim, descending=descending, stable=True
    )


def sort_stable(inp, *, stable, dim=-1, descending=False):
    # The shared kernel only implements a stable sort and ignores ``stable``.
    return torch.sort(  # allow-torch-compute
        inp, dim=dim, descending=descending, stable=True
    )
