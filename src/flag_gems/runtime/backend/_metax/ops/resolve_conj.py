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


def resolve_conj(A: torch.Tensor):
    logger.debug("GEMS_METAX RESOLVE_CONJ")
    if not A.is_conj():
        return A
    # A has the conj bit set: logical value = conj(storage).
    # resolve_conj materializes this into a contiguous tensor without the conj bit.
    #
    # The previous clone-based path recursed under flag_gems.use_gems (the perf
    # harness' candidate dispatch): flag_gems.clone -> _clone_impl -> the complex
    # branch calls inp.resolve_conj() -> this function -> clone -> ... Instead,
    # call the native composite implementation with the CUDA dispatch key
    # excluded, so neither the aten::resolve_conj nor the nested clone/copy_
    # dispatches can land back on the FlagGems registrations.
    with torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    ):
        # Deliberately call the native composite with CUDA dispatch excluded:
        # the FlagGems clone/copy_ registrations are what recurse here.
        return torch.ops.aten.resolve_conj.default(A)  # allow-torch-compute
