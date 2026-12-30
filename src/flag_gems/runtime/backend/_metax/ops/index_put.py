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

from flag_gems.ops.index_put import index_put as _common_put
from flag_gems.ops.index_put import index_put_ as _common_put_

logger = logging.getLogger(__name__)

# DispatchKeySet to redispatch to the native ATen implementation,
# bypassing our registered dispatch override (avoids recursion).
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _half_accumulate(inp, values, accumulate):
    # Half-precision accumulation with duplicate indices needs an fp32
    # workspace: fp16 atomics round on every addition and drift beyond the
    # accuracy tolerance (see #7205). The native ATen kernel on MetaX
    # accumulates in the storage dtype, so keep the generic implementation
    # (which widens to fp32) for this case.
    return (
        accumulate
        and inp.dtype in (torch.float16, torch.bfloat16)
        and isinstance(values, torch.Tensor)
    )


def _index_put_full_mask(inp, indices, values, accumulate):
    # Direct full-mask provider: the native ATen kernel consumes the boolean
    # mask without expanding it to coordinate tensors.
    return torch.ops.aten.index_put.default.redispatch(  # allow-torch-compute
        _FALLBACK_KEYSET, inp, list(indices), values, accumulate
    )


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_METAX INDEX_PUT")
    indices = list(indices)
    if _half_accumulate(inp, values, accumulate) or any(
        index is None for index in indices
    ):
        return _common_put(inp, indices, values, accumulate)
    if len(indices) == 1 and isinstance(indices[0], torch.Tensor):
        if indices[0].dtype == torch.bool:
            return _index_put_full_mask(inp, indices, values, accumulate)
        if indices[0].dtype == torch.uint8:
            return _common_put(inp, indices, values, accumulate)
    return torch.ops.aten.index_put.default.redispatch(  # allow-torch-compute
        _FALLBACK_KEYSET, inp, indices, values, accumulate
    )


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_METAX INDEX_PUT_")
    indices = list(indices)
    if _half_accumulate(inp, values, accumulate) or any(
        index is None for index in indices
    ):
        return _common_put_(inp, indices, values, accumulate)
    return torch.ops.aten.index_put_.default.redispatch(  # allow-torch-compute
        _FALLBACK_KEYSET, inp, list(indices), values, accumulate
    )


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_METAX _INDEX_PUT_IMPL_")
    return index_put_(inp, indices, values, accumulate)
