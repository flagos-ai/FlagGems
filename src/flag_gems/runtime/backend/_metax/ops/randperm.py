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

"""MetaX randperm: route to the native ATen kernel.

The generic path draws a random key per element and runs a Triton LSD radix
sort over it (multiple digit passes with decoupled lookback scans). On C550
that measures geo 0.27 vs eager torch.randperm - the MACA native kernel is a
fused Thrust-style radix sort that is 1-4x faster at every size. Small n
(<=4096, the nvidia fast path) also loses: 0.23ms vs 0.085ms.
"""

import logging

import torch

logger = logging.getLogger(__name__)

# DispatchKeySet to redispatch to the native ATen implementation.
# The flaggems override lives on CompositeExplicitAutograd, so that keyset
# would fail to bypass it; the CUDA keyset reaches the MACA kernel directly.
_FALLBACK_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)


def randperm(
    n,
    *,
    generator=None,
    out=None,
    dtype=torch.int64,
    layout=torch.strided,
    device=None,
    requires_grad=False,
    pin_memory=False,
):
    logger.debug("GEMS_METAX RANDPERM")
    if out is not None:
        # The out variant keeps the generic path: the native out overload has
        # a different schema and the generic implementation handles it.
        from flag_gems.ops.randperm import randperm as _common_randperm

        return _common_randperm(
            n,
            generator=generator,
            out=out,
            dtype=dtype,
            layout=layout,
            device=device,
            requires_grad=requires_grad,
            pin_memory=pin_memory,
        )
    return torch.ops.aten.randperm.default.redispatch(  # allow-torch-compute
        _FALLBACK_KEYSET,
        n,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
