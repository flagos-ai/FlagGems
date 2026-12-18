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

"""Kunlunxin (XPU) override of ``frobenius_norm``.

``frobenius_norm`` is exactly ``||x||_2`` over a set of dims, so the override
routes the floating-point cases through ``vector_norm``: its trailing-dim L2
path reduces a contiguous ``(m, n)`` view with a single row kernel instead of
the generic KernelGen kernel's per-shape autotune over a masked 2D tile. For a
single non-trailing axis ``vector_norm`` reaches the same pointer path the
generic implementation uses (a ``dim_compress`` copy followed by a row
reduce); the fold path in ``_l2_middle_dim`` is taken when it applies.

Everything the fast paths do not cover (empty inputs, float64, other dtypes)
goes back to the generic implementation unchanged.
"""

import logging

import torch

from flag_gems.ops.frobenius_norm import frobenius_norm as _generic_frobenius_norm

from .vector_norm import vector_norm

logger = logging.getLogger(__name__)

_FROBENIUS_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


def frobenius_norm(x, dim, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN FROBENIUS_NORM")
    if x.ndim > 0 and x.numel() > 0 and x.dtype in _FROBENIUS_FAST_DTYPES:
        dim = [d % x.ndim for d in dim]
        if len(set(dim)) != len(dim):
            raise RuntimeError(f"dim {dim} appears multiple times in the list of dims")
        return vector_norm(x, 2, dim=dim, keepdim=keepdim)
    return _generic_frobenius_norm(x, dim, keepdim)
