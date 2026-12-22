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

"""XPU override for ``aten::frobenius_norm.dim``.

``frobenius_norm`` is ``sqrt(sum(x * x, dim=dim))`` -- the L2 norm over ``dim``.
The generic kernel autotunes a ``[BLOCK_M, BLOCK_N]`` accumulator against the
NVIDIA config set; on XPU that never reaches the mask-free row-tile plan and the
``tl.sum`` over the inner tile axis dominates (measured ~0.08-0.42x against the
vendor native norm).

``frobenius_norm`` first compresses the reduced dims into the trailing axis
(``dim_compress``), so the row-reduce primitives already tuned in ``vector_norm``
apply verbatim:

1. **TLE row-reduce** (``tle.gpu`` copy, hardware DMA) -- the fastest path, used
   for the medium/large rows (``_tle_norm_plan``).
2. **tile / mask / chunk** plans (``_l2_dim_plan``) -- the tuned Triton fallback
   for shapes the TLE plan declines.
3. ``vector_norm`` itself for the remaining small shapes (launch-bound rows).

Two things stay local:

* **zero-size**: ``vector_norm`` computes ``M = x.numel() // N`` without the
  ``N > 0`` guard the generic path has, so a reduced dim of size 0 would divide
  by zero.  The generic ``frobenius_norm`` returns all-zero for ``N == 0 or
  M == 0``; that is pinned here before delegating.
* **fp64**: ``vector_norm`` rejects fp64, while ``frobenius_norm`` accepts it;
  fp64 keeps the generic kernel verbatim.
"""

import logging

import torch

from flag_gems.ops.frobenius_norm import frobenius_norm as _generic_frobenius_norm
from flag_gems.utils import dim_compress

from .vector_norm import (
    _l2_dim_launch,
    _l2_dim_plan,
    _tle_norm_launch,
    _tle_norm_plan,
    vector_norm,
)

logger = logging.getLogger(__name__)


def frobenius_norm(x, dim, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN FROBENIUS_NORM")
    dtype = x.dtype
    assert dtype in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.float64,
    ), f"frobenius_norm not implemented for {dtype}"

    if dtype is torch.float64:
        return _generic_frobenius_norm(x, dim, keepdim)

    shape = list(x.shape)
    dim = [d % x.ndim for d in dim]
    if len(set(dim)) != len(dim):
        raise RuntimeError(f"dim {dim} appears multiple times in the list of dims")

    N = 1
    for i in dim:
        N *= shape[i]
    M = x.numel() // N if N > 0 else 0

    if N == 0 or M == 0:
        out_shape = list(shape)
        for i in dim:
            out_shape[i] = 1
        out = torch.zeros(out_shape, dtype=dtype, device=x.device)
        if not keepdim:
            out = out.squeeze(dim=dim)
        return out

    x_c = dim_compress(x, dim)
    out_shape = list(shape)
    for i in dim:
        out_shape[i] = 1

    # ``_tle_norm_plan`` floors its row block at 16; when M < XBLOCK the padded
    # descriptor overruns the real rows and returns garbage (it is only sliced
    # off after the row-reduce, which has already mixed them in).  Skip TLE when
    # the plan's row block would exceed M.
    plan = _tle_norm_plan(M, N, dtype)
    if plan is not None and plan[0] <= M:
        xb, yb, ns = plan
        out = _tle_norm_launch(x_c, M, N, xb, yb, ns, dtype).view(out_shape)
    else:
        plan = _l2_dim_plan(M, N, wide=dtype in (torch.float16, torch.bfloat16))
        if plan is not None:
            out = _l2_dim_launch(x_c, M, N, plan, dtype).view(out_shape)
        else:
            out = vector_norm(x, ord=2, dim=dim, keepdim=True)

    if not keepdim:
        out = out.squeeze(dim=dim)
    return out
