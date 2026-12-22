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
"""GCU400 argsort dispatch.

Inside the mradix envelope (up to MAX_SORT_COLS = 262144 elements along the
sorted axis, fp32/fp16/bf16/int32/int16/int8/uint8/bool) this uses the
TLE-Struct + TLE-Raw radix rank kernels in sort_mradix.py (level-1 in one SIP's
L1 up to 56832 lanes, level-2 across a cluster's shared buffer up to 262144).
int64 rows up to 16384 lanes take the two-pass legacy kernel in
argsort_mradix_i64.py; everything larger, and int64 rows beyond that bound,
falls back to ``sort(...)[1]``.

Note that the generic ``flag_gems.ops.argsort`` cannot be the fallback here: its
merge-sort kernels do not compile for GCU (they trip an arith.select type
mismatch), which is why argsort had no working implementation on this backend
before the mradix path existed.
"""

import logging

import torch

from . import argsort_mradix as _argsort_mradix
from . import argsort_mradix_i64 as _argsort_mradix_i64
from .sort import sort

logger = logging.getLogger(__name__)


def argsort(inp, dim=-1, descending=False, stable=False):
    logger.debug("GEMS_ENFLAME_GCU400 ARGSORT")

    rank = max(inp.ndim, 1)
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-rank}, "
            f"{rank - 1}], but got {dim})"
        )
    if inp.ndim == 0:
        # A scalar has exactly one position; its only valid dims are 0 and -1.
        return torch.zeros((), dtype=torch.int64, device=inp.device)
    if inp.numel() == 0:
        return torch.empty(inp.shape, dtype=torch.int64, device=inp.device)

    n = inp.shape[dim]
    if n == 1:
        # A one-element axis ranks to 0 everywhere; skip the digit pipeline and
        # the position store entirely.
        return torch.zeros(inp.shape, dtype=torch.int64, device=inp.device)

    # MRADIX path. The kernel ranks a contiguous (rows, n) view of the sorted
    # axis, so a non-last `dim` is moved last and the result moved back; that
    # keeps it on the same kernel instead of the generic fallback. The mradix
    # sort is a stable LSD radix by construction, which is exactly the tie-break
    # `stable=True` asks for; `stable=False` may return any tie order, so the
    # same kernel serves both.
    _ = stable
    # int64 is ranked by the legacy two-pass 32-bit kernel (it also has a
    # 16384-lane envelope); the new kernels cover the 8/16/32-bit dtypes.
    i64_path = inp.dtype == torch.int64 and n <= _argsort_mradix_i64.MAX_SORT_COLS
    new_path = (
        _argsort_mradix.argsort_mradix_dtype_ok(inp.dtype)
        and n <= _argsort_mradix.MAX_SORT_COLS
    )
    if i64_path or new_path:
        moved_axis = dim != -1 and dim != rank - 1
        if moved_axis:
            # A non-last `dim` is moved last and the result moved back, so it
            # still runs the mradix kernel instead of the generic fallback
            # (which is both slower and does not match torch's comparison order
            # for +-0.0 / NaN, see _to_sort_key).
            moved = inp.movedim(dim, -1)
            out_shape = moved.shape
            flat = moved.contiguous().reshape(-1, n)
        else:
            # The common case stays on metadata-only ops: a contiguous input is
            # returned as is by contiguous() and reshaped as a view, which
            # matters because a small row set only takes a few microseconds.
            out_shape = inp.shape
            flat = inp.contiguous().reshape(-1, n)
        if i64_path:
            # int64 ranks through two 32-bit region passes per row (low word,
            # then high word) instead of the generic 64-bit radix fallback.
            idx = _argsort_mradix_i64.argsort_mradix_i64(flat, descending)
        else:
            idx = _argsort_mradix.argsort_mradix(flat, descending)
        if idx.dtype != torch.int64:
            idx = idx.to(torch.int64)
        idx = idx.reshape(out_shape)
        if moved_axis:
            idx = idx.movedim(-1, dim).contiguous()
        return idx

    # Generic radix. sort() owns the dtypes the mradix envelope does not cover
    # (int64 rows above the legacy bound) and rows beyond the L2 window.
    return sort(inp, dim=dim, descending=descending)[1]
