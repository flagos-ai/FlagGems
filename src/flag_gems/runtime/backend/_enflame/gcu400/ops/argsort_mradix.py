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
"""GCU400 stable argsort over the last dimension via sort_mradix's kernels.

Ported from the Enflame kurama tree
(``triton_gcu/test/triton36/python/triton/gcu_tle/raw/tops/07-l1-argsort.py``),
extended to the level-2 cluster kernel so rows up to 262144 lanes use the same
hardware MRADIX rank path with the value export switched off. Floating-point
keys are canonicalised (NaN -> quiet NaN, -0.0 -> +0.0) so stable ties match
torch's comparison order.
"""

import logging
import os

import torch
import triton

from . import sort_mradix as _S

logger = logging.getLogger(__name__)

HAS_TLE_RAW = _S.HAS_TLE_RAW
MAX_SORT_COLS = getattr(_S, "L2_MAX_N", 262144)
NUM_WARPS = 1

SUPPORTED_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)


_NARROW_QUERY = None


def _int64_is_narrow(t):
    """Was ``t`` allocated with narrow (compact int32) int64 storage?

    torch_gcu records the decision on the storage at allocation and exposes it
    per tensor; the environment is only a fallback, because
    ``AllowINT64AndUINT64Ctx`` can flip it mid-process.
    """
    global _NARROW_QUERY
    if _NARROW_QUERY is None:
        try:
            from torch_gcu import _C as _gcu_c
        except ImportError:
            _gcu_c = None
        _NARROW_QUERY = getattr(_gcu_c, "_is_gcu_narrow_type", False)
    if _NARROW_QUERY:
        return bool(_NARROW_QUERY(t))
    env = os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64", "")
    if env in ("true", "false"):
        return env == "false"
    try:
        enabled = int(env or 0) != 0
    except ValueError:
        enabled = False
    return not enabled


def _compact_int32_view(t64):
    """Metadata-only int32 alias of a narrow int64 tensor's value row.

    ``view(torch.int32)`` reports 2N words, but only the first N are the values
    (the compact layout), hence the flat take before reshaping.
    """
    flat = t64.view(-1)
    return flat.view(torch.int32)[: flat.numel()].view(t64.shape)


def _index_output(x, out_idx):
    """Pick what the kernel writes and what to return.

    S3 writes both int64 layouts in place, so no widening pass is needed:

    - int32 ``out_idx``: written directly;
    - narrow int64 result (default runtime): the kernel writes its int32 value
      row through the compact alias;
    - real int64 result (``TORCH_GCU_ENABLE_INT64_AND_UINT64``): the kernel
      writes the tensor itself; ``tl.store`` widens the int32 payload to the
      pointer's element type.

    Any other ``out_idx`` (non-contiguous, other dtype/device) gets an int32
    scratch that ``_finish_idx`` copies into it.

    Returns ``(result, write_target)``; ``result`` is None for the scratch path.
    """
    if out_idx is not None and out_idx.dtype == torch.int32:
        return None, out_idx
    if out_idx is None:
        cand = torch.empty(x.shape, device=x.device, dtype=torch.int64)
    elif (
        out_idx.dtype == torch.int64
        and out_idx.is_contiguous()
        and out_idx.device == x.device
    ):
        cand = out_idx
    else:
        return None, torch.empty(x.shape, device=x.device, dtype=torch.int32)
    if not _int64_is_narrow(cand):
        return cand, cand
    return cand, _compact_int32_view(cand)


def _result(out64, out_idx, idx_out):
    """The in-place result, or the int32 scratch widened by ``_finish_idx``."""
    if out64 is not None:
        return out64
    return _S._finish_idx(out_idx, idx_out)


def argsort_mradix_dtype_ok(dtype):
    """Would the mradix kernel accept a row of this dtype?"""
    return HAS_TLE_RAW and dtype in SUPPORTED_DTYPES


def argsort_mradix_supported(x):
    """Is ``x`` inside the argsort envelope?"""
    if not argsort_mradix_dtype_ok(x.dtype):
        return False
    if x.ndim < 1 or x.numel() == 0:
        return False
    n = x.shape[-1]
    if n <= 0 or n > MAX_SORT_COLS:
        return False
    if not x.is_contiguous():
        return False
    return True


def _argsort_envelope_ok(n, max_block_n):
    """Mirror sort_last_dim's automatic L1/L2 routing checks."""
    if n > _S.L1_POW2_MAX:
        l1_limit = min(max_block_n, _S.L1_NONPOW2_MAX)
        if n > l1_limit and n > _S.L2_MAX_N:
            return False
    return True


def argsort_mradix(x, descending, out_idx=None):
    """Stable argsort along the last dim; returns int64 ``indices``.

    ``x`` is a contiguous view; any leading dims are flattened into rows.
    """
    logger.debug("GEMS_ENFLAME_GCU400 ARGSORT_MRADIX")
    orig_dtype = x.dtype
    if orig_dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"{orig_dtype} is not supported: the radix rank is a 32-bit "
            f"operation (use {', '.join(str(d) for d in SUPPORTED_DTYPES)})"
        )
    if orig_dtype == torch.bool:
        x = x.view(torch.uint8)
    n, n_seg = _S._row_shape(x)
    if not _argsort_envelope_ok(n, _S.DEFAULT_MAX_BLOCK_N):
        raise ValueError(f"N={n} exceeds the mradix argsort envelope")

    block_n = max(512 // x.element_size(), triton.next_power_of_2(n))
    n_align = -(-n // 128) * 128
    trim = n_align < block_n
    l1_limit = min(_S.DEFAULT_MAX_BLOCK_N, _S.L1_NONPOW2_MAX)
    if n <= _S.L1_POW2_MAX:
        use_l2 = False
    else:
        use_l2 = n > l1_limit

    out64, idx_out = _index_output(x, out_idx)
    if n == 1:
        idx_out.zero_()
        return _result(out64, out_idx, idx_out)

    if use_l2:
        l2_n_align, l2_block_n, l2_span = _S.l2_plan(
            n, vec_elems=512 // x.element_size()
        )
        if (_S.L2_SIPS - 1) * l2_span >= l2_n_align:
            raise ValueError(f"N={n} is too small for the level-2 layout")
        with _S._LegacyCommonIR():
            _S._sort_l2_radix[(min(_S.L2_BLOCKS, n_seg),)](
                x,
                idx_out,
                idx_out,
                n,
                l2_n_align,
                n_seg,
                DESC=descending,
                BLOCK_N=l2_block_n,
                SPAN=l2_span,
                LPS=_S._l2_lps(l2_n_align),
                RADIX_BITS=_S.RADIX_BITS,
                mesh=_S._L2_MESH,
                NW=_S.L2_NUM_WARPS,
                EXPORT_VALUE=False,
                CANON_FLOAT=True,
                num_warps=_S.L2_NUM_WARPS,
                num_ctas=1,
            )
    elif n <= _S.L1_POW2_MAX:
        grid = (min(_S.GRID_SIZE, n_seg),)
        _S._sort_l1_radix[grid](
            x,
            idx_out,
            idx_out,
            n,
            n_align,
            n_seg,
            BLOCK_N=block_n,
            DESC=descending,
            EXPORT_VALUE=False,
            PAD_VALUE=_S.pad_value_for(orig_dtype, descending),
            TRIM=trim,
            RADIX_BITS=_S.RADIX_BITS,
            NW=NUM_WARPS,
            CANON_FLOAT=True,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
    else:
        grid = (min(_S.GRID_SIZE, n_seg),)
        _S._sort_l1_nonpow2[grid](
            x,
            idx_out,
            idx_out,
            n,
            n_seg,
            NA=n_align,
            DESC=descending,
            EXPORT_VALUE=False,
            PAD_VALUE=_S.pad_value_for(orig_dtype, descending),
            RADIX_BITS=_S.RADIX_BITS,
            NW=NUM_WARPS,
            CANON_FLOAT=True,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
    return _result(out64, out_idx, idx_out)
