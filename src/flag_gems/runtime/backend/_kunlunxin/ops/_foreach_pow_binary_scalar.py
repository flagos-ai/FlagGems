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

"""Kunlunxin (XPU) ``pow`` overrides for the ``_foreach_*`` scalar family.

The shared ``_foreach_binary_scalar`` module holds the scalar-family table for
twelve ``_foreach_*`` operators.  Keeping the pow kernels in a dedicated module
lets the C99 special-value semantics and the bf16 workarounds live next to the
pow wrappers without changing the other operators' table or tests.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils.foreach import (
    check_dtype_supported,
    check_tensor_list,
    has_internal_overlap,
)

from . import _foreach_binary_scalar as _base
from ._foreach_pow_list import _pow_c99

logger = logging.getLogger(__name__)


@triton.jit
def _fpow_c99(a, s):
    if a.dtype == tl.float64:
        return tl.exp2(tl.log2(a) * s)
    a32 = a.to(tl.float32)
    s_bits = s.to(tl.float32).to(tl.int32, bitcast=True)
    y = ((a32.to(tl.int32, bitcast=True) & 0) | s_bits).to(tl.float32, bitcast=True)
    return _pow_c99(a32, y)


@triton.jit
def _fpow_rev_fixed(a, s):
    # pow.ScalarAndTensor: ``a`` is the exponent list element, ``s`` the base.
    if a.dtype == tl.float64:
        return tl.exp2(tl.log2(s) * a)
    a32 = a.to(tl.float32)
    if a.dtype == tl.bfloat16:
        # Break the bf16-load-convert fusion that the backend miscompiles for
        # 2048+ element tiles (lanes past the first 16 of a tile are wrong).
        a32 = a32.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    return tl.exp2(tl.log2(s.to(tl.float32)) * a32)


@triton.jit
def _fpow_rev_c99_fixed(a, s):
    # C99-correct ``pow.ScalarAndTensor`` (used for any base where the plain
    # ``exp2(log2(s) * a)`` chain is not exact: zero, one, infinity, nan, or a
    # negative base).
    if a.dtype == tl.float64:
        return _fpow_rev_fixed(a, s)
    a32 = a.to(tl.float32)
    s_bits = s.to(tl.float32).to(tl.int32, bitcast=True)
    x = ((a32.to(tl.int32, bitcast=True) & 0) | s_bits).to(tl.float32, bitcast=True)
    return _pow_c99(x, a32)


@_base._pw
@triton.jit
def _pw_pow_c99(a, s):
    return _fpow_c99(a, s)


@_base._pw
@triton.jit
def _pw_pow_rev_fixed(a, s):
    return _fpow_rev_fixed(a, s)


# Only the bf16 route of ``_base._launch1`` looks up ``_PW_FOR``; keep the pow
# entry points bound to the fixed kernels.
_POW_PW_FOR = {
    _fpow_c99: _pw_pow_c99,
    _fpow_rev_fixed: _pw_pow_rev_fixed,
}


def _launch1_pow(src: torch.Tensor, dst: torch.Tensor, val: float, fn) -> None:
    if src.dtype is torch.bfloat16 and dst.dtype is torch.bfloat16:
        pw = _POW_PW_FOR.get(fn)
        if pw is not None:
            pw(src, val, out0=dst)
            return
    _base._launch1(src, dst, val, fn)


def _launch_pow(srcs, dsts, vals, fn) -> None:
    numels = [s.numel() for s in srcs]
    n = max(numels)
    if n == 0:
        return
    if (
        len(srcs) <= _base._K16_SLOTS
        and all(x == n for x in numels)
        and n <= _base._K16_MAX_NUMEL
    ):
        _base._launch16(srcs, dsts, vals, fn, n)
    else:
        for s, d, v in zip(srcs, dsts, vals):
            _launch1_pow(s, d, v, fn)


def _apply_pow_scalar(self, scalars, inplace: bool):
    """``.Scalar`` / ``.ScalarList`` overloads for ``pow``.

    Mirrors ``_foreach_binary_scalar._apply_scalar`` with the fixed pow
    kernel.  The ``pow(x, 0) == 1`` identity and the ``s == 0.5`` sqrt fast
    path are preserved from the shared implementation.
    """
    self = check_tensor_list(self)
    values = _base._resolve_scalars(self, scalars)
    results = [None] * len(self)
    writebacks = []
    buckets = {}

    for i, (t, v) in enumerate(zip(self, values)):
        check_dtype_supported(t.dtype, _base._POW_ALLOWED, None)
        out_dtype = _base._result_type(t, v)
        if t.is_contiguous():
            src = t
        else:
            src = t.contiguous()
        if inplace:
            if out_dtype != t.dtype:
                raise RuntimeError(
                    f"result type {_base._labels(out_dtype)} can't be cast to the "
                    f"desired output type {_base._labels(t.dtype)}"
                )
            if has_internal_overlap(t):
                raise RuntimeError(
                    "unsupported operation: more than one element of the "
                    "written-to tensor refers to a single memory location. "
                    "Please clone() the tensor before performing the operation."
                )
            dst = src
            if dst is not t:
                writebacks.append((t, dst))
            results[i] = t
        else:
            dst = torch.empty_like(src, dtype=out_dtype)
            results[i] = dst
        if v == 0:
            # ``pow(x, 0) == 1`` for every x (IEEE, including ``0**0``,
            # ``inf**0`` and ``nan**0``).
            dst.fill_(1.0)
            continue
        key = (t.device, src.dtype, out_dtype)
        bucket = buckets.get(key)
        if bucket is None:
            bucket = buckets[key] = ([], [], [])
        bucket[0].append(src)
        bucket[1].append(dst)
        bucket[2].append(float(v))

    for (_dev, _in_dt, _out_dt), (srcs, dsts, vals) in buckets.items():
        if all(v == 0.5 for v in vals):
            _launch_pow(srcs, dsts, vals, _base._fsqrt)
        else:
            _launch_pow(srcs, dsts, vals, _fpow_c99)

    for dst_view, staged in writebacks:
        dst_view.copy_(staged)

    return None if inplace else results


def _make_pow(inplace):
    def wrapper(self, scalar):
        logger.debug("GEMS_KUNLUNXIN _FOREACH_POW%s", "_" if inplace else "")
        return _apply_pow_scalar(self, scalar, inplace)

    return wrapper


for _inplace in (False, True):
    _suffix = "_" if _inplace else ""
    for _ov in ("Scalar", "ScalarList"):
        _attr = f"_foreach_pow{_suffix}_{_ov}"
        _fn = _make_pow(_inplace)
        _fn.__name__ = _attr
        _fn.__qualname__ = _attr
        globals()[_attr] = _fn

del _inplace, _suffix, _ov, _attr, _fn


def _foreach_pow_ScalarAndTensor(self, exponent):
    """``pow.ScalarAndTensor``: ``self`` is the scalar base, ``exponent`` the list."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_POW_SCALARANDTENSOR")
    tensors = check_tensor_list(exponent)
    srcs, dsts, vals = [], [], []
    for t in tensors:
        check_dtype_supported(t.dtype, _base._FLOAT, None)
        src = t if t.is_contiguous() else t.contiguous()
        dst = torch.empty_like(src, dtype=t.dtype)
        srcs.append(src)
        dsts.append(dst)
        vals.append(float(self))
    base = float(self)
    fast_rev = (
        math.isfinite(base)
        and base > 0.0
        and base != 1.0
        and base >= 1.1754943508222875e-38
        and base <= 3.4028234663852886e38
    )
    _launch_pow(srcs, dsts, vals, _fpow_rev_fixed if fast_rev else _fpow_rev_c99_fixed)
    return dsts
