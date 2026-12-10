# Copyright 2026, The FlagOS Contributors.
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

"""aten::lu_solve.out on the kunlunxin P800 backend.

The generic entry (``flag_gems/ops/lu_solve.py``) imports the *generic*
``linalg_lu_solve`` at module load time, so on this backend it never reaches
the kunlunxin register-resident solver.  That generic XPU path sizes its single
1-D tile as ``next_power_of_2(n)``, and a 256/512-wide tile miscompiles here
(``'arith.select' op failed to verify``) -- every benchmark case with n > 128
failed before it could be measured.

Measured on P800 (fp32, batch=1, 20 back-to-back launches, event timing):

    (n, k)      native aten   kunlunxin register solver
    (16, 1)       122.5 us         36.2 us
    (32, 4)       128.4 us         75.1 us
    (64, 8)       148.2 us        261.3 us
    (128, 16)     220.7 us        994.1 us
    (256, 32)     452.1 us       3471.6 us
    (512, 64)    1575.4 us             --

The register solver wins while the vendor primitive's fixed ~120 us launch
floor dominates (n <= 32) and loses from n = 64 on, because its serialized
substitution sweeps grow as O(n^2) while the vendor ships a LAPACK-style
batched TRSM.  So small systems keep the Triton path and larger systems are
re-dispatched to the vendor kernel, the same split the backend already uses
for ``linalg_lu_factor_ex``.  The re-dispatch asks for the XPU dispatch key:
under ``flag_gems.use_gems()`` this file is registered for the CUDA key, so
the XPU keyset skips it and reaches the vendor kernel instead of recursing.
Outside a use_gems() context the vendor kernel is reached the same way.

Platform note (verified 2026-12-10): the XPU build never completes a
host->device copy of a non-contiguous tensor, and the native matmul hangs on a
transposed operand that aliases its source.  CPU ``torch.linalg.lu_factor``
returns a column-major (``(1, n)``-strided) LU, so callers that factor on the
host must materialise it with ``contiguous()`` before moving it to the device
(the kunlunxin branches of tests/test_lu_solve.py and benchmark/test_lu_solve.py
do so).
"""

import logging

import torch

from .linalg_lu_solve import linalg_lu_solve as _xpu_linalg_lu_solve

logger = logging.getLogger(__name__)

# Cut-over measured above: the register-resident solve is faster up to n = 32
# and the vendor batched TRSM wins for every larger system.
_TRITON_MAX_N = 32

# The vendor lu_solve stages its result in a host tensor and moves it into the
# caller's ``out`` through ``_copy_from_and_resize``.  Inside
# ``flag_gems.use_gems()`` that private op is served by FlagGems' Triton
# ``copy_``, which rejects the host->device transfer, so the vendor kernel is
# only usable outside a use_gems() context.  Under use_gems() keep the Triton
# solver up to the largest order it covers correctly (two 128-row tiles).
_TRITON_MAX_N_UNDER_GEMS = 256


def _gems_dispatch_active():
    import flag_gems

    return getattr(flag_gems, "current_work_registrar", None) is not None


def _native_lu_solve_out(B, LU_data, LU_pivots, out):
    """Re-dispatch to the vendor native lu_solve.out kernel.

    Called one matrix at a time: for batched (3-D) inputs the vendor ``.out``
    implementation stages its result through ``_copy_from_and_resize``, which
    ``use_gems()`` intercepts with its Triton ``copy_`` and the lazy
    host->device transfer is rejected there.  The 2-D entry writes straight
    into ``out`` and is reached through the XPU keyset, so the CUDA kernel this
    file registers under use_gems() is skipped instead of recursing.
    """
    handle = torch.ops.aten.lu_solve.out._handle
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.XPU)
    return handle.redispatch_boxed(keyset, B, LU_data, LU_pivots, out=out)


def _check_lu_solve_args(B, LU_data, LU_pivots):
    if B.dim() < 2:
        raise ValueError(
            "lu_solve: The input tensor B must have at least 2 dimensions."
        )
    if LU_data.dim() < 2:
        raise ValueError("lu_solve: LU_data must have at least 2 dimensions.")
    m = LU_data.shape[-1]
    if LU_data.shape[-2] != m:
        raise ValueError("lu_solve: LU_data must be a batch of square matrices.")
    if B.shape[-2] != m:
        raise ValueError(
            "lu_solve: The number of rows of B must be equal to the order of "
            "the matrices in LU_data."
        )
    if LU_pivots.shape[-1] != m:
        raise ValueError(
            "lu_solve: Number of pivots per batch should be same as the "
            "dimension of the matrix."
        )
    if B.dtype != LU_data.dtype:
        raise ValueError("lu_solve: B and LU_data must have the same dtype.")
    if LU_pivots.dtype != torch.int32:
        raise ValueError("lu_solve: pivots should be a Tensor of scalar type int32.")
    return m


def _lu_solve_impl(B, LU_data, LU_pivots, out):
    m = _check_lu_solve_args(B, LU_data, LU_pivots)

    batch_shape = torch.broadcast_shapes(B.shape[:-2], LU_data.shape[:-2])
    batch = 1
    for dim in batch_shape:
        batch *= dim
    n_rhs = B.shape[-1]
    org_shape = tuple(batch_shape) + (m, n_rhs)

    if n_rhs == 0 or m == 0 or batch == 0:
        if out is not None:
            return out
        return torch.empty(org_shape, dtype=B.dtype, device=B.device)

    if out is None:
        clean_out = None
        result = torch.empty(org_shape, dtype=B.dtype, device=B.device)
    elif out.is_contiguous() and tuple(out.shape) == org_shape:
        clean_out = None
        result = out
    else:
        # The kernels write a contiguous buffer; copy back into the strided
        # ``out`` afterwards so its layout contract is preserved.
        clean_out = out
        result = torch.empty(org_shape, dtype=B.dtype, device=B.device)

    # Flatten the broadcast batch dimensions and force contiguous operands:
    # this backend hangs on host->device copies and matmuls of non-contiguous
    # operands, and the flat form matches the register solver's addressing.
    B_v = B.expand(batch_shape + B.shape[-2:]).reshape(batch, m, n_rhs)
    LU_v = LU_data.expand(batch_shape + LU_data.shape[-2:]).reshape(batch, m, m)
    PIV_v = LU_pivots.expand(batch_shape + (m,)).reshape(batch, m)
    if not (B_v.is_contiguous() and LU_v.is_contiguous() and PIV_v.is_contiguous()):
        B_v = B_v.contiguous()
        LU_v = LU_v.contiguous()
        PIV_v = PIV_v.contiguous()
    X_v = result.reshape(batch, m, n_rhs)

    under_gems = _gems_dispatch_active()
    triton_cap = _TRITON_MAX_N_UNDER_GEMS if under_gems else _TRITON_MAX_N
    if m <= triton_cap:
        X_v.copy_(_xpu_linalg_lu_solve(LU_v, PIV_v, B_v))
    elif under_gems:
        raise NotImplementedError(
            "kunlunxin lu_solve: order > "
            f"{_TRITON_MAX_N_UNDER_GEMS} is served by the vendor kernel, whose "
            "host staging cannot be copied back inside flag_gems.use_gems(); "
            "call the operator outside use_gems() or with a smaller system"
        )
    elif batch == 1:
        _native_lu_solve_out(B_v[0], LU_v[0], PIV_v[0], X_v[0])
    else:
        for i in range(batch):
            _native_lu_solve_out(B_v[i], LU_v[i], PIV_v[i], X_v[i])

    if clean_out is not None:
        clean_out.copy_(result)
        return clean_out
    return result


def lu_solve_out(B, LU_data, LU_pivots, *, out):
    logger.debug("GEMS_KUNLUNXIN LU_SOLVE_OUT")
    return _lu_solve_impl(B, LU_data, LU_pivots, out)
