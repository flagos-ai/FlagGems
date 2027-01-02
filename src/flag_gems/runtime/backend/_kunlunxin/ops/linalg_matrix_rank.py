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

"""Kunlunxin (XPU) override for ``linalg_matrix_rank``.

The shared implementation in ``flag_gems.ops.linalg_matrix_rank`` stays in
charge of the public contract, workspace layout and kernels; this module
only selects the launch paths required by the XPU Triton toolchain:

* the fused-Jacobi kernel cannot be lowered (its mixed 2-D axis-1 and 1-D
  reductions abort core tiling), so route every k >= 3 to the per-column
  decompositions;
* the blocked WY tridiagonalization uses ``tl.dot`` / ``tl.trans`` and
  atomic accumulation, so disable it;
* the unblocked matvecs split ``v^T omega`` into its own launch and replace
  float ``tl.atomic_add`` accumulation with per-program partials plus a
  reduction launch;
* the single-tile rank-2 kernel with a 256-row tile faults the device
  context, so accumulate over 128-row chunks above ``block_r == 128``.
"""

import logging

import triton
import triton.language as tl

from flag_gems.ops.linalg_matrix_rank import (
    _copy_rank_to_out,
    _launch_rank2_default,
    _linalg_matrix_rank_impl,
    _MatrixRankLaunchOptions,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _matrix_rank_rank2_chunked_kernel(
    A,
    ATOL,
    RTOL,
    SCALE,
    OUT,
    ATOL_S: tl.float64,
    RTOL_S: tl.float64,
    M: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    HERMITIAN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    REL_EPS: tl.constexpr,
    ABS_EPS: tl.constexpr,
    SCALAR_TOL: tl.constexpr,
):
    # Chunked k == 2 path for large row counts: the single-tile rank-2
    # kernel with a 256-element row tile faults on the kunlunxin XPU
    # toolchain, so accumulate the four inner products over 128-row chunks.
    # Loads are clamped into bounds and zeroed with tl.where (masked loads
    # inside a loop miscompile on that toolchain).
    batch = tl.program_id(0)
    rows = tl.arange(0, BLOCK_R)
    a_base = A + batch * M * N
    dtype = A.dtype.element_ty
    inv_s = 1.0 / tl.load(SCALE + batch)
    n_tiles = (ROWS + BLOCK_R - 1) // BLOCK_R
    alpha = tl.zeros((), dtype=dtype)
    beta = tl.zeros((), dtype=dtype)
    gamma = tl.zeros((), dtype=dtype)
    for t in tl.range(0, n_tiles):
        idx = t * BLOCK_R + rows
        valid = idx < ROWS
        ic = tl.where(valid, idx, ROWS - 1)
        if HERMITIAN:
            x = tl.load(a_base + ic * N)
            lower_rows = tl.maximum(ic, 1)
            lower_columns = tl.minimum(ic, 1)
            y = tl.load(a_base + lower_rows * N + lower_columns)
        elif TALL:
            x = tl.load(a_base + ic * N)
            y = tl.load(a_base + ic * N + 1)
        else:
            x = tl.load(a_base + ic)
            y = tl.load(a_base + N + ic)
        x = tl.where(valid, x * inv_s, 0.0)
        y = tl.where(valid, y * inv_s, 0.0)
        alpha += tl.sum(x * x, axis=0)
        beta += tl.sum(y * y, axis=0)
        gamma += tl.sum(x * y, axis=0)
    active = tl.abs(gamma) > REL_EPS * tl.sqrt(alpha * beta + ABS_EPS)
    safe_gamma = tl.where(active, gamma, 1.0)
    tau = (beta - alpha) / (2.0 * safe_gamma)
    sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
    t_rot = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    c = 1.0 / tl.sqrt(1.0 + t_rot * t_rot)
    s = t_rot * c
    c = tl.where(active, c, 1.0)
    s = tl.where(active, s, 0.0)
    sx2 = tl.zeros((), dtype=dtype)
    sy2 = tl.zeros((), dtype=dtype)
    for t in tl.range(0, n_tiles):
        idx = t * BLOCK_R + rows
        valid = idx < ROWS
        ic = tl.where(valid, idx, ROWS - 1)
        if HERMITIAN:
            x = tl.load(a_base + ic * N)
            lower_rows = tl.maximum(ic, 1)
            lower_columns = tl.minimum(ic, 1)
            y = tl.load(a_base + lower_rows * N + lower_columns)
        elif TALL:
            x = tl.load(a_base + ic * N)
            y = tl.load(a_base + ic * N + 1)
        else:
            x = tl.load(a_base + ic)
            y = tl.load(a_base + N + ic)
        x = tl.where(valid, x * inv_s, 0.0)
        y = tl.where(valid, y * inv_s, 0.0)
        rotated_x = c * x - s * y
        rotated_y = s * x + c * y
        sx2 += tl.sum(rotated_x * rotated_x, axis=0)
        sy2 += tl.sum(rotated_y * rotated_y, axis=0)
    singular_x = tl.sqrt(sx2)
    singular_y = tl.sqrt(sy2)
    max_value = tl.maximum(singular_x, singular_y)
    if SCALAR_TOL:
        atol = ATOL_S * inv_s
        rtol = RTOL_S
    else:
        atol = tl.load(ATOL + batch) * inv_s
        rtol = tl.load(RTOL + batch)
    threshold = tl.maximum(atol, rtol * max_value)
    rank = (singular_x > threshold).to(tl.int32)
    rank += (singular_y > threshold).to(tl.int32)
    tl.store(OUT + batch, rank.to(tl.int64))


def _launch_rank2_kunlunxin(**kwargs):
    if kwargs["block_r"] > 128:
        # The 256-row single-tile rank-2 kernel faults on the kunlunxin XPU
        # toolchain; accumulate over 128-row chunks.
        _matrix_rank_rank2_chunked_kernel[(kwargs["batch_count"],)](
            kwargs["matrix"],
            kwargs["atol_ptr"],
            kwargs["rtol_ptr"],
            kwargs["scale"],
            kwargs["out"],
            kwargs["atol_s"],
            kwargs["rtol_s"],
            M=kwargs["m"],
            N=kwargs["n"],
            ROWS=kwargs["rows"],
            TALL=kwargs["m"] >= kwargs["n"],
            HERMITIAN=kwargs["hermitian"],
            BLOCK_R=128,
            REL_EPS=kwargs["relative_epsilon"],
            ABS_EPS=kwargs["absolute_epsilon"],
            SCALAR_TOL=kwargs["scalar_tol"],
            num_warps=4,
        )
        return
    _launch_rank2_default(**kwargs)


_LAUNCH_OPTIONS = _MatrixRankLaunchOptions(
    disable_blocked_tridiag=True,
    split_csca=True,
    split_acc=True,
    force_decompositions=True,
    # The XRE 5.37.1 runtime intermittently stalls in the explicit
    # cross-stream wait used for graph-capture warmup (20-minute launch
    # timeout in backend-tests).  The first direct run already compiles and
    # produces the result; synchronize and capture without the extra side
    # stream.
    graph_side_stream_warmup=False,
    rank2_launcher=_launch_rank2_kunlunxin,
)


def linalg_matrix_rank(input, *, atol=None, rtol=None, hermitian=False):
    """Computes numerical matrix rank (Kunlunxin XPU backend)."""
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_RANK")
    return _linalg_matrix_rank_impl(
        input, atol=atol, rtol=rtol, hermitian=hermitian, options=_LAUNCH_OPTIONS
    )


def linalg_matrix_rank_tol(input, tol, hermitian=False):
    """NumPy-compatible legacy overload where tol is an absolute tolerance."""
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_RANK_TOL")
    return linalg_matrix_rank(input, atol=tol, rtol=0.0, hermitian=hermitian)


def linalg_matrix_rank_out(input, *, atol=None, rtol=None, hermitian=False, out=None):
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_RANK_OUT")
    result = linalg_matrix_rank(input, atol=atol, rtol=rtol, hermitian=hermitian)
    return _copy_rank_to_out(input, result, out)


def linalg_matrix_rank_tol_out(input, tol, hermitian=False, *, out=None):
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_RANK_TOL_OUT")
    result = linalg_matrix_rank_tol(input, tol, hermitian)
    return _copy_rank_to_out(input, result, out)
