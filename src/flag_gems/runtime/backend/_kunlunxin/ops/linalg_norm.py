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

"""Kunlunxin ``linalg_norm``.

The generic ``flag_gems.ops.linalg_norm`` binds the *generic*
``vector_norm`` / ``linalg_matrix_norm`` at import time, so registering only
those two vendor ops (as ``_kunlunxin`` does) was not enough: every
``torch.linalg.norm`` call still ran the CUDA-oriented generic kernels on XPU.
That surfaced as:

* ``pow(tensor_f32, ord_i32)`` compiling to an undefined ``Unsupported``
  symbol in the generic ``l1_norm_kernel_1`` (orders 1/3/-1), and
* fp64 accumulators in the generic matrix-norm kernels
  (``PassManager::run failed``; XPU has no fp64).

This override mirrors the generic dispatch/validation and routes to the
kunlunxin ``vector_norm`` / ``linalg_matrix_norm`` instead.
"""

import logging

logger = logging.getLogger(__name__)

from .linalg_matrix_norm import linalg_matrix_norm as _knl_matrix_norm  # noqa: E402
from .vector_norm import vector_norm as _knl_vector_norm  # noqa: E402


def _parse_ord(ord):
    """Normalize the ord arriving from aten (numeric orders may be strings)."""
    if isinstance(ord, str) and ord not in ("fro", "nuc"):
        return float(ord)
    return ord


def _vector_norm(x, ord, dim, keepdim, dtype):
    return _knl_vector_norm(x, ord, dim, keepdim, dtype=dtype)


def linalg_norm(A, ord=None, dim=None, keepdim=False, *, dtype=None):
    """Mirror ``torch.linalg.norm`` dispatch on the kunlunxin backend."""
    logger.debug("GEMS_KUNLUNXIN LINALG_NORM")
    ord = _parse_ord(ord)
    if dim is not None:
        dim = [dim] if isinstance(dim, int) else list(dim)
        if len(dim) not in (1, 2):
            raise RuntimeError(
                f"linalg.norm: If dim is specified, it must be of length 1 or 2. "
                f"Got {dim}."
            )
    elif ord is not None:
        if A.ndim not in (1, 2):
            raise RuntimeError(
                "linalg.norm: If dim is not specified but ord is, "
                f"the input must be 1D or 2D. Got {A.ndim}D."
            )
    # Matrix branch: ord='fro'/'nuc', an explicit 2-tuple dim, or a 2D input
    # with dim=None (torch applies the matrix norm over the last two dims).
    if (
        isinstance(ord, str)
        or (dim is not None and len(dim) == 2)
        or (dim is None and A.ndim == 2)
    ):
        return _knl_matrix_norm(
            A,
            "fro" if ord is None else ord,
            (-2, -1) if dim is None else dim,
            keepdim,
            dtype=dtype,
        )
    ord = 2 if ord is None else ord
    return _vector_norm(A, ord, dim, keepdim, dtype)
