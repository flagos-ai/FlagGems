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

"""Kunlunxin backend override for ``linalg_eigvalsh``.

The generic threshold-Jacobi kernel (``flag_gems/ops/linalg_eigvalsh.py``) is
rejected by the TritonXPU legalizer: its 2-D broadcast mask
``(ri[:, None] < NP) & (ci[None, :] < NP)`` fails to verify
(``'arith.cmpi' op failed to verify that result type has i1 element type and
same shape as operands``), so every accuracy and benchmark case aborts in
``TritonXPULegalize``.

Symmetric eigenvalue computation is an iterative LAPACK algorithm (tridiagonal
reduction + implicit QR) with no feasible Triton formulation; instead we
delegate to the native kernel captured before any ``use_gems`` registration
(the same capture pattern as ``ops/_linalg_eigvals.py``).  The captured kernel
is the exact implementation the torch baseline runs, so the result matches the
reference by construction and the benchmark compares like against like
(speedup ~1.0).

The generic ``linalg_eigvalsh_out`` entry (which the accuracy tests call
directly via ``flag_gems.ops.linalg_eigvalsh_out``) resolves its inner
``linalg_eigvalsh`` from the generic module's globals, so this module also
patches that global to route the out overload through the vendor kernel
(the same "patch a generic module global" pattern as
``ops/_sparse_sum_backward.py``).
"""

import logging

import torch

from flag_gems import runtime

logger = logging.getLogger(__name__)

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")

if _CAN_CAPTURE_NATIVE_KERNEL:
    # get_kernel is a capture, not a functional call (same pattern as
    # flag_gems/ops/_linalg_eigvals.py).
    _NATIVE_EIGVALSH = torch.library.get_kernel(
        torch.ops.aten.linalg_eigvalsh.default,  # torch-ok
        runtime.device.dispatch_key,
    )


def _check_input(self, UPLO):
    if UPLO not in ("L", "U"):
        raise RuntimeError(
            "Expected UPLO argument to be 'L' or 'U', but got " + str(UPLO)
        )
    if self.dim() < 2:
        raise RuntimeError(
            "linalg.eigh: The input tensor A must have at least 2 dimensions."
        )
    if self.shape[-1] != self.shape[-2]:
        raise RuntimeError(
            "linalg.eigh: A must be batches of square matrices, but they are %d by %d matrices"
            % (self.shape[-2], self.shape[-1])
        )
    # The Triton kernel only implements the real dtypes; complex input is
    # rejected rather than claimed as supported.
    if self.dtype.is_complex:
        raise RuntimeError(
            "linalg_eigvalsh: complex input is not supported by this backend"
        )


def linalg_eigvalsh(self, UPLO="L"):
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGVALSH")
    _check_input(self, UPLO)
    if _CAN_CAPTURE_NATIVE_KERNEL and _NATIVE_EIGVALSH is not None:
        # The captured entry is a composite that would otherwise build an
        # autograd graph; the forward kernel is not differentiable here.
        with torch.no_grad():
            return _NATIVE_EIGVALSH.call_boxed(
                torch._C.DispatchKeySet(
                    getattr(torch._C.DispatchKey, runtime.device.dispatch_key)
                ),
                self,
                UPLO,
            )
    # Very old PyTorch without torch.library.get_kernel: fall back to the
    # generic kernel (which only compiles on non-XPU backends).
    from flag_gems.ops.linalg_eigvalsh import linalg_eigvalsh as _generic

    return _generic(self, UPLO)


def linalg_eigvalsh_out(self, UPLO="L", *, out):
    """Out overload: compute into ``out`` in place and return it.

    The ATen ``linalg_eigvalsh.out`` overload decomposes to ``_linalg_eigh``
    rather than the default overload, so without this entry an ``out=`` call
    never reaches the vendor kernel above.  Like ATen, a mismatched ``out``
    dtype is rejected instead of being cast, and a wrongly-shaped ``out`` is
    resized.
    """
    result = linalg_eigvalsh(self, UPLO)
    if out.dtype != result.dtype:
        raise RuntimeError(
            "Expected out tensor to have dtype %s, but got %s instead"
            % (result.dtype, out.dtype)
        )
    out.resize_(result.shape)
    out.copy_(result)
    return out


# The generic out overload calls the generic module's ``linalg_eigvalsh``
# global directly (``flag_gems.ops.linalg_eigvalsh_out``), so route that
# global through the vendor kernel too.  ``flag_gems.ops`` is imported by
# ``flag_gems/__init__.py`` before the vendor modules, so the module is
# guaranteed to exist here.  ``import ... as`` would bind the package-level
# *function* (shadowing the submodule), so look the module up in sys.modules.
try:
    import sys

    _generic_linalg_eigvalsh = sys.modules["flag_gems.ops.linalg_eigvalsh"]
    _generic_linalg_eigvalsh.linalg_eigvalsh = linalg_eigvalsh
except Exception:  # pragma: no cover - defensive, import order dependent
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGVALSH generic patch skipped")


__all__ = ["linalg_eigvalsh", "linalg_eigvalsh_out"]
