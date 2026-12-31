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

import logging

import torch

from flag_gems.ops.mul import mul_ as _generic_mul_

from ._mul_fast import try_fast_scalar_mul, try_fast_tensor_mul
from .mul import mul_, mul_complex_kernel, mul_func

logger = logging.getLogger(__name__)

_BYTE_DTYPES = (torch.int8, torch.uint8)
_increment_version = torch.autograd.graph.increment_version


def _complex_inplace(A, B):
    """In-place complex multiply on the real views of ``A`` and ``B``.

    The pointwise ``mul_`` kernel does not support complex pointers, so run
    the complex product on the real views and write the real/imag results
    straight into ``A``'s storage.  Writing through the real views avoids a
    temporary complex tensor and the complex ``copy_`` (which the kunlunxin
    copy override rejects while FlagGems dispatch is active).  Like the
    out-of-place complex mul, half-precision parts are promoted to float32
    and rounded back at the store.  The kernels write through A's storage
    without touching the version counter, so bump it once.
    """
    if isinstance(B, torch.Tensor):
        if B.is_complex() and not A.is_complex():
            raise RuntimeError(
                f"result type {B.dtype} can't be cast to the desired "
                f"output type {A.dtype}"
            )
        if not A.is_complex():
            return None
        result_dtype = torch.result_type(A, B)
        if result_dtype != A.dtype:
            raise RuntimeError(
                f"result type {result_dtype} can't be cast to the desired "
                f"output type {A.dtype}"
            )
        out_shape = tuple(torch.broadcast_shapes(tuple(A.shape), tuple(B.shape)))
        if out_shape != tuple(A.shape):
            raise RuntimeError(
                f"output with shape {tuple(A.shape)} doesn't match the "
                f"broadcast shape {out_shape}"
            )
        B_is_complex = B.is_complex()
    elif isinstance(B, (bool, int, float, complex)):
        if not A.is_complex():
            if isinstance(B, complex):
                raise RuntimeError(
                    f"result type ComplexFloat can't be cast to the desired "
                    f"output type {A.dtype}"
                )
            return None
        # A 0-dim complex tensor broadcasts without materializing A's shape
        # and avoids contiguous() on complex storage.
        B = torch.tensor(complex(B), dtype=A.dtype, device=A.device)
        B_is_complex = True
    else:
        return None

    # For a conjugated destination write the conjugate product through
    # the original storage. Resolving A would silently update a copy.
    if A.is_conj():
        A_view = torch.view_as_real(A.conj())
        if B_is_complex:
            B = B.conj()
    else:
        A_view = torch.view_as_real(A)
    out_r = A_view[..., 0]
    out_i = A_view[..., 1]
    upcast = out_r.dtype is torch.float16
    ar, ai = out_r, out_i
    if upcast:
        ar = ar.to(torch.float32)
        ai = ai.to(torch.float32)
    version = A._version
    if B_is_complex:
        B_view = torch.view_as_real(B.resolve_conj() if B.is_conj() else B)
        br = B_view[..., 0]
        bi = B_view[..., 1]
        if upcast:
            br = br.to(torch.float32)
            bi = bi.to(torch.float32)
        mul_complex_kernel(ar, ai, br, bi, out0=out_r, out1=out_i)
    else:
        if upcast:
            B = B.to(torch.float32)
        mul_func(ar, B, out0=out_r)
        mul_func(ai, B, out0=out_i)
    if A._version == version:
        _increment_version(A)
    return A


def _normalize_scalar(B):
    """Normalize a Python ``bool`` scalar to its integer equivalent (0/1).

    ``pointwise_dynamic`` emits the scalar variant of the generated kernel as
    ``@triton.jit(do_not_specialize=["val0"])``, so ``val0``'s element type is
    frozen by the *first* call in the process.  A Python ``bool`` makes ``val0``
    an ``i1`` parameter; every later ``int`` scalar is then silently truncated to
    its low bit, i.e. ``Tensor.multiply_(7)`` computes ``tensor * 1`` and
    ``Tensor.multiply_(2)`` computes ``tensor * 0`` (reproduced on XPU 7,
    2026-09-19).  ``bool`` is numerically identical to ``int`` 0/1 for
    multiplication, so normalizing here keeps the shared kernel typed as an
    integer and removes the trigger from the ``multiply_`` entry points.
    """
    if isinstance(B, bool):
        return int(B)
    return B


def multiply_(A, B):
    """In-place multiply (multiply_), the kunlunxin backend entry.

    Contiguous, aligned, same-shape floating/byte tensors and floating tensors
    with a Python scalar take the tuned single-launch kernel in ``_mul_fast``;
    the remaining layouts (broadcast, non-contiguous, mixed dtypes, complex)
    fall back to the existing pointwise/complex paths.  The kernel writes in
    place, so the tensor version is bumped once and a differentiable leaf is
    rejected with PyTorch's standard in-place error.
    """
    logger.debug("GEMS_KUNLUNXIN MULTIPLY_")
    if not isinstance(A, torch.Tensor):
        raise ValueError("Unreachable.")
    if torch.is_grad_enabled() and A.requires_grad and A.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if (
        A.is_complex()
        or isinstance(B, complex)
        or (isinstance(B, torch.Tensor) and B.is_complex())
    ):
        result = _complex_inplace(A, B)
        if result is not None:
            return result
    if isinstance(B, torch.Tensor):
        result = try_fast_tensor_mul(A, B, A)
        if result is not None:
            _increment_version(A)
            return result
        if A.dtype is B.dtype and A.dtype in _BYTE_DTYPES:
            # The kunlunxin pointwise executor cannot lower a vector byte
            # multiply for broadcast/gather tiles; the generic mul kernels
            # widen to int32 and keep the wrap-around semantics.
            result = _generic_mul_(A, B)
            _increment_version(A)
            return result
    else:
        result = try_fast_scalar_mul(A, B, True)
        if result is not None:
            _increment_version(A)
            return result
    result = mul_(A, _normalize_scalar(B))
    _increment_version(A)
    return result
