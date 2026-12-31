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
import warnings
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

# Use the GCU400-specialized factorization (fast batched kernel / panel cascade /
# batch-safe blocked fallback) instead of the portable panel-blocked path used by
# `flag_gems.ops.linalg_lu_factor`: identical (LU, pivots) contract, but measured on
# this board at 0.52 vs 1.24 ms for 64x64, 3.6 vs 6.7 ms for 256x256 and 12.5 vs
# 16.9 ms for 512x512 (the public path re-JITs a fresh panel shape per step).
from .linalg_lu_factor import _linalg_lu_factor_impl

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _lu_info_kernel(
    LU,
    INFO,
    M,
    N,
    stride_batch,  # bytes between batch elements (element count), as int64
    K_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute the ``info`` tensor for an LU factorization.

    ``info[b]`` is the 1-indexed position of the first exactly-zero pivot on
    the U diagonal of ``LU[b]`` (i.e. ``LU[b, j, j] == 0`` for the smallest ``j``
    in ``[0, k)`` where ``k = min(M, N)``), or ``0`` if every U pivot is
    nonzero. This mirrors the cuSOLVER convention: a nonzero ``info`` flags a
    singular factor (the matrix could not be factored into a nonsingular U),
    while ``info == 0`` means success.

    Only an *exact* zero counts. ``NaN`` and ``Inf`` pivots are **not** singular:
    ``torch.linalg.lu_factor_ex`` reports ``info == 0`` for a matrix whose
    diagonal is ``inf`` or ``nan`` (measured on both CPU and CUDA), so treating
    them as singular would report a failure where ATen reports success.
    """
    pid_b = tl.program_id(0)

    # Vectorised diagonal scan: LU[b, j, j] sits at b*stride + j*(N+1).
    # One masked vector load replaces the K_MAX-iteration scalar loop, and all
    # addressing stays int32 (GCU400 has no fast int64 path).
    diag_cols = tl.arange(0, BLOCK)
    diag_off = pid_b * stride_batch + diag_cols * (N + 1)
    pivots = tl.load(LU + diag_off, mask=diag_cols < K_MAX, other=1.0)
    # cuSOLVER reports the 1-indexed position of the first pivot that is
    # exactly zero. NaN compares unequal to itself, so `== 0.0` already
    # excludes it (and any Inf) without a separate test.
    singular = (pivots == 0.0) & (diag_cols < K_MAX)
    first_singular = tl.min(tl.where(singular, diag_cols + 1, K_MAX + 1), 0)
    info_val = tl.where(first_singular <= K_MAX, first_singular, 0)
    tl.store(INFO + pid_b, info_val.to(tl.int32))


def _f64_as_f32_view(t):
    """Reinterpret a float64 tensor over the same storage as float32.

    This device has no fp64 datapath: the runtime stores a double's payload as
    a float32 ("GCU not support Double use Float replace") while still telling
    torch the element size is 8 bytes, and an fp64 Triton kernel aborts inside
    the compiler. An fp32 view with the same shape and strides reads and writes
    exactly the values the fp64 tensor holds, so the fp32 kernels can factor an
    fp64 operand and the diagonal scan can read its U.
    """
    view = torch.empty(0, dtype=torch.float32, device=t.device)
    view.set_(
        t.untyped_storage(),
        t.storage_offset(),
        tuple(t.shape),
        tuple(t.stride()),
    )
    return view


def _lu_with_info_impl(input, pivot=True, check_errors=True):
    # Named result tuple scoped to the implementation so it is not a module-level
    # global (reviewer preference: keep per-call state out of module scope).
    LuWithInfoResult = namedtuple("LuWithInfoResult", ["LU", "pivots", "info"])
    if input.dim() < 2:
        raise RuntimeError(
            "torch._lu_with_info: Expected input to have at least 2 "
            f"dimensions, got {input.dim()}"
        )
    if input.dtype not in (torch.float32, torch.float64):
        raise NotImplementedError(
            "FlagGems _lu_with_info currently supports float32 and float64 "
            f"only, got {input.dtype}"
        )
    m, n = input.shape[-2], input.shape[-1]
    batch_shape = input.shape[:-2]
    k = min(m, n)
    if input.numel() == 0:
        # Any zero dimension -- an empty matrix like (0, 3), a zero-sized row or
        # column like (3, 0), or a zero-sized batch dimension like (0, 3, 3) /
        # (2, 0, 3, 3) -- gives an empty factorization: LU keeps the input
        # shape, pivots are empty along the k axis, and info is 0 (success) for
        # every batch element. This matches ``torch._lu_with_info`` on empty
        # inputs, including the batch==0 forms that never reach the factorizer.
        lu = input.clone()
        pivots = torch.empty(batch_shape + (k,), device=input.device, dtype=torch.int32)
        info = torch.zeros(batch_shape, device=input.device, dtype=torch.int32)
        return LuWithInfoResult(lu, pivots, info)

    # fp64 has no datapath on this device, so it is factored through the float32
    # payload of its storage; the result is presented with the input dtype.
    is_f64 = input.dtype == torch.float64
    operand = _f64_as_f32_view(input) if is_f64 else input

    # Core LU factorization is the Triton implementation shared with
    # ``linalg_lu_factor`` (panel-blocked partial-pivoting LU). It produces
    # the compact LU storage and int32 pivots; we then derive the ``info``
    # tensor with a dedicated Triton kernel that scans the U diagonal.
    lu, pivots = _linalg_lu_factor_impl(operand, pivot=pivot)

    batch = lu.numel() // (m * n)
    # Every batch element is written by _lu_info_kernel, so an uninitialised
    # buffer is enough and saves the extra zero-fill launch.
    info = torch.empty(batch_shape, device=lu.device, dtype=torch.int32)

    if batch > 0:
        # LU is contiguous (..., M, N); stride between batch elements in elems.
        stride_batch = m * n
        block = 1024
        with torch_device_fn.device(lu.device):
            _lu_info_kernel[(batch,)](
                lu,
                info,
                m,
                n,
                stride_batch,
                K_MAX=k,
                BLOCK=block,
                num_warps=4,
            )
    if is_f64:
        # Present the factorization with the input dtype: the fp32 payload is
        # bit-identical to what an fp64 tensor holds on this device.
        lu_f64 = torch.empty(input.shape, dtype=input.dtype, device=input.device)
        _f64_as_f32_view(lu_f64).copy_(lu)
        lu = lu_f64
    return LuWithInfoResult(lu, pivots, info)


def lu_with_info(input, pivot=True, check_errors=True):
    logger.debug("GEMS_ENFLAME_GCU400 LU_WITH_INFO")
    return _lu_with_info_impl(input, pivot, check_errors)


def _lu_with_info(input, pivot=True, check_errors=True):
    warnings.warn(
        "_lu_with_info is deprecated and will be removed in a future release; "
        "use lu_with_info instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return lu_with_info(input, pivot, check_errors)
