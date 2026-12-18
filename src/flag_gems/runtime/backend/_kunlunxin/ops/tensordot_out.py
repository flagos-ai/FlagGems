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
import math
import warnings

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.tensordot import _resolve_contraction, _tensordot_impl
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .mm import KLX_USE_AUTOTUNE, _block_k, _block_m, _block_n
from .mm import mm_out as _mm_out

logger = logging.getLogger(__name__)

# Linear offsets are computed with 32-bit index arithmetic below; the shared
# int64 kernel (software-emulated on this backend) stays the fallback for
# contractions whose element counts leave the int32 domain.
_INT32_LIMIT = 2**31

# ---------------------------------------------------------------------------
# Native GEMM delegation (capture + call_boxed), the same pattern as the local
# mm / bmm vendor ops.  The aten::mm.out kernel is captured at import time -
# before any use_gems() registration replaces the PrivateUse1/CUDA entry - so
# call_boxed runs the original device kernel with zero dispatch overhead.
# tensordot folds its operands down to a 2D (M, K) x (K, N) GEMM, so this
# vendor GEMM is the natural core: it is a single launch for any shape, writes
# straight into the caller's out storage (skipping the temp+copy the shared
# out= path pays), and measured at the native-kernel floor for every
# benchmark shape and dtype (e.g. fp16 1024^3 20.1us vs 25.0us for the Triton
# tile and 24.5us for native tensordot.out).  The Triton kernel below still
# owns the layouts this kernel cannot take (non-contiguous out; the native
# kernel rejects non-standard layouts, cuBLAS-style) and every case where the
# capture API or the entry is unavailable.
# ---------------------------------------------------------------------------
_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
_NATIVE_MM_OUT = None
_DEVICE_KEYSET = None
if _CAN_CAPTURE_NATIVE_KERNEL:
    try:
        _NATIVE_MM_OUT = torch.library.get_kernel(
            torch.ops.aten.mm.out, runtime.device.dispatch_key
        )
        _DEVICE_KEYSET = torch._C.DispatchKeySet(
            getattr(torch._C.DispatchKey, runtime.device.dispatch_key)
        )
    except Exception:  # noqa: B902 - capture is an optimization, not a contract
        _NATIVE_MM_OUT = None
        _DEVICE_KEYSET = None


@libentry()
@triton.jit
def _tensordot_out_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # C = A @ B written straight into the caller's out tensor.
    #
    # This is the same masked tiled GEMM as the shared tensordot kernel; the
    # kunlunxin override exists for two measured costs:
    #   - the shared out= path allocates a temporary and then copies it into
    #     `out` (a second kernel, plus a Python pointwise dispatch for the
    #     copy under use_gems), which is 5-12us of device time per call on
    #     the benchmark shapes and dominates the small ones;
    #   - the shared kernel widens every index to int64, which this backend
    #     software-emulates.  Every linear offset here stays below 2**31 (the
    #     launcher falls back to the shared kernel otherwise), so int32
    #     addressing is sufficient.
    pid = ext.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    # Triton passes a tensor's data_ptr, which already includes its storage
    # offset, so the collapsed (M, K)/(K, N) views need no extra base offset.
    Aptr = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    Bptr = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        a = tl.load(Aptr, mask=rk[None, :] < k_remaining, other=0.0)
        b = tl.load(Bptr, mask=rk[:, None] < k_remaining, other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
        Aptr += BLOCK_K * stride_ak
        Bptr += BLOCK_K * stride_bk
    acc = acc.to(C.dtype.element_ty)
    Cptr = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(Cptr, acc, mask=mask)


def _check_operands(self, other):
    # Same operand contract as the shared implementation (message included);
    # the out= store below assumes both operands share dtype and device.
    supported_dtypes = {torch.float16, torch.float32, torch.bfloat16}
    if runtime.device.support_fp64:
        supported_dtypes.add(torch.float64)

    if self.dtype not in supported_dtypes:
        raise RuntimeError(
            f"tensordot: unsupported dtype {self.dtype}. "
            f"Only floating point dtypes are supported."
        )
    if other.dtype not in supported_dtypes:
        raise RuntimeError(
            f"tensordot: unsupported dtype {other.dtype}. "
            f"Only floating point dtypes are supported."
        )
    if self.dtype != other.dtype:
        raise RuntimeError(
            f"tensordot: expected self and other to have the same dtype, "
            f"but got {self.dtype} and {other.dtype}"
        )
    if self.device != other.device:
        raise RuntimeError(
            f"tensordot: expected self and other to be on the same device, "
            f"but got {self.device} and {other.device}"
        )


def _check_out(out, dtype, device, result_shape):
    # aten out= contract: device/dtype must match, while a wrong (non-empty)
    # shape is resized in place with the same deprecation warning as ATen.
    if out.device != device:
        raise RuntimeError(
            "tensordot: Expected the output tensor to be on the same device as "
            f"the result ({device}), but got {out.device}"
        )
    if out.dtype != dtype:
        raise RuntimeError(
            f"tensordot: Expected the output tensor to have dtype {dtype}, "
            f"but got {out.dtype}"
        )
    if tuple(out.shape) != tuple(result_shape):
        if out.numel() != 0:
            warnings.warn(
                "An output with one or more elements was resized since it had "
                f"shape {list(out.shape)}, which does not match the required "
                f"output shape {list(result_shape)}. This behavior is deprecated, "
                "and in a future PyTorch release outputs will not be resized "
                "unless they have zero elements. You can explicitly reuse an out "
                "tensor t by resizing it, inplace, to zero elements with "
                "t.resize_(0).",
                UserWarning,
                stacklevel=3,
            )
        out.resize_(result_shape)


def _as_out_2d(out, M, N):
    """2-D view the GEMM can store into, or None when a copy is unavoidable.

    A 2-D result keeps the caller's strides (the kernel stores with
    stride_cm/stride_cn, so a strided view is written in place).  A higher-rank
    result is stored through a contiguous collapse; any other layout falls back
    to the temp+copy path.
    """
    if out.dim() == 2 and tuple(out.shape) == (M, N):
        return out
    if out.is_contiguous():
        return out.view(M, N)
    return None


def _native_aligned(*tensors):
    """16-byte-aligned base pointers.

    call_boxed bypasses the dispatcher's layout checks that normally copy
    off-alignment operands before a vendor GEMM, so an unaligned view (e.g. a
    slice of a base tensor) goes to the Triton kernel instead.
    """
    return all(t.data_ptr() % 16 == 0 for t in tensors)


def _vendored_mm_aligned(a2d, b2d, out2d, M, N, K):
    """True when the vendor mm kernel can own the contraction.

    Mirrors the aligned-fast-path gate of the vendor mm launcher so the call
    below runs its single-launch kernel instead of the padded fallback (which
    allocates a padded output and copies back).
    """
    if KLX_USE_AUTOTUNE:
        return False
    if a2d.stride() != (K, 1) or b2d.stride() != (N, 1):
        return False
    if out2d.stride(1) != 1:
        return False
    return M % _block_m(M) == 0 and N % _block_n(N) == 0 and K % _block_k(M, N) == 0


def _td_blocks(M, N, K):
    # Same tile tiers as the vendor mm launcher (128 for M,N <= 512, 256
    # above), except that a very small axis shrinks its tile: the ragged path
    # is masked, so a smaller tile only trades wasted lanes for programs.
    blk_m = 128 if M <= 512 else 256
    blk_n = 128 if N <= 512 else 256
    blk_k = 128 if (M <= 512 and N <= 512) else 256
    if M < blk_m:
        blk_m = max(16, triton.next_power_of_2(M))
    if N < blk_n:
        blk_n = max(16, triton.next_power_of_2(N))
    if K < blk_k:
        blk_k = max(16, triton.next_power_of_2(K))
    return blk_m, blk_n, blk_k


def _gemm_into(a2d, b2d, out2d, M, N, K):
    """Write the (M, K) x (K, N) contraction into the 2-D out2d."""
    if M == 0 or N == 0:
        return
    if K == 0:
        # ATen defines an empty contraction as the zero tensor. A K loop with
        # zero trips leaves the store of the carried accumulator to the
        # backend lowering, which measured as uninitialised garbage on XPU
        # (e.g. tensordot((3, 0), (0, 5))), so fill host-side.
        out2d.zero_()
        return

    if (
        _NATIVE_MM_OUT is not None
        and out2d.is_contiguous()
        and _native_aligned(a2d, b2d, out2d)
    ):
        # Row-major operands and out: the captured vendor GEMM writes the
        # result in one launch (contiguity is guaranteed for a2d/b2d by the
        # permute+contiguous+reshape above).
        _NATIVE_MM_OUT.call_boxed(_DEVICE_KEYSET, a2d, b2d, out=out2d)
        return

    if _vendored_mm_aligned(a2d, b2d, out2d, M, N, K):
        _mm_out(a2d, b2d, out=out2d)
        return

    blk_m, blk_n, blk_k = _td_blocks(M, N, K)
    grid = (triton.cdiv(M, blk_m) * triton.cdiv(N, blk_n),)
    _tensordot_out_kernel[grid](
        a2d,
        b2d,
        out2d,
        M,
        N,
        K,
        a2d.stride(0),
        a2d.stride(1),
        b2d.stride(0),
        b2d.stride(1),
        out2d.stride(0),
        out2d.stride(1),
        BLOCK_M=blk_m,
        BLOCK_N=blk_n,
        BLOCK_K=blk_k,
        GROUP_M=8,
        num_warps=4 if (M <= 512 and N <= 512) else 8,
        num_stages=2,
    )


def tensordot_out(self, other, dims_self, dims_other, *, out):
    logger.debug("GEMS_KUNLUNXIN TENSORDOT_OUT")
    _check_operands(self, other)

    dims_self, dims_other, self, other = _resolve_contraction(
        self, other, dims_self, dims_other
    )

    # Free (non-contracted) dims, preserving their original order.
    free_self = [d for d in range(self.ndim) if d not in dims_self]
    free_other = [d for d in range(other.ndim) if d not in dims_other]

    free_self_sizes = [self.shape[d] for d in free_self]
    free_other_sizes = [other.shape[d] for d in free_other]

    M = math.prod(free_self_sizes) if free_self_sizes else 1
    N = math.prod(free_other_sizes) if free_other_sizes else 1
    K = math.prod([self.shape[d] for d in dims_self]) if dims_self else 1
    result_shape = free_self_sizes + free_other_sizes

    _check_out(out, self.dtype, self.device, result_shape)

    a2d = self.permute(free_self + dims_self).contiguous().reshape(M, K)
    b2d = other.permute(dims_other + free_other).contiguous().reshape(K, N)

    if (
        self.dtype == torch.float64
        or max(a2d.numel(), b2d.numel(), out.numel()) >= _INT32_LIMIT
    ):
        # fp64 accumulates in fp64 and the int64 offsets leave the int32
        # domain: the shared int64 kernel owns both.
        return _tensordot_impl(self, other, dims_self, dims_other, out=out)

    out2d = _as_out_2d(out, M, N)
    if out2d is not None:
        _gemm_into(a2d, b2d, out2d, M, N, K)
        return out

    # out has no 2-D-viewable layout (e.g. a strided higher-rank view): compute
    # into a temporary and copy, matching the shared out= path.
    tmp = torch.empty((M, N), device=self.device, dtype=self.dtype)
    _gemm_into(a2d, b2d, tmp, M, N, K)
    out.copy_(tmp.reshape(result_shape))
    return out
