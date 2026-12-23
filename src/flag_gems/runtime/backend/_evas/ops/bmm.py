import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.mm import get_higher_dtype
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.inference_views import (
    _has_mismatched_double_die_storage,
    _is_non_overlapping_and_dense_layout,
    materialize_detached_inference_view,
)
from ..utils.out_tensor import (
    commit_out_tensor,
    has_internal_overlap,
    prepare_out_tensor,
)
from ..utils.readonly_data import preserve_readonly_contiguous

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    pid_b = ext.program_id(2)

    A_batch = A + pid_b * stride_ab
    B_batch = B + pid_b * stride_bb
    O_batch = O + pid_b * stride_ob

    offs_m = (pid_m * TILE_M + tl.arange(0, TILE_M)).to(tl.int32)
    offs_n = (pid_n * TILE_N + tl.arange(0, TILE_N)).to(tl.int32)
    mask_m = offs_m < M
    mask_n = offs_n < N

    if IS_FP64:
        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    for start_k in range(0, K, TILE_K):
        offs_k = (start_k + tl.arange(0, TILE_K)).to(tl.int32)
        mask_k = offs_k < K
        a = tl.load(
            A_batch + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B_batch + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    tl.store(
        O_batch + (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on),
        acc.to(O.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _select_bmm_tiles(batch, M, N):
    tile_m = 16 if M <= 32 else 64
    tile_n = (
        128
        if (N >= 1024 and batch * triton.cdiv(N, 128) * triton.cdiv(M, tile_m) >= 32)
        else 64
    )
    if batch * triton.cdiv(N, tile_n) * triton.cdiv(M, tile_m) < 16 and N >= 32:
        tile_n = 32
    return tile_m, tile_n, 64


def _prepare_bmm_input(t):
    if 0 in t.stride():
        return t.contiguous()
    t = materialize_detached_inference_view(t)
    if t.stride(1) == 1 or t.stride(2) == 1:
        return t
    return preserve_readonly_contiguous(t)


def _unwrap_singleton_split_dim0(t):
    """Unwrap a batch-1 view whose physical double-die split lives on a 2-D base.

    Under ``torch.inference_mode()``, ``aten::einsum("mk,nk->mn", x, w)``
    unsqueezes 2-D ``split_dim=0`` operands into 3-D ``(1, M, K)`` / ``(1, K, N)``
    views with ``_base is None``. For transposed views like ``w.T.unsqueeze(0)``,
    FlagTree's buffer bridge compares the 3-D physical shape ``(1, N, K)`` against
    the 2-D physical shards ``(N/2, K)`` and fails geometry validation. Passing
    the squeezed 2-D tensor when ``batch == 1`` preserves the exact pointer and
    2-D strides while matching the physical shard rank without copying.
    """
    if (
        t.ndim == 3
        and t.shape[0] == 1
        and t.device.type == "lpu"
        and getattr(t, "_base", None) is None
        and hasattr(t, "split_dim")
        and t.split_dim() == 0
    ):
        return t.squeeze(0)
    return t


def _launch_bmm(A, B, out):
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    A = _prepare_bmm_input(A)
    B = _prepare_bmm_input(B)
    stride_ab, stride_am, stride_ak = A.stride(0), A.stride(1), A.stride(2)
    stride_bb, stride_bk, stride_bn = B.stride(0), B.stride(1), B.stride(2)
    A_arg = _unwrap_singleton_split_dim0(A)
    B_arg = _unwrap_singleton_split_dim0(B)
    tile_m, tile_n, tile_k = _select_bmm_tiles(batch, M, N)
    grid = (triton.cdiv(N, tile_n), triton.cdiv(M, tile_m), batch)
    with torch_device_fn.device(A.device):
        bmm_kernel[grid](
            A_arg,
            B_arg,
            out,
            M,
            N,
            K,
            stride_ab,
            stride_am,
            stride_ak,
            stride_bb,
            stride_bk,
            stride_bn,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
            IS_FP64=A.dtype == torch.float64,
            num_warps=1,
            num_stages=1,
        )
    return out


def _alloc_bmm_out(shape, dtype, device):
    batch, M, N = shape
    if (
        is_double_die_enabled()
        and device.type == "lpu"
        and batch > 0
        and M > 0
        and N > 0
    ):
        return torch.ops.lpu.empty_with_format(
            (batch, M, N),
            dtype=dtype,
            device=device,
            split_dim=0 if batch > 1 else None,
            die_affinity=0,
        )
    return torch.empty((batch, M, N), dtype=dtype, device=device)


def _can_direct_write_bmm_out(tensor: torch.Tensor) -> bool:
    if has_internal_overlap(tensor) or tensor.storage_offset() != 0:
        return False
    if tensor.device.type == "lpu" and _has_mismatched_double_die_storage(tensor):
        return False
    if tensor.is_contiguous():
        return True
    return tensor.stride(2) == 1 and _is_non_overlapping_and_dense_layout(
        tensor.shape, tensor.stride()
    )


def bmm(A, B):
    logger.debug("GEMS_EVAS BMM")
    assert A.ndim == 3 and B.ndim == 3, "bmm expects 3D tensors"
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, _ = A.shape
    _, _, N = B.shape
    out_dtype = get_higher_dtype(A.dtype, B.dtype)
    out = _alloc_bmm_out((batch, M, N), out_dtype, A.device)
    return _launch_bmm(A, B, out)


def bmm_out(A, B, out):
    logger.debug("GEMS_EVAS BMM_OUT")
    assert A.ndim == 3 and B.ndim == 3, "bmm expects 3D tensors"
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, _ = A.shape
    _, _, N = B.shape
    out_dtype = get_higher_dtype(A.dtype, B.dtype)
    public_out, target, expected_shape = prepare_out_tensor(
        out,
        (batch, M, N),
        out_dtype,
        A.device,
        inputs=(A, B),
        alloc_fn=_alloc_bmm_out,
        allow_direct_write=_can_direct_write_bmm_out,
        reject_overlap=True,
    )
    _launch_bmm(A, B, target)
    return commit_out_tensor(public_out, target, expected_shape)
