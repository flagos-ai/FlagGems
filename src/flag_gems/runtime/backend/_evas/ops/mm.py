import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mm import get_higher_dtype, is_syrk_transpose_pair
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.gemm_contract import matrix_contract

from ..utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
    is_stream_capturing,
    replicate_to_dies,
)
from ..utils.entry import libentry
from ..utils.out_tensor import (
    commit_out_tensor,
    is_direct_writable_dense,
    prepare_out_tensor,
)
from ..utils.readonly_data import (
    _aliases_any,
    prepared_die0,
    prepared_dual_replicas,
    preserve_readonly_contiguous,
)

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    return tl.cdiv(a, b) * b - b


@triton.jit
def _mm_general_body(
    pid_m,
    pid_n,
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
    IS_FP64: tl.constexpr,
):
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < N

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            A + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B + (rk[:, None] * stride_bk + rn[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    acc = acc.to(C.dtype.element_ty)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(C, acc, mask=mask)


@libentry()
@triton.jit
def evas_mm_kernel_general(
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
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    _mm_general_body(
        pid_m,
        pid_n,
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
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        IS_FP64=IS_FP64,
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "K",
        "stride_am",
        "stride_wn",
        "stride_cm",
    ]
)
def evas_mm_kernel_nk(
    A,
    W,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < N

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            A + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w = tl.load(
            W + (rn[:, None] * stride_wn + rk[None, :] * stride_wk),
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        if a.dtype != w.dtype:
            a = a.to(C.dtype.element_ty)
            w = w.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, tl.trans(w), allow_tf32=False)
        else:
            acc += tl.dot(a, tl.trans(w), out_dtype=tl.float32, allow_tf32=False)

    acc = acc.to(C.dtype.element_ty)
    tl.store(
        C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn),
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _try_unzip_dim0(t):
    if (
        t.device.type != "lpu"
        or t.ndim != 2
        or t.shape[0] < 2
        or not t.is_contiguous()
        or t.storage_offset() != 0
    ):
        return None
    try:
        if t.split_dim() != 0:
            return None
        s0, s1 = torch.ops.lpu.unzip_double_die_tensor(t)
    except (AttributeError, RuntimeError):
        return None
    if (
        s0.ndim != 2
        or s1.ndim != 2
        or s0.shape[1] != t.shape[1]
        or s1.shape[1] != t.shape[1]
        or s0.shape[0] + s1.shape[0] != t.shape[0]
        or not s0.is_contiguous()
        or not s1.is_contiguous()
        or s0.storage_offset() != 0
        or s1.storage_offset() != 0
        or s0.split_dim() != -1
        or s1.split_dim() != -1
    ):
        return None
    return s0, s1


def _is_transposed_row_major_weight(b):
    """True when ``b`` is a zero-offset ``[K, N]`` transpose view of contiguous ``[N, K]``."""
    K, N = b.shape
    return (
        b.ndim == 2
        and b.storage_offset() == 0
        and b.stride(0) == 1
        and b.stride(1) == K
        and K >= 2
        and N >= 2
    )


def _launch_nk_single_die(a_d, w_d, c_d, M, N, K, bm, bn, bk):
    grid = (triton.cdiv(N, bn), triton.cdiv(M, bm))
    evas_mm_kernel_nk[grid](
        a_d,
        w_d,
        c_d,
        M,
        N,
        K,
        a_d.stride(0),
        a_d.stride(1),
        w_d.stride(0),
        w_d.stride(1),
        c_d.stride(0),
        c_d.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        IS_FP64=a_d.dtype == torch.float64,
        num_warps=1,
        num_stages=1,
    )


def _try_dual_die_fast_mm(a, b, c_dtype, out=None):
    """Avoid cross-die K-split stalls on LPU dual-die GEMMs.

    1) Column-parallel N-split for small-M transposed row-major weights
       (e.g. lm_head [M, K] @ [248320, K]^T): reads die0/die1 weight shards
       in-place via coalesced NK loads with zero weight copy or transpose.
    2) Data-parallel M-split for large-M with small/medium weights (e.g. ViT
       [4096, 1152] @ [3456, 1152]^T): keeps A and C sharded along M across
       dies and replicates the small weight locally onto each die, avoiding
       K-sharded cross-die traffic.
    """
    if (
        a.device.type != "lpu"
        or a.dtype not in (torch.bfloat16, torch.float16)
        or b.dtype != a.dtype
        or c_dtype != a.dtype
        or is_stream_capturing(a.device)
    ):
        return None
    M, K = a.shape
    _, N = b.shape
    if M == 0 or N == 0 or K == 0:
        return None

    from triton.backends.evas.launcher import die_affinity, dual_die_parallel

    dev_idx = 0 if a.device.index is None else int(a.device.index)
    is_nk = _is_transposed_row_major_weight(b)

    # Path 1: Small-M column-parallel N-split directly on split_dim=0 [N, K] weight
    if is_nk and out is None and M <= 32 and N >= 256:
        w = b.t()
        w_shards = _try_unzip_dim0(w)
        if w_shards is not None:
            w0, w1 = w_shards
            n0, n1 = w0.shape[0], w1.shape[0]
            bm = 16 if M <= 16 else 32
            bn = 256 if N >= 4096 else 128
            bk = 128 if K >= 128 else 64
            c_split = torch.ops.lpu.empty_with_format(
                (M, N), dtype=c_dtype, device=a.device, split_dim=1
            )
            c0, c1 = torch.ops.lpu.unzip_double_die_tensor(c_split)
            if c0.shape[1] == n0 and c1.shape[1] == n1:
                a_c = a if a.is_contiguous() else a.contiguous()
                a0 = copy_to_die(a_c, 0)
                a1 = copy_to_die(a_c, 1)
                with dual_die_parallel(dev_idx):
                    with die_affinity(0):
                        _launch_nk_single_die(a0, w0, c0, M, n0, K, bm, bn, bk)
                    with die_affinity(1):
                        _launch_nk_single_die(a1, w1, c1, M, n1, K, bm, bn, bk)
                return copy_to_die(c_split, 0)

    # Path 2: Data-parallel M-split when weight fits comfortably per die (<= 64 MiB)
    weight_bytes = b.numel() * b.element_size()
    if M >= 2 and weight_bytes <= (64 << 20):
        a_shards = _try_unzip_dim0(a)
        if a_shards is not None:
            if out is None:
                c = torch.ops.lpu.empty_with_format(
                    (M, N), dtype=c_dtype, device=a.device, split_dim=0
                )
            else:
                c = out
            c_shards = _try_unzip_dim0(c)
            if c_shards is not None and (
                c_shards[0].shape[0] == a_shards[0].shape[0]
                and c_shards[1].shape[0] == a_shards[1].shape[0]
            ):
                a0, a1 = a_shards
                c0, c1 = c_shards
                m0, m1 = a0.shape[0], a1.shape[0]
                bm = 16 if m0 <= 32 else (32 if m0 <= 64 else 64)
                bn = 128 if N >= 128 else 64
                bk = 128 if K >= 128 else 64
                if is_nk:
                    w = b.t()
                    reps = prepared_dual_replicas(w)
                    w0, w1 = reps if reps is not None else replicate_to_dies(w)
                    with dual_die_parallel(dev_idx):
                        with die_affinity(0):
                            _launch_nk_single_die(a0, w0, c0, m0, N, K, bm, bn, bk)
                        with die_affinity(1):
                            _launch_nk_single_die(a1, w1, c1, m1, N, K, bm, bn, bk)
                    return c
                if b.is_contiguous() and b.split_dim() == 0:
                    reps = prepared_dual_replicas(b)
                    b0, b1 = reps if reps is not None else replicate_to_dies(b)
                    with dual_die_parallel(dev_idx):
                        with die_affinity(0):
                            evas_mm_kernel_general[
                                (triton.cdiv(N, bn), triton.cdiv(m0, bm))
                            ](
                                a0,
                                b0,
                                c0,
                                m0,
                                N,
                                K,
                                a0.stride(0),
                                a0.stride(1),
                                b0.stride(0),
                                b0.stride(1),
                                c0.stride(0),
                                c0.stride(1),
                                BLOCK_M=bm,
                                BLOCK_N=bn,
                                BLOCK_K=bk,
                                GROUP_M=8,
                                IS_FP64=False,
                                num_warps=1,
                                num_stages=1,
                            )
                        with die_affinity(1):
                            evas_mm_kernel_general[
                                (triton.cdiv(N, bn), triton.cdiv(m1, bm))
                            ](
                                a1,
                                b1,
                                c1,
                                m1,
                                N,
                                K,
                                a1.stride(0),
                                a1.stride(1),
                                b1.stride(0),
                                b1.stride(1),
                                c1.stride(0),
                                c1.stride(1),
                                BLOCK_M=bm,
                                BLOCK_N=bn,
                                BLOCK_K=bk,
                                GROUP_M=8,
                                IS_FP64=False,
                                num_warps=1,
                                num_stages=1,
                            )
                    return c
    return None


def evas_general_mm(a, b, c, M, N, K):
    if M == 0 or N == 0:
        return c
    if K == 0:
        c.zero_()
        return c
    if M <= 32:
        block_m = 16
    elif M <= 64:
        block_m = 32
    else:
        block_m = 64
    grid_m = triton.cdiv(M, block_m)
    block_n = 128 if (N >= 1024 and triton.cdiv(N, 128) * grid_m >= 32) else 64
    if triton.cdiv(N, block_n) * grid_m < 16 and N >= 32:
        block_n = 32
    block_k = 128 if (K >= 128 and a.dtype in (torch.bfloat16, torch.float16)) else 64
    grid_n = triton.cdiv(N, block_n)
    grid = (grid_n, grid_m)

    # With a single M tile, directly accessing split_dim=0 tensors during
    # dual-die graph capture can add a copy per row. Stage through die 0
    # to reduce graph nodes and preserve the caller's output layout.
    stage_capture = (
        is_double_die_enabled()
        and grid_m == 1
        and M >= 2
        and a.device.type == "lpu"
        and is_stream_capturing(a.device)
    )
    if (
        stage_capture
        and a.is_contiguous()
        and a.storage_offset() == 0
        and a.split_dim() == 0
    ):
        a_in = torch.ops.lpu.empty_with_format(
            a.shape,
            dtype=a.dtype,
            device=a.device,
            split_dim=None,
            die_affinity=0,
        )
        a_in.copy_(a)
    else:
        a_in = a
    stage_c = (
        stage_capture
        and c.device.type == "lpu"
        and c.is_contiguous()
        and c.storage_offset() == 0
        and c.split_dim() == 0
    )
    if stage_c:
        c_out = torch.ops.lpu.empty_with_format(
            c.shape,
            dtype=c.dtype,
            device=c.device,
            split_dim=None,
            die_affinity=0,
        )
    else:
        c_out = c

    use_nk = (
        _is_transposed_row_major_weight(b)
        and a_in.dtype == b.dtype
        and a_in.dtype in (torch.bfloat16, torch.float16)
    )
    with torch_device_fn.device(a.device):
        if use_nk:
            w = b.t()
            evas_mm_kernel_nk[grid](
                a_in,
                w,
                c_out,
                M,
                N,
                K,
                a_in.stride(0),
                a_in.stride(1),
                w.stride(0),
                w.stride(1),
                c_out.stride(0),
                c_out.stride(1),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                IS_FP64=False,
                num_warps=1,
                num_stages=1,
            )
        else:
            evas_mm_kernel_general[grid](
                a_in,
                b,
                c_out,
                M,
                N,
                K,
                a_in.stride(0),
                a_in.stride(1),
                b.stride(0),
                b.stride(1),
                c_out.stride(0),
                c_out.stride(1),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                GROUP_M=8,
                IS_FP64=a_in.dtype == torch.float64,
                num_warps=1,
                num_stages=1,
            )
    if stage_c:
        c.copy_(c_out)
    return c


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_self_transpose"),
    key=["M", "K", "stride_am", "stride_ak"],
    strategy=["align32", "align32", "align32", "align32"],
    warmup=None,
    rep=None,
    do_bench=lambda kernel_call, quantiles: (kernel_call(), [0.0, 0.0, 0.0])[1],
)
@triton.jit
def evas_mm_kernel_syrk(
    A,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # Packed lower-triangular launch domain:
    #   pid = row * (row + 1) / 2 + col, where 0 <= col <= row.
    #
    # Invert by integer Newton sqrt to avoid scalar math::SqrtOp
    #   row^2 + row - 2*pid = 0
    #   => row = floor((-1 + isqrt(1 + 8*pid)) / 2)
    n = 1 + 8 * pid
    # 6 iterations of Newton: x = (x + n // x) // 2
    x = n
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    pid_m = (x - 1) // 2

    # Integer correction (same as mm_kernel_syrk in flag_gems/ops/mm.py)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_m = tl.where(tri_start > pid, pid_m - 1, pid_m)
    next_tri_start = (pid_m + 1) * (pid_m + 2) // 2
    pid_m = tl.where(next_tri_start <= pid, pid_m + 1, pid_m)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_n = pid - tri_start

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (pid_n * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < M
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            A + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            A + (rk[:, None] * stride_ak + rn[None, :] * stride_am),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    out = acc.to(C.dtype.element_ty)
    c_ptr = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < M)[None, :]
    tl.store(c_ptr, out, mask=mask)

    if pid_m > pid_n:
        c_t_ptr = C + (rn[:, None] * stride_cm + rm[None, :] * stride_cn)
        mask_t = (rn < M)[:, None] & (rm < M)[None, :]
        tl.store(c_t_ptr, tl.trans(out), mask=mask_t)


def evas_syrk_mm(a, c, M, K):
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * (triton.cdiv(M, META["BLOCK_M"]) + 1) // 2,
    )
    with torch_device_fn.device(a.device):
        evas_mm_kernel_syrk[grid](
            a,
            c,
            M,
            K,
            a.stride(0),
            a.stride(1),
            c.stride(0),
            c.stride(1),
        )
    return c


def _resolve_mm_weight(b, out=None):
    if out is not None and _aliases_any(b, out) and prepared_die0(b) is not None:
        raise ValueError("Output buffer must not alias a prepared read-only b")
    if b.stride(0) == 0 or b.stride(1) == 0:
        return b.contiguous()
    if b.stride(0) == 1 or b.stride(1) == 1:
        return b
    return preserve_readonly_contiguous(b)


def _alloc_mm_out(shape, dtype, device):
    M, N = shape
    if is_double_die_enabled() and device.type == "lpu" and M > 0 and N > 0:
        return torch.ops.lpu.empty_with_format(
            (M, N),
            dtype=dtype,
            device=device,
            split_dim=None if M <= 1 else 0,
            die_affinity=0,
        )
    return torch.empty((M, N), device=device, dtype=dtype)


@matrix_contract(2)
def mm(a, b):
    logger.debug("GEMS_EVAS MM")
    device = a.device
    dual = is_double_die_enabled()
    if not dual and is_syrk_transpose_pair(a, b):
        if a.stride(-1) != 1:
            a = a.contiguous()
        M, K = a.shape
        c = torch.empty((M, M), device=device, dtype=a.dtype)
        return evas_syrk_mm(a, c, M, K)
    if a.stride(0) == 0 or a.stride(1) == 0:
        a = a.contiguous()
    else:
        a = preserve_readonly_contiguous(a)
    b = _resolve_mm_weight(b)
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    if dual:
        fast = _try_dual_die_fast_mm(a, b, c_dtype)
        if fast is not None:
            return fast
    c = _alloc_mm_out((M, N), c_dtype, device)
    return evas_general_mm(a, b, c, M, N, K)


def mm_out(a, b, *, out):
    logger.debug("GEMS_EVAS MM_OUT")
    # Keep out= validation and allocation here: they depend on the original
    # output object, the read-only input registry, and the die layout.
    if a.ndim != 2 or b.ndim != 2:
        raise RuntimeError("expected two 2-D tensors")
    if a.dtype != b.dtype or a.device != b.device:
        raise RuntimeError("matrix inputs must have the same dtype and device")
    if a.shape[1] != b.shape[0]:
        raise RuntimeError("incompatible matrix dimensions")
    if out is None:
        raise TypeError("out is required")
    if _aliases_any(b, out) and prepared_die0(b) is not None:
        raise ValueError("Output buffer must not alias a prepared read-only b")
    if _aliases_any(a, out) and prepared_die0(a) is not None:
        raise ValueError("Output buffer must not alias a prepared read-only a")

    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    public_out, target, expected_shape = prepare_out_tensor(
        out,
        (M, N),
        c_dtype,
        a.device,
        inputs=(a, b),
        alloc_fn=_alloc_mm_out,
        allow_direct_write=is_direct_writable_dense,
        reject_overlap=True,
    )
    if M == 0 or N == 0:
        return commit_out_tensor(public_out, target, expected_shape)
    if K == 0:
        target.zero_()
        return commit_out_tensor(public_out, target, expected_shape)

    dual = is_double_die_enabled()
    if not dual and is_syrk_transpose_pair(a, b):
        if a.stride(-1) != 1:
            a = a.contiguous()
        evas_syrk_mm(a, target, M, K)
        return commit_out_tensor(public_out, target, expected_shape)
    if a.stride(0) == 0 or a.stride(1) == 0:
        a = a.contiguous()
    else:
        a = preserve_readonly_contiguous(a)
    b = _resolve_mm_weight(b, out=target)
    if dual and not _aliases_any(a, target) and not _aliases_any(b, target):
        fast = _try_dual_die_fast_mm(a, b, target.dtype, out=target)
        if fast is not None:
            return commit_out_tensor(public_out, fast, expected_shape)
    evas_general_mm(a, b, target, M, N, K)
    return commit_out_tensor(public_out, target, expected_shape)


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute the MoE router projection with an FP32 destination."""
    logger.debug("GEMS_EVAS ROUTER_GEMM")
    M = x.shape[0]
    N = weight.shape[0]
    if is_double_die_enabled():
        out = torch.ops.lpu.empty_with_format(
            (M, N),
            dtype=torch.float32,
            device=x.device,
            split_dim=None if M <= 1 else 0,
            die_affinity=0,
        )
    else:
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    if x.stride(0) == 0 or x.stride(1) == 0:
        x = x.contiguous()
    else:
        x = preserve_readonly_contiguous(x)
    if weight.stride(0) == 0 or weight.stride(1) == 0:
        weight = weight.contiguous()
    else:
        weight = preserve_readonly_contiguous(weight)
    assert x.shape[1] == weight.shape[1], "incompatible dimensions"
    return evas_general_mm(x, weight.t(), out, M, N, x.shape[1])
