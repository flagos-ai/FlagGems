import logging

import torch
import triton
import triton.language as tl

from ..utils.double_die import is_double_die_enabled, is_stream_capturing
from ..utils.readonly_data import prepare_shared_readonly, preserve_readonly_contiguous

logger = logging.getLogger(__name__)


@triton.jit
def _matmul_kernel(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SCALAR_BS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int32)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int32)
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int32)
    mask_m = offs_am < M
    mask_n = offs_bn < N

    if SCALAR_BS:
        bs_n_idx = pid_n // (GROUP_N // BLOCK_SIZE_N)
        bs_row_off = bs_n_idx * stride_Bs_n
    else:
        offs_bsn = offs_bn // GROUP_N
        Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_iters = tl.cdiv(K, BLOCK_SIZE_K)
    for k in range(0, k_iters):
        k_start = k * BLOCK_SIZE_K
        rk = k_start + offs_k
        mask_k = rk < K
        a = tl.load(
            A + (offs_am[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B + (rk[:, None] * stride_bk + offs_bn[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if BLOCK_SIZE_K == GROUP_K:
            offs_ks = k
        else:
            offs_ks = k_start // GROUP_K
        a_s = tl.load(
            As + (offs_am * stride_As_m + offs_ks * stride_As_k),
            mask=mask_m,
            other=0.0,
        )
        if SCALAR_BS:
            b_s = tl.load(Bs + (bs_row_off + offs_ks * stride_Bs_k))
            accumulator += tl.dot(a, b) * (a_s[:, None] * b_s)
        else:
            b_s = tl.load(
                Bs_ptrs + offs_ks * stride_Bs_k,
                mask=mask_n,
                other=0.0,
            )
            accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    tl.store(
        C + (offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn),
        c,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def w8a8_block_fp8_matmul(A, B, As, Bs, block_size, output_dtype=torch.bfloat16):
    logger.debug("GEMS_EVAS W8A8_BLOCK_FP8_MATMUL")
    assert len(block_size) == 2
    block_n, block_k = block_size
    assert block_n > 0 and block_k >= 16 and triton.next_power_of_2(block_k) == block_k
    assert A.ndim >= 2 and A.is_contiguous()
    assert A.shape[-1] == B.shape[-1] and A.shape[:-1] == As.shape[:-1]
    assert B.ndim == 2 and Bs.ndim == 2
    N, K = B.shape
    assert K > 0
    assert triton.cdiv(K, block_k) == As.shape[-1] == Bs.shape[1]
    assert triton.cdiv(N, block_n) == Bs.shape[0]
    assert all(t.device == A.device for t in (B, As, Bs))
    As = preserve_readonly_contiguous(As)
    shape = (*A.shape[:-1], N)
    M = A.numel() // K
    bm = 16 if M <= 32 else 32
    bn = 128 if (block_n >= 128 and block_n % 128 == 0 and N >= 128) else 64
    scalar_bs = bn <= block_n and block_n % bn == 0
    grid_m = triton.cdiv(M, bm)
    grid_n = triton.cdiv(N, bn)
    dual = is_double_die_enabled()
    single_owner = A.shape[0] == 1
    if dual:
        C = torch.ops.lpu.empty_with_format(
            shape,
            dtype=output_dtype,
            device=A.device,
            split_dim=None if single_owner else 0,
            die_affinity=0,
        )
    else:
        C = torch.empty(shape, dtype=output_dtype, device=A.device)
    if C.numel() == 0:
        return C
    # During LPUGraph capture with grid_m == 1 (M <= 16) and split_dim=0 output,
    # both dies span all M rows along N; writing directly to a split_dim=0 root
    # would emit 2*M per-row slice writeback copies (3 graph nodes each). Stage
    # through a die-0 complete buffer borrowed cross-die (1 kernel node) and
    # publish into the split_dim=0 output with one contiguous copy (2 nodes) so
    # callers retain split_dim=0 placement for downstream non-contiguous views.
    stage_capture_output = (
        dual and not single_owner and grid_m == 1 and is_stream_capturing(A.device)
    )
    C_out = (
        torch.ops.lpu.empty_with_format(
            shape,
            dtype=output_dtype,
            device=A.device,
            split_dim=None,
            die_affinity=0,
        )
        if stage_capture_output
        else C
    )
    if grid_m == 1 and grid_n == 1:
        B = prepare_shared_readonly(B, name="B")
        Bs = prepare_shared_readonly(Bs, name="Bs")
    else:
        B = preserve_readonly_contiguous(B)
        Bs = preserve_readonly_contiguous(Bs)
    grid = (grid_n, grid_m)
    _matmul_kernel[grid](
        A,
        B,
        C_out,
        As,
        Bs,
        M,
        N,
        K,
        A.stride(-2),
        A.stride(-1),
        B.stride(1),
        B.stride(0),
        C_out.stride(-2),
        C_out.stride(-1),
        As.stride(-2),
        As.stride(-1),
        Bs.stride(1),
        Bs.stride(0),
        GROUP_N=block_n,
        GROUP_K=block_k,
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=block_k,
        SCALAR_BS=scalar_bs,
        num_warps=1,
        num_stages=1,
    )
    if stage_capture_output:
        C.copy_(C_out)
    return C
