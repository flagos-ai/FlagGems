"""Group-owned scaled GEMM tiles without a persistent scalar scheduler."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.scaled_grouped_mm import (
    _check_dims,
    _default_out_dtype,
    _normalize_bias,
    _normalize_scale,
    _resolve_shapes,
    _scaled_grouped_mm_fallback,
    _supports_triton_dot,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.readonly_data import prepare_shared_readonly

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _grouped_kernel(
    A,
    B,
    ScaleA,
    ScaleB,
    Offs,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    stride_ag: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bg: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cg: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_sag: tl.constexpr,
    stride_sbg: tl.constexpr,
    A_IS_2D: tl.constexpr,
    B_IS_2D: tl.constexpr,
    BIAS_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group = tl.program_id(2)
    m_start = 0
    n_start = 0
    k_start = 0
    m_size = tl.full((), M, tl.int32)
    n_size = tl.full((), N, tl.int32)
    k_size = tl.full((), K, tl.int32)
    if A_IS_2D or B_IS_2D:
        end = tl.load(Offs + group)
        previous = tl.load(Offs + tl.maximum(group - 1, 0))
        start = tl.where(group > 0, previous, 0)
        if A_IS_2D and not B_IS_2D:
            m_start = start
            m_size = end - start
        elif not A_IS_2D and B_IS_2D:
            n_start = start
            n_size = end - start
        else:
            k_start = start
            k_size = end - start
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M < m_size:
        if pid_n * BLOCK_N < n_size:
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            rk = tl.arange(0, BLOCK_K)
            m_valid = rm < m_size
            n_valid = rn < n_size
            gm = m_start + rm
            gn = n_start + rn
            a_base = A if A_IS_2D else A + group * stride_ag
            b_base = B if B_IS_2D else B + group * stride_bg
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for base in range(0, k_size, BLOCK_K):
                k_valid = base + rk < k_size
                gk = k_start + base + rk
                av = tl.load(
                    a_base + gm[:, None] * stride_am + gk[None, :] * stride_ak,
                    mask=m_valid[:, None] & k_valid[None, :],
                    other=0.0,
                )
                bv = tl.load(
                    b_base + gk[:, None] * stride_bk + gn[None, :] * stride_bn,
                    mask=k_valid[:, None] & n_valid[None, :],
                    other=0.0,
                )
                accumulator += tl.dot(av, bv, out_dtype=tl.float32, allow_tf32=False)
            scale_a_start = group * stride_sag
            scale_b_start = group * stride_sbg
            if A_IS_2D:
                if B_IS_2D:
                    scale_a_start = group * M
                else:
                    scale_a_start = m_start
            if B_IS_2D:
                if A_IS_2D:
                    scale_b_start = group * N
                else:
                    scale_b_start = n_start
            sa = tl.load(ScaleA + scale_a_start + rm, mask=m_valid, other=0.0)
            sb = tl.load(ScaleB + scale_b_start + rn, mask=n_valid, other=0.0)
            value = accumulator * sa[:, None] * sb[None, :]
            if BIAS_MODE == 1:
                bias_start = 0
                if B_IS_2D and not A_IS_2D:
                    bias_start = n_start
                bias = tl.load(Bias + bias_start + rn, mask=n_valid, other=0.0)
                value += bias[None, :]
            elif BIAS_MODE == 2:
                bias = tl.load(Bias + group * N + rn, mask=n_valid, other=0.0)
                value += bias[None, :]
            valid = m_valid[:, None] & n_valid[None, :]
            c_base = C + group * stride_cg if A_IS_2D == B_IS_2D else C
            tl.store(
                c_base + gm[:, None] * stride_cm + gn[None, :] * stride_cn,
                value.to(C.dtype.element_ty),
                mask=valid,
            )


def scaled_grouped_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    offs=None,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    logger.debug("GEMS_EVAS SCALED_GROUPED_MM")
    if scale_result is not None:
        raise RuntimeError("scale_result is not supported for scaled_grouped_mm")
    _check_dims(self, mat2)
    a_is_2d, b_is_2d, num_groups, M, N, K, out_shape, offs = _resolve_shapes(
        self, mat2, offs
    )
    output_dtype = out_dtype or _default_out_dtype(self.dtype)
    scale_multiplier = num_groups if a_is_2d and b_is_2d else 1
    scale_a = _normalize_scale(
        scale_a,
        self,
        dim=0,
        num_groups=num_groups,
        scale_multiplier=scale_multiplier,
        name="scale_a",
    )
    scale_b = _normalize_scale(
        scale_b,
        mat2,
        dim=1,
        num_groups=num_groups,
        scale_multiplier=scale_multiplier,
        name="scale_b",
    )
    bias, bias_mode = _normalize_bias(
        bias, a_is_2d=a_is_2d, b_is_2d=b_is_2d, num_groups=num_groups, N=N
    )
    if not _supports_triton_dot(self.dtype):
        return _scaled_grouped_mm_fallback(
            self,
            mat2,
            scale_a,
            scale_b,
            offs,
            bias,
            output_dtype,
            a_is_2d,
            b_is_2d,
            num_groups,
        )
    if self.stride(-2) > 1 and self.stride(-1) > 1:
        self = self.contiguous()
    mat2 = prepare_shared_readonly(mat2, name="mat2")
    if mat2.stride(-2) > 1 and mat2.stride(-1) > 1:
        mat2 = mat2.contiguous()
    scale_b = prepare_shared_readonly(scale_b, name="scale_b")
    bias = prepare_shared_readonly(bias, name="bias")
    out = torch.empty(out_shape, dtype=output_dtype, device=self.device)
    if out.numel() == 0:
        return out
    stride_ag = self.stride(0) if not a_is_2d else 0
    stride_am = self.stride(-2)
    stride_ak = self.stride(-1)
    stride_bg = mat2.stride(0) if not b_is_2d else 0
    stride_bk = mat2.stride(-2)
    stride_bn = mat2.stride(-1)
    stride_cg = out.stride(0) if out.dim() == 3 else 0
    stride_cm = out.stride(-2)
    stride_cn = out.stride(-1)
    stride_sag = scale_a.stride(0) if scale_a.dim() == 2 else 0
    stride_sbg = scale_b.stride(0) if scale_b.dim() == 2 else 0
    grid = (triton.cdiv(M, 32), triton.cdiv(N, 64), num_groups)
    with torch_device_fn.device(self.device):
        _grouped_kernel[grid](
            self,
            mat2,
            scale_a,
            scale_b,
            offs,
            bias,
            out,
            M,
            N,
            K,
            num_groups,
            stride_ag,
            stride_am,
            stride_ak,
            stride_bg,
            stride_bk,
            stride_bn,
            stride_cg,
            stride_cm,
            stride_cn,
            stride_sag,
            stride_sbg,
            A_IS_2D=a_is_2d,
            B_IS_2D=b_is_2d,
            BIAS_MODE=bias_mode,
            BLOCK_M=32,
            BLOCK_N=64,
            BLOCK_K=64,
            num_warps=1,
            num_stages=1,
        )
    return out
