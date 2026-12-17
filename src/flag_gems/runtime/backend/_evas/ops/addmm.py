"""EVAS addmm with pure-affine 2D DMA tiles and zero-copy broadcast bias."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.readonly_data import (
    _aliases_any,
    prepare_shared_readonly,
    prepared_die0,
    preserve_readonly_contiguous,
)

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _evas_addmm_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_BIAS: tl.constexpr = True,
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
            a_ptr + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + (rk[:, None] * stride_bk + rn[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP64:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    c_mask = mask_m[:, None] & mask_n[None, :]
    res = acc * alpha
    if USE_BIAS:
        bias = tl.load(
            i_ptr + (rm[:, None] * stride_im + rn[None, :] * stride_in),
            mask=c_mask,
            other=0.0,
        )
        res = res + bias.to(acc.dtype) * beta

    tl.store(
        c_ptr + (rm[:, None] * stride_cm + rn[None, :] * stride_cn),
        res.to(c_ptr.dtype.element_ty),
        mask=c_mask,
    )


def _select_addmm_tiles(M, N):
    block_m = 16 if M <= 32 else 64
    block_n = (
        128
        if (N >= 1024 and triton.cdiv(N, 128) * triton.cdiv(M, block_m) >= 32)
        else 64
    )
    if triton.cdiv(N, block_n) * triton.cdiv(M, block_m) < 16 and N >= 32:
        block_n = 32
    return block_m, block_n, 64


def _alloc_2d_output(M, N, dtype, device):
    if is_double_die_enabled():
        return torch.ops.lpu.empty_with_format(
            (M, N),
            dtype=dtype,
            device=device,
            split_dim=None if M <= 1 else 0,
            die_affinity=0,
        )
    return torch.empty((M, N), device=device, dtype=dtype)


def _prepare_2d_mat(t, *, use_shared_ro=False, out=None, name="tensor"):
    if out is not None and _aliases_any(t, out) and prepared_die0(t) is not None:
        raise ValueError(f"Output buffer must not alias a prepared read-only {name}")
    if t.stride(0) == 0 or t.stride(1) == 0:
        return t.contiguous()
    if use_shared_ro:
        return prepare_shared_readonly(t, out=out, name=name)
    if t.stride(0) == 1 or t.stride(1) == 1:
        return t
    return preserve_readonly_contiguous(t)


def _evas_addmm_launch(bias, mat1, mat2, out, *, beta=1, alpha=1, check_alias=False):
    M, K = mat1.shape
    _, N = mat2.shape
    if M == 0 or N == 0:
        return out
    block_m, block_n, block_k = _select_addmm_tiles(M, N)
    grid_m = triton.cdiv(M, block_m)
    grid_n = triton.cdiv(N, block_n)
    use_shared_ro = grid_m == 1

    mat1 = _prepare_2d_mat(mat1)
    mat2 = _prepare_2d_mat(
        mat2,
        use_shared_ro=use_shared_ro,
        out=out if check_alias else None,
        name="mat2",
    )

    use_bias = beta != 0
    if use_bias:
        if use_shared_ro:
            bias_owner = prepare_shared_readonly(
                bias, out=out if check_alias else None, name="bias"
            )
        else:
            bias_owner = preserve_readonly_contiguous(bias)
        bias_view = bias_owner.broadcast_to((M, N))
        bias_arg = StridedBuffer(
            bias_owner, shape=bias_view.shape, strides=bias_view.stride()
        )
        stride_im, stride_in = bias_view.stride()
    else:
        bias_arg = out
        stride_im = stride_in = 0

    with torch_device_fn.device(mat1.device):
        _evas_addmm_kernel[(grid_n, grid_m)](
            mat1,
            mat2,
            bias_arg,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            stride_im,
            stride_in,
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            USE_BIAS=use_bias,
            IS_FP64=mat1.dtype == torch.float64,
            num_warps=1,
            num_stages=1,
        )
    return out


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_EVAS ADDMM")
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    M, _ = mat1.shape
    _, N = mat2.shape
    out = _alloc_2d_output(M, N, mat1.dtype, mat1.device)
    return _evas_addmm_launch(bias, mat1, mat2, out, beta=beta, alpha=alpha)


def addmm_(self, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_EVAS ADDMM_")
    assert self.dtype.is_floating_point, "Only floating-point dtypes are supported"
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        self.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    result = addmm(self, mat1, mat2, beta=beta, alpha=alpha)
    return self.copy_(result)


def addmm_out(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_EVAS ADDMM_OUT")
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    M, _ = mat1.shape
    _, N = mat2.shape
    if out is None:
        out = _alloc_2d_output(M, N, mat1.dtype, mat1.device)
    else:
        assert out.shape == (M, N), "Incompatible output shape"
    return _evas_addmm_launch(
        bias, mat1, mat2, out, beta=beta, alpha=alpha, check_alias=True
    )


def addmm_dtype(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1):
    logger.debug("GEMS_EVAS ADDMM_DTYPE")
    out = _alloc_2d_output(mat1.shape[0], mat2.shape[1], out_dtype, mat1.device)
    return addmm_dtype_out(bias, mat1, mat2, out_dtype, beta=beta, alpha=alpha, out=out)


def addmm_dtype_out(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1, out):
    logger.debug("GEMS_EVAS ADDMM_DTYPE_OUT")
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got {mat1.dtype} and {mat2.dtype}"
        )
    if out.dtype != out_dtype:
        raise RuntimeError(
            "out_dtype must be the same as the dtype of the provided out tensor"
        )
    if not (
        out_dtype == mat1.dtype
        or (
            out_dtype == torch.float32 and mat1.dtype in (torch.float16, torch.bfloat16)
        )
    ):
        raise RuntimeError(
            "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        )
    if bias.dtype != out_dtype and bias.dtype != mat1.dtype:
        raise RuntimeError("self dtype must match either out_dtype or mat1 dtype")

    bias_c = bias.to(out_dtype)
    return addmm_out(bias_c, mat1, mat2, beta=beta, alpha=alpha, out=out)
