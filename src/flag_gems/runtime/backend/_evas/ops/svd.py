"""EVAS SVD with packed original arithmetic and rank-17 stabilization."""

import logging

import torch
import triton

from flag_gems import runtime
from flag_gems.ops.svd import (
    SVDResult,
    _complete_svd_factor_kernel,
    _complete_zero_projection_kernel,
    _complex_svd_pick_s_kernel,
    _complex_svd_project_u_kernel,
    _complex_to_real_embedding_kernel,
    _compute_uv_false_result,
    _cyclic_jacobi_finalize_kernel,
    _cyclic_jacobi_init_kernel,
    _cyclic_jacobi_norm_kernel,
    _cyclic_jacobi_pair_kernel,
    _empty_svd_result,
    _normalize_projection_kernel,
    _rank1_svd,
    _svd_shape,
    _thin_reorthogonalize_kernel,
    _triton_bmm,
)
from flag_gems.ops.svd import svd as _generic_svd
from flag_gems.ops.to import _to_copy_func
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .svd_math import (
    _complex_svd_pick_orthonormal_v_kernel,
    _copy_complex_components,
    _cyclic_jacobi_pair_valid_kernel,
    _rank2_svd_kernel,
    _rank2_svd_tiny_kernel,
    _small_jacobi_svals_kernel,
    _small_jacobi_svd_kernel,
)
from .wide_arithmetic import _buffer, _launch

logger = logging.getLogger(__name__)


def _copy_to(value, output):
    if output.numel():
        shape = tuple(output.shape)
        _launch(
            _to_copy_func, [_buffer(value, shape)], (), [_buffer(output, shape)], shape
        )
    return output


def _rank2_packed(input):
    batch, m, n = _svd_shape(input)
    a = input.contiguous().reshape(batch, m, n)
    u = torch.empty((batch, m, 2), dtype=input.dtype, device=input.device)
    s = torch.empty((batch, 2), dtype=input.dtype, device=input.device)
    v = torch.empty((batch, n, 2), dtype=input.dtype, device=input.device)
    largest = max(m, n)
    block_r = triton.next_power_of_2(largest)
    if m >= n:
        packed_a = torch.empty((batch, n, m), dtype=input.dtype, device=input.device)
        _copy_to(a.transpose(-1, -2), packed_a)
        packed_u = torch.empty((batch, 2, m), dtype=input.dtype, device=input.device)
        kernel_a, kernel_u, kernel_v = (packed_a, packed_u, v)
    else:
        packed_v = torch.empty((batch, 2, n), dtype=input.dtype, device=input.device)
        kernel_a, kernel_u, kernel_v = (a, u, packed_v)
    with runtime.torch_device_fn.device(input.device):
        if largest <= 16 and batch >= 16:
            if largest <= 2:
                block_b = 8
            elif largest == 16:
                block_b = 2 if m >= n else 8
            else:
                block_b = 16
            _rank2_svd_tiny_kernel[triton.cdiv(batch, block_b),](
                kernel_a,
                kernel_u,
                s,
                kernel_v,
                BATCH=batch,
                M=m,
                N=n,
                TALL=m >= n,
                BLOCK_B=block_b,
                BLOCK_R=block_r,
                num_warps=1,
            )
        else:
            _rank2_svd_kernel[triton.cdiv(batch, 2),](
                kernel_a,
                kernel_u,
                s,
                kernel_v,
                M=m,
                N=n,
                TALL=m >= n,
                BLOCK_R=block_r,
                BATCH=batch,
                BLOCK_B=2,
                num_warps=1,
            )
    if m >= n:
        _copy_to(packed_u.transpose(-1, -2), u)
    else:
        _copy_to(packed_v.transpose(-1, -2), v)
    return (
        u.reshape(*input.shape[:-2], m, 2),
        s.reshape(*input.shape[:-2], 2),
        v.reshape(*input.shape[:-2], n, 2),
    )


def _rank_dispatch(input, some=True, compute_uv=True):
    if (
        input.device.type == "lpu"
        and input.dtype == torch.float32
        and (input.dim() >= 2)
        and some
        and compute_uv
    ):
        _, m, n = _svd_shape(input)
        if min(m, n) == 1:
            return SVDResult(*_rank1_svd(input))
        if min(m, n) == 2 and max(m, n) <= 2048:
            return SVDResult(*_rank2_packed(input))
    return _generic_svd(input, some=some, compute_uv=compute_uv)


def _small_jacobi_packed(input, compute_uv):
    batch, m, n = _svd_shape(input)
    k, rows = (min(m, n), max(m, n))
    a = input.contiguous().reshape(batch, m, n)
    if m >= n:
        packed_a = torch.empty((batch, n, m), dtype=input.dtype, device=input.device)
        _copy_to(a.transpose(-1, -2), packed_a)
    else:
        packed_a = a
    a_work = torch.empty((batch, k, rows), dtype=torch.float32, device=input.device)
    s = torch.empty((batch, k), dtype=input.dtype, device=input.device)
    block_r, block_k = (triton.next_power_of_2(rows), triton.next_power_of_2(k))
    kwargs = dict(
        M=m,
        N=n,
        K=k,
        ROWS=rows,
        TALL=m >= n,
        BLOCK_R=block_r,
        BLOCK_K=block_k,
        SWEEPS=3 if k <= 4 else 5,
        BATCH=batch,
        BLOCK_B=2,
        num_warps=1,
    )
    with runtime.torch_device_fn.device(input.device):
        if compute_uv:
            v_work = torch.empty(
                (batch, k, k), dtype=torch.float32, device=input.device
            )
            u = torch.empty((batch, m, k), dtype=input.dtype, device=input.device)
            v = torch.empty((batch, n, k), dtype=input.dtype, device=input.device)
            packed_u = torch.empty(
                (batch, k, m), dtype=input.dtype, device=input.device
            )
            packed_v = torch.empty(
                (batch, k, n), dtype=input.dtype, device=input.device
            )
            _small_jacobi_svd_kernel[triton.cdiv(batch, 2),](
                packed_a, a_work, v_work, packed_u, s, packed_v, **kwargs
            )
            _copy_to(packed_u.transpose(-1, -2), u)
            _copy_to(packed_v.transpose(-1, -2), v)
            return (
                u.reshape(*input.shape[:-2], m, k),
                s.reshape(*input.shape[:-2], k),
                v.reshape(*input.shape[:-2], n, k),
            )
        _small_jacobi_svals_kernel[triton.cdiv(batch, 2),](
            packed_a, a_work, s, **kwargs
        )
    return s.reshape(*input.shape[:-2], k)


def _rank_small_dispatch(input, some=True, compute_uv=True):
    if (
        input.device.type == "lpu"
        and input.dtype == torch.float32
        and (input.dim() >= 2)
    ):
        batch, m, n = _svd_shape(input)
        k, rows = (min(m, n), max(m, n))
        if 0 in input.shape[-2:]:
            return SVDResult(*_empty_svd_result(input, some, compute_uv))
        use_batched_cyclic16 = k == 16 and batch >= 8 and (rows <= 64)
        use_small4 = k == 4 and m == 4 and (n == 4) and (batch >= 16)
        if (
            3 <= k <= 16
            and rows <= 1024
            and (not use_batched_cyclic16)
            and (not use_small4)
            and some
            and compute_uv
        ):
            return SVDResult(*_small_jacobi_packed(input, True))
        if 3 <= k <= 16 and rows <= 1024 and (not compute_uv):
            return SVDResult(
                *_compute_uv_false_result(input, _small_jacobi_packed(input, False))
            )
    return _rank_dispatch(input, some, compute_uv)


def _cyclic_jacobi_svd(input):
    batch, m, n = _svd_shape(input)
    k = min(m, n)
    rows = max(m, n)
    a = input.contiguous().reshape(batch, m, n)
    a_work = torch.empty((batch, k, rows), dtype=torch.float32, device=input.device)
    v_work = torch.empty((batch, k, k), dtype=torch.float32, device=input.device)
    s_work = torch.empty((batch, k), dtype=torch.float32, device=input.device)
    u = torch.empty((batch, m, k), dtype=input.dtype, device=input.device)
    s = torch.empty((batch, k), dtype=input.dtype, device=input.device)
    v = torch.empty((batch, n, k), dtype=input.dtype, device=input.device)
    block_r = triton.next_power_of_2(rows)
    block_k = triton.next_power_of_2(k)
    sweeps = 6 if k == 32 else 8 if k < 32 else 12
    tail_steps = 20 if k == 32 else 0
    round_size = k if k % 2 == 0 else k + 1
    serial_medium = 16 <= k <= 32 and rows <= 64 and (batch <= 32)
    with torch_device_fn.device(input.device):
        _cyclic_jacobi_init_kernel[batch, k](
            a,
            a_work,
            v_work,
            M=m,
            N=n,
            K=k,
            ROWS=rows,
            TALL=m >= n,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            num_warps=1,
        )
        if serial_medium:
            for _ in range(sweeps):
                for step in range(round_size - 1):
                    _cyclic_jacobi_pair_valid_kernel[triton.cdiv(batch, 2), k // 2](
                        a_work,
                        v_work,
                        step,
                        K=k,
                        ROUND=round_size,
                        ROWS=rows,
                        BLOCK_R=block_r,
                        BLOCK_K=block_k,
                        BATCH=batch,
                        BLOCK_B=2,
                        num_warps=1,
                    )
            for step in range(tail_steps):
                _cyclic_jacobi_pair_valid_kernel[triton.cdiv(batch, 2), k // 2](
                    a_work,
                    v_work,
                    step,
                    K=k,
                    ROUND=round_size,
                    ROWS=rows,
                    BLOCK_R=block_r,
                    BLOCK_K=block_k,
                    BATCH=batch,
                    BLOCK_B=2,
                    num_warps=1,
                )
        else:
            for _ in range(sweeps):
                for step in range(round_size - 1):
                    _cyclic_jacobi_pair_kernel[batch, round_size // 2](
                        a_work,
                        v_work,
                        step,
                        K=k,
                        ROUND=round_size,
                        ROWS=rows,
                        BLOCK_R=block_r,
                        BLOCK_K=block_k,
                        num_warps=1,
                    )
        _cyclic_jacobi_norm_kernel[batch, k](
            a_work,
            s_work,
            K=k,
            ROWS=rows,
            BLOCK_R=block_r,
            num_warps=1,
        )
        _cyclic_jacobi_finalize_kernel[batch, k](
            a_work,
            v_work,
            s_work,
            u,
            s,
            v,
            M=m,
            N=n,
            K=k,
            ROWS=rows,
            TALL=m >= n,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            num_warps=1,
        )
    if k <= 17 and rows <= 64:
        with torch_device_fn.device(input.device):
            if m >= n:
                _thin_reorthogonalize_kernel[batch,](
                    v, ROWS=n, K=k, BLOCK_R=triton.next_power_of_2(n), num_warps=1
                )
            else:
                _thin_reorthogonalize_kernel[batch,](
                    u, ROWS=m, K=k, BLOCK_R=triton.next_power_of_2(m), num_warps=1
                )
        if m >= n:
            u = _triton_bmm(a, v, (batch, m, k))
            projected = u
            projected_rows = m
        else:
            a_t = a.transpose(1, 2).contiguous()
            v = _triton_bmm(a_t, u, (batch, n, k))
            projected = v
            projected_rows = n
        with torch_device_fn.device(input.device):
            _normalize_projection_kernel[batch, k](
                projected,
                s,
                ROWS=projected_rows,
                K=k,
                BLOCK_R=triton.next_power_of_2(projected_rows),
                num_warps=1,
            )
            _complete_zero_projection_kernel[batch, k](
                projected,
                s,
                ROWS=projected_rows,
                K=k,
                BLOCK_R=triton.next_power_of_2(projected_rows),
                num_warps=1,
            )
            # Projection of a tiny singular direction can amplify FP32
            # cancellation. Reuse the original stabilization for rank 17 too.
            if k <= 17:
                _thin_reorthogonalize_kernel[batch,](
                    projected,
                    ROWS=projected_rows,
                    K=k,
                    BLOCK_R=triton.next_power_of_2(projected_rows),
                    num_warps=1,
                )
    return (
        u.reshape(*input.shape[:-2], m, k),
        s.reshape(*input.shape[:-2], k),
        v.reshape(*input.shape[:-2], n, k),
    )


def _float_dispatch(input, some=True, compute_uv=True):
    if (
        input.device.type == "lpu"
        and input.dtype == torch.float32
        and (input.dim() >= 2)
        and some
        and compute_uv
    ):
        batch, m, n = _svd_shape(input)
        k, rows = (min(m, n), max(m, n))
        if batch <= 32 and rows <= 64 and (16 <= k <= 32) and (k > 16 or batch >= 8):
            return SVDResult(*_cyclic_jacobi_svd(input))
    return _rank_small_dispatch(input, some, compute_uv)


def _low_precision_svd_via_float32(input, some=True, compute_uv=True):
    u, s, v = svd(input.to(torch.float32), some=some, compute_uv=compute_uv)
    return (u.to(input.dtype), s.to(input.dtype), v.to(input.dtype))


def _some_false_svd_via_thin(input):
    batch, m, n = _svd_shape(input)
    k = min(m, n)
    thin_u, s, thin_v = svd(input, some=True, compute_uv=True)
    u = torch.empty((*input.shape[:-2], m, m), dtype=input.dtype, device=input.device)
    v = torch.empty((*input.shape[:-2], n, n), dtype=input.dtype, device=input.device)
    with torch_device_fn.device(input.device):
        _complete_svd_factor_kernel[batch,](
            thin_u,
            u,
            ROWS=m,
            THIN_COLS=k,
            FULL_COLS=m,
            BLOCK_ROWS=triton.next_power_of_2(m),
            BLOCK_COLS=triton.next_power_of_2(m),
            num_warps=1,
            num_stages=1,
        )
        _complete_svd_factor_kernel[batch,](
            thin_v,
            v,
            ROWS=n,
            THIN_COLS=k,
            FULL_COLS=n,
            BLOCK_ROWS=triton.next_power_of_2(n),
            BLOCK_COLS=triton.next_power_of_2(n),
            num_warps=1,
            num_stages=1,
        )
    return (u, s, v)


def _complex_words(value):
    return StridedBuffer(
        value,
        shape=(*value.shape, 2),
        strides=(*tuple(2 * s for s in value.stride()), 1),
        dtype=torch.float32,
    )


def _pack_complex_components(real, imag, result, shape):
    # Own the public complex allocation throughout both component writes.
    _, rows, k = shape
    outputs = [
        StridedBuffer(
            result,
            shape=shape,
            strides=(2 * rows * k, 2 * k, 2),
            dtype=torch.float32,
            offset=component,
        )
        for component in (0, 1)
    ]
    _launch(
        _copy_complex_components,
        [_buffer(real, shape), _buffer(imag, shape)],
        (),
        outputs,
        shape,
    )


def _complex_svd_packed(input):
    batch, m, n = _svd_shape(input)
    k = min(m, n)
    a_ri = _complex_words(input.contiguous())
    real_matrix = torch.empty(
        (batch, 2 * m, 2 * n), dtype=torch.float32, device=input.device
    )
    with torch_device_fn.device(input.device):
        _complex_to_real_embedding_kernel[(batch,)](
            a_ri,
            real_matrix,
            M=m,
            N=n,
            BLOCK_SIZE=triton.next_power_of_2(4 * m * n),
            num_warps=1,
        )
    _, s_real, v_real = svd(real_matrix, some=True, compute_uv=True)
    s = torch.empty((batch, k), dtype=torch.float32, device=input.device)
    u = torch.empty((*input.shape[:-2], m, k), dtype=input.dtype, device=input.device)
    v = torch.empty((*input.shape[:-2], n, k), dtype=input.dtype, device=input.device)
    real_in = torch.empty((batch, k, n), dtype=torch.float32, device=input.device)
    imag_in = torch.empty_like(real_in)
    _copy_to(v_real[:, :n, ::2].transpose(-1, -2), real_in)
    _copy_to(v_real[:, n:, ::2].transpose(-1, -2), imag_in)
    real_out = torch.empty_like(real_in)
    imag_out = torch.empty_like(imag_in)
    with torch_device_fn.device(input.device):
        _complex_svd_pick_s_kernel[(batch,)](
            s_real, s, K=k, REAL_K=2 * k, BLOCK_K=triton.next_power_of_2(k), num_warps=1
        )
        _complex_svd_pick_orthonormal_v_kernel[(batch,)](
            real_in,
            imag_in,
            real_out,
            imag_out,
            ROWS=n,
            K=k,
            REAL_K=2 * k,
            BLOCK_ROWS=triton.next_power_of_2(n),
            BLOCK_K=triton.next_power_of_2(k),
            num_warps=1,
        )
        _pack_complex_components(
            real_out.transpose(-1, -2), imag_out.transpose(-1, -2), v, (batch, n, k)
        )
        _complex_svd_project_u_kernel[(batch,)](
            a_ri,
            _complex_words(v),
            s,
            _complex_words(u),
            M=m,
            N=n,
            K=k,
            BLOCK_SIZE=triton.next_power_of_2(m * k),
            num_warps=1,
        )
    return u, s.reshape(*input.shape[:-2], k), v


def svd(input, some=True, compute_uv=True):
    logger.debug("GEMS_EVAS SVD")
    if input.device.type == "lpu" and input.dim() >= 2:
        if (
            input.dtype == torch.complex64
            and some
            and compute_uv
            and 0 not in input.shape[-2:]
            and max(input.shape[-2:]) <= 16
        ):
            return SVDResult(*_complex_svd_packed(input))
        if input.dtype in (torch.float16, torch.bfloat16):
            return SVDResult(*_low_precision_svd_via_float32(input, some, compute_uv))
        if (
            input.dtype == torch.float32
            and not some
            and compute_uv
            and 0 not in input.shape[-2:]
            and max(input.shape[-2:]) <= 64
        ):
            return SVDResult(*_some_false_svd_via_thin(input))
    return _float_dispatch(input, some, compute_uv)
