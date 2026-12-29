import math
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

VENDOR_NAME = getattr(flag_gems, "vendor_name", "")
IS_ASCEND = VENDOR_NAME == "ascend"
IS_ILUVATAR = VENDOR_NAME == "iluvatar"
IS_KUNLUNXIN = VENDOR_NAME == "kunlunxin"
SUPPORT_FP64 = flag_gems.runtime.device.support_fp64


CHOLESKY_SOLVE_BASIC_SHAPES = [
    (2, 1),
    (4, 2),
    (8, 4),
    (16, 8),
    (32, 8),
    (32, 16),
]
CHOLESKY_SOLVE_LARGE_SHAPES = [(64, 8), (128, 4)]
CHOLESKY_SOLVE_BLOCKED_SINGLE_RHS_SHAPES = [
    (8, 1),
    (16, 1),
    (32, 1),
    (64, 1),
    (128, 1),
    (256, 1),
    (2, 128, 1),
]
CHOLESKY_SOLVE_SMALL_GATHER_SINGLE_RHS_SHAPES = [(33, 1), (48, 1), (63, 1)]
CHOLESKY_SOLVE_FP64_BLOCKED_SHAPES = [
    (64, 4),
    (128, 16),
    (256, 16),
    (256, 128),
]
CHOLESKY_SOLVE_FP32_BLOCKED_UPPER_SHAPES = [
    (64, 4),
    (64, 33),
    (64, 128),
    (128, 16),
    (128, 64),
    (256, 128),
]
CHOLESKY_SOLVE_FP32_BLOCKED_LOWER_SHAPES = [
    (128, 16),
    (128, 64),
    (256, 16),
    (256, 128),
]
CHOLESKY_SOLVE_BATCH_SHAPES = [(2, 4, 1), (3, 8, 2), (2, 3, 16, 4)]
CHOLESKY_SOLVE_RHS_BOUNDARY_SHAPES = [
    (64, 15),
    (64, 16),
    (64, 17),
    (64, 31),
    (64, 32),
    (64, 33),
]
CHOLESKY_SOLVE_UPPER_SHAPES = [
    (2, 1),
    (4, 2),
    (8, 4),
    (16, 8),
    (2, 16, 4),
    (8, 32, 8),
]
CHOLESKY_SOLVE_BROADCAST_SHAPES = [
    ((2, 1, 3, 4, 4), (2, 1, 3, 4, 6)),
    ((2, 1, 3, 4, 4), (4, 6)),
    ((4, 4), (2, 1, 3, 4, 2)),
    ((1, 3, 1, 4, 4), (2, 1, 3, 4, 5)),
]
CHOLESKY_SOLVE_COMPLEX_SHAPES = [
    (2, 1),
    (4, 2),
    (16, 5),
    (33, 4),
    (64, 8),
    (2, 16, 4),
]
CHOLESKY_SOLVE_COMPLEX_BLOCKED_SHAPES = [
    (64, 1),
    (64, 4),
    (64, 33),
    (128, 1),
    (128, 16),
    (256, 1),
    (256, 128),
]


def _use_cpu_complex_path(dtype):
    # MUSA and T-Head cannot reliably build Hermitian complex inputs with the
    # vendor torch stack, so assemble them on CPU and move them to the device.
    return VENDOR_NAME in ("thead", "mthreads") and dtype in (
        torch.complex64,
        torch.complex128,
    )


def _use_cpu_complex_validation(dtype):
    return IS_ILUVATAR and dtype in (torch.complex64, torch.complex128)


def _move_setup_tensors_to_device(build_on_cpu, *tensors):
    if build_on_cpu:
        return tuple(tensor.to(flag_gems.device) for tensor in tensors)
    return tensors


def _needs_cpu_lapack_fallback(tensor):
    return (
        VENDOR_NAME == "mthreads"
        and tensor.device.type == "cpu"
        and not torch._C.has_lapack
    )


def _cholesky_factor(matrix, upper=False):
    if _needs_cpu_lapack_fallback(matrix):
        import numpy as np

        factor = torch.from_numpy(np.linalg.cholesky(matrix.numpy()))
        return factor.mH.resolve_conj().contiguous() if upper else factor
    return torch.linalg.cholesky(matrix, upper=upper)


def _conditioned_qr(matrix):
    if _needs_cpu_lapack_fallback(matrix):
        import numpy as np

        return torch.from_numpy(np.linalg.qr(matrix.numpy())[0])
    return torch.linalg.qr(matrix)[0]


def _make_cholesky_solve_inputs(shape, dtype, matrix_scale=1.0, rhs_scale=1.0):
    *batch_dims, n, nrhs = shape
    build_on_cpu = _use_cpu_complex_path(dtype)
    setup_device = "cpu" if build_on_cpu else flag_gems.device
    B_mat = torch.randn(*batch_dims, n, n, dtype=dtype, device=setup_device)
    eye = torch.eye(n, dtype=dtype, device=setup_device)
    for _ in batch_dims:
        eye = eye.unsqueeze(0)
    A = matrix_scale * (B_mat @ B_mat.mH) + eye * 0.5
    L = _cholesky_factor(A)
    rhs = rhs_scale * torch.randn(
        *batch_dims, n, nrhs, dtype=dtype, device=setup_device
    )
    return _move_setup_tensors_to_device(build_on_cpu, A, L, rhs)


def _make_cholesky_solve_broadcast_inputs(A_shape, rhs_shape, dtype, upper=False):
    *batch_dims, n, _ = A_shape
    build_on_cpu = _use_cpu_complex_path(dtype)
    setup_device = "cpu" if build_on_cpu else flag_gems.device
    B_mat = torch.randn(*batch_dims, n, n, dtype=dtype, device=setup_device)
    eye = torch.eye(n, dtype=dtype, device=setup_device)
    for _ in batch_dims:
        eye = eye.unsqueeze(0)
    A = B_mat @ B_mat.mH + eye * 0.5
    factor = _cholesky_factor(A, upper=upper)
    rhs = torch.randn(*rhs_shape, dtype=dtype, device=setup_device)
    return _move_setup_tensors_to_device(build_on_cpu, A, factor, rhs)


def _make_conditioned_inputs(shape, dtype):
    *batch_dims, n, nrhs = shape
    build_on_cpu = IS_ASCEND or _use_cpu_complex_path(dtype)
    setup_device = "cpu" if build_on_cpu else flag_gems.device
    is_single_precision = dtype in (torch.float32, torch.complex64)
    real_dtype = torch.float32 if is_single_precision else torch.float64
    condition = 1e3 if is_single_precision else 1e6
    Q_src = torch.randn(*batch_dims, n, n, dtype=dtype, device=setup_device)
    Q = _conditioned_qr(Q_src)
    eigs = torch.logspace(
        0.0,
        math.log10(condition),
        n,
        dtype=real_dtype,
        device=setup_device,
    )
    A = (Q * eigs) @ Q.mH
    L = _cholesky_factor(A)
    rhs = torch.randn(*batch_dims, n, nrhs, dtype=dtype, device=setup_device)
    return _move_setup_tensors_to_device(build_on_cpu, A, L, rhs)


def _make_noncontiguous_last_dim(tensor):
    holder = torch.empty(
        *tensor.shape[:-1],
        tensor.shape[-1] * 2,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    holder[..., ::2] = tensor
    return holder[..., ::2]


def _native_cholesky_solve(rhs, factor, upper):
    if _needs_cpu_lapack_fallback(rhs):
        import numpy as np

        array = factor.resolve_conj().resolve_neg().numpy()
        triangle = np.triu(array) if upper else np.tril(array)
        adjoint = triangle.swapaxes(-1, -2).conj()
        first, second = (adjoint, triangle) if upper else (triangle, adjoint)
        right = rhs.resolve_conj().resolve_neg().numpy()
        batch_shape = np.broadcast_shapes(triangle.shape[:-2], right.shape[:-2])
        matrix_shape = (*batch_shape, *triangle.shape[-2:])
        first = np.broadcast_to(first, matrix_shape)
        second = np.broadcast_to(second, matrix_shape)
        right = np.broadcast_to(right, (*batch_shape, *right.shape[-2:]))
        return torch.from_numpy(np.linalg.solve(second, np.linalg.solve(first, right)))
    return torch.cholesky_solve(rhs, factor, upper=upper)


def _reference_cholesky_solve(rhs, factor, upper=False):
    if _use_cpu_complex_path(rhs.dtype):
        ref_out = _native_cholesky_solve(
            rhs.detach().cpu(), factor.detach().cpu(), upper=upper
        )
        return ref_out if utils.TO_CPU else ref_out.to(rhs.device)

    ref_rhs = utils.to_reference(rhs)
    ref_factor = utils.to_reference(factor)
    return _native_cholesky_solve(ref_rhs, ref_factor, upper=upper)


def _solve_with_gems(rhs, L, upper=False):
    return flag_gems.cholesky_solve(rhs, L, upper=upper)


def _solve_out_with_gems(rhs, L, out, upper=False):
    return flag_gems.cholesky_solve_out(rhs, L, upper=upper, out=out)


def _assert_cholesky_solve_close(result, reference, dtype):
    if _use_cpu_complex_validation(dtype):
        # CoreX IXRTC cannot compile the complex abs/isclose kernel generated
        # by torch.testing.assert_close. The solve still runs on the device;
        # only copy the completed results to CPU for validation.
        result = result.detach().contiguous().cpu()
        reference = reference.detach().contiguous().cpu()
    if dtype == torch.complex128:
        result = utils.to_cpu(result, reference)
        torch.testing.assert_close(result, reference, atol=1e-7, rtol=1e-7)
    else:
        utils.gems_assert_close(result, reference, dtype)


def _assert_backward_error(A, X, rhs, dtype):
    if IS_ASCEND or _use_cpu_complex_path(dtype) or _use_cpu_complex_validation(dtype):
        # Ascend falls back to CPU during input construction, while T-Head and
        # MUSA lack a reliable complex GEMM for the residual calculation. CoreX
        # cannot compile every complex validation kernel used here either.
        A = A.detach().contiguous().cpu()
        X = X.detach().contiguous().cpu()
        rhs = rhs.detach().contiguous().cpu()

    residual = A @ X - rhs
    denom = A.norm() * X.norm() + rhs.norm()
    is_single_precision = dtype in (torch.float32, torch.complex64)
    real_dtype = torch.float32 if is_single_precision else torch.float64
    backward_error = residual.norm() / denom.clamp_min(torch.finfo(real_dtype).eps)
    threshold = 1e-3 if is_single_precision else 1e-10
    assert (
        backward_error.item() < threshold
    ), f"Backward error too large: {backward_error.item()} >= {threshold}"


def _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=False):
    ref_out = _reference_cholesky_solve(rhs, factor, upper=upper)
    res_out = _solve_with_gems(rhs, factor, upper=upper)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    _assert_backward_error(A, res_out, rhs.expand_as(res_out), dtype)


_REAL_DTYPES = [torch.float32] + ([torch.float64] if SUPPORT_FP64 else [])
_COMPLEX_DTYPES = (
    []
    if IS_ASCEND
    else [torch.complex64] + ([torch.complex128] if SUPPORT_FP64 else [])
)
if IS_KUNLUNXIN:
    _COMPLEX_DTYPES = []


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_BASIC_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("contiguous_factor", [False, True])
def test_cholesky_solve(shape, dtype, contiguous_factor):
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    if contiguous_factor:
        L = L.contiguous()
    ref_out = _reference_cholesky_solve(rhs, L, upper=False)
    res_out = _solve_with_gems(rhs, L, upper=False)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_LARGE_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_larger_shapes(shape, dtype):
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    ref_out = _reference_cholesky_solve(rhs, L, upper=False)
    res_out = _solve_with_gems(rhs, L, upper=False)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_RHS_BOUNDARY_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_rhs_boundaries(shape, dtype):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    _assert_cholesky_solve_matches(A, L, rhs, dtype, upper=False)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_UPPER_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_upper(shape, dtype):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    U = L.mH.contiguous()
    ref_out = _reference_cholesky_solve(rhs, U, upper=True)
    res_out = _solve_with_gems(rhs, U, upper=True)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    _assert_backward_error(A, res_out, rhs, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_transpose_contiguous_factor(upper):
    dtype = torch.float32
    A, L, rhs = _make_cholesky_solve_inputs((64, 16), dtype)
    factor_c = L.mT.contiguous() if upper else L.contiguous()
    factor = factor_c.mT.contiguous().mT

    assert not factor.is_contiguous()
    assert factor.mT.is_contiguous()
    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_BLOCKED_SINGLE_RHS_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_blocked_single_rhs(shape, dtype, upper):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="GPU small-gather dispatch")
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_SMALL_GATHER_SINGLE_RHS_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_small_gather_single_rhs(shape, dtype, upper):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(not IS_ASCEND, reason="Ascend-specific small-N layout path")
@pytest.mark.parametrize("batch_size", [64, 256])
def test_cholesky_solve_ascend_batched_small_lower_single_rhs(batch_size):
    dtype = torch.float32
    A, factor, rhs = _make_cholesky_solve_inputs((batch_size, 16, 1), dtype)
    # Explicitly create a non-contiguous lower-factor view. The layout returned
    # by torch.linalg.cholesky is backend and version dependent.
    factor = factor.mT.contiguous().mT

    assert not factor.is_contiguous()
    assert factor.mT.is_contiguous()
    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=False)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(not IS_ASCEND, reason="Ascend-specific blocked single-RHS path")
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_ascend_blocked_single_rhs_conditioned(upper):
    dtype = torch.float32
    A, L, rhs = _make_conditioned_inputs((128, 1), dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(not SUPPORT_FP64, reason="fp64 not supported on this backend")
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_FP64_BLOCKED_SHAPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_fp64_blocked(shape, upper):
    dtype = torch.float64
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_FP32_BLOCKED_UPPER_SHAPES)
def test_cholesky_solve_fp32_blocked_upper(shape):
    dtype = torch.float32
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous()

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=True)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_FP32_BLOCKED_LOWER_SHAPES)
@pytest.mark.parametrize("contiguous_factor", [False, True])
def test_cholesky_solve_fp32_blocked_lower(shape, contiguous_factor):
    dtype = torch.float32
    A, factor, rhs = _make_cholesky_solve_inputs(shape, dtype)
    if contiguous_factor:
        factor = factor.contiguous()

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=False)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_BATCH_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("contiguous_factor", [False, True])
def test_cholesky_solve_batch(shape, dtype, contiguous_factor):
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    if contiguous_factor:
        L = L.contiguous()
    ref_out = _reference_cholesky_solve(rhs, L, upper=False)
    res_out = _solve_with_gems(rhs, L, upper=False)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shapes", CHOLESKY_SOLVE_BROADCAST_SHAPES)
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_broadcast_batch(shapes, dtype, upper):
    A_shape, rhs_shape = shapes
    _, L, rhs = _make_cholesky_solve_broadcast_inputs(A_shape, rhs_shape, dtype, upper)

    ref_out = _reference_cholesky_solve(rhs, L, upper=upper)
    res_out = _solve_with_gems(rhs, L, upper=upper)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    assert res_out.shape == ref_out.shape


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_noncontiguous_inputs(dtype):
    _, L, rhs = _make_cholesky_solve_inputs((16, 4), dtype)
    L_nc = _make_noncontiguous_last_dim(L)
    rhs_nc = _make_noncontiguous_last_dim(rhs)

    assert not L_nc.is_contiguous()
    assert not rhs_nc.is_contiguous()

    ref_out = _reference_cholesky_solve(rhs_nc, L_nc, upper=False)
    res_out = _solve_with_gems(rhs_nc, L_nc, upper=False)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_scaled_inputs(dtype):
    for matrix_scale, rhs_scale in [(1e-3, 1e3), (1e3, 1e-3)]:
        A, L, rhs = _make_cholesky_solve_inputs(
            (16, 4), dtype, matrix_scale=matrix_scale, rhs_scale=rhs_scale
        )
        ref_out = _reference_cholesky_solve(rhs, L, upper=False)
        res_out = _solve_with_gems(rhs, L, upper=False)

        _assert_cholesky_solve_close(res_out, ref_out, dtype)
        _assert_backward_error(A, res_out, rhs, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_conditioned_matrix(dtype):
    A, L, rhs = _make_conditioned_inputs((16, 4), dtype)
    ref_out = _reference_cholesky_solve(rhs, L, upper=False)
    res_out = _solve_with_gems(rhs, L, upper=False)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    _assert_backward_error(A, res_out, rhs, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_accuracy(dtype):
    A, L, rhs = _make_cholesky_solve_inputs((4, 2), dtype)
    X = _solve_with_gems(rhs, L, upper=False)

    _assert_backward_error(A, X, rhs, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.parametrize("shape", [(4, 2), (2, 4, 1)])
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_direct(shape, dtype, upper):
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    ref_out = _reference_cholesky_solve(rhs, factor, upper=upper)
    res_out = _solve_with_gems(rhs, factor, upper=upper)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_COMPLEX_SHAPES)
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex(shape, dtype, upper):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex_noncontiguous(dtype, upper):
    if VENDOR_NAME == "enflame" and dtype == torch.complex64 and upper:
        pytest.skip(
            "native complex64 cholesky factor does not match A for the "
            "non-contiguous upper case on this device"
        )
    A, L, rhs = _make_cholesky_solve_inputs((2, 16, 5), dtype)
    factor = L.mH.contiguous() if upper else L
    factor = _make_noncontiguous_last_dim(factor)
    rhs = _make_noncontiguous_last_dim(rhs)

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex_broadcast(dtype, upper):
    A_shape = (2, 1, 4, 4)
    rhs_shape = (3, 4, 2)
    _, factor, rhs = _make_cholesky_solve_broadcast_inputs(
        A_shape, rhs_shape, dtype, upper
    )

    ref_out = _reference_cholesky_solve(rhs, factor, upper=upper)
    res_out = _solve_with_gems(rhs, factor, upper=upper)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    assert res_out.shape == ref_out.shape


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex_small_gather_conditioned(dtype, upper):
    A, L, rhs = _make_conditioned_inputs((16, 5), dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("shape", CHOLESKY_SOLVE_COMPLEX_BLOCKED_SHAPES)
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex_blocked(shape, dtype, upper):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_complex_blocked_conditioned(dtype, upper):
    A, L, rhs = _make_conditioned_inputs((64, 4), dtype)
    factor = L.mH.contiguous() if upper else L

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=upper)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("shape", [(16, 5), (64, 4), (128, 1), (256, 16)])
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
def test_cholesky_solve_complex_lazy_conjugate_upper(shape, dtype):
    A, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH
    assert factor.is_conj()

    _assert_cholesky_solve_matches(A, factor, rhs, dtype, upper=True)


@pytest.mark.cholesky_solve
@pytest.mark.skipif(IS_ASCEND, reason="complex not supported on Ascend")
@pytest.mark.skipif(IS_KUNLUNXIN, reason="complex not supported on kunlunxin")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
def test_cholesky_solve_complex_lazy_conjugate_with_all_gems(dtype):
    A, L, rhs = _make_cholesky_solve_inputs((64, 4), dtype)
    factor = L.mH
    assert factor.is_conj()

    ref_out = _reference_cholesky_solve(rhs, factor, upper=True)
    res_out = flag_gems.cholesky_solve(rhs, factor, upper=True)

    _assert_cholesky_solve_close(res_out, ref_out, dtype)
    _assert_backward_error(A, res_out, rhs, dtype)


@pytest.mark.cholesky_solve_out
@pytest.mark.parametrize("dtype", _REAL_DTYPES + _COMPLEX_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_out(dtype, upper):
    _, L, rhs = _make_cholesky_solve_inputs((2, 16, 4), dtype)
    factor = L.mH if upper else L
    ref_out = _reference_cholesky_solve(rhs, factor, upper=upper)
    out = torch.empty(ref_out.shape, dtype=ref_out.dtype, device=flag_gems.device)
    original_data_ptr = out.data_ptr()

    res_out = _solve_out_with_gems(rhs, factor, out, upper=upper)

    assert res_out is out
    assert out.data_ptr() == original_data_ptr
    assert out.shape == ref_out.shape
    assert out.dtype == ref_out.dtype
    _assert_cholesky_solve_close(out, ref_out, dtype)


@pytest.mark.cholesky_solve_out
def test_cholesky_solve_out_resizes_for_broadcast_result():
    dtype = torch.float32
    _, factor, rhs = _make_cholesky_solve_broadcast_inputs(
        (2, 1, 4, 4), (3, 4, 2), dtype
    )
    ref_out = _reference_cholesky_solve(rhs, factor)

    empty_out = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_out = _solve_out_with_gems(rhs, factor, empty_out)
    assert res_out is empty_out
    assert empty_out.shape == ref_out.shape
    _assert_cholesky_solve_close(empty_out, ref_out, dtype)

    nonempty_out = torch.empty(1, dtype=dtype, device=flag_gems.device)
    with pytest.warns(
        UserWarning, match="An output with one or more elements was resized"
    ):
        res_out = _solve_out_with_gems(rhs, factor, nonempty_out)
    assert res_out is nonempty_out
    assert nonempty_out.shape == ref_out.shape
    _assert_cholesky_solve_close(nonempty_out, ref_out, dtype)


@pytest.mark.cholesky_solve_out
def test_cholesky_solve_out_noncontiguous_and_alias():
    dtype = torch.float32
    _, factor, rhs = _make_cholesky_solve_inputs((2, 16, 4), dtype)
    ref_out = _reference_cholesky_solve(rhs, factor)

    holder = torch.empty(
        *ref_out.shape[:-1],
        ref_out.shape[-1] * 2,
        dtype=dtype,
        device=flag_gems.device,
    )
    out = holder[..., ::2]
    assert not out.is_contiguous()
    res_out = _solve_out_with_gems(rhs, factor, out)
    assert res_out is out
    _assert_cholesky_solve_close(out, ref_out, dtype)

    rhs_alias = rhs.clone()
    res_out = _solve_out_with_gems(rhs_alias, factor, rhs_alias)
    assert res_out is rhs_alias
    _assert_cholesky_solve_close(rhs_alias, ref_out, dtype)


@pytest.mark.cholesky_solve_out
@pytest.mark.skipif(
    not SUPPORT_FP64, reason="fp64 output not supported on this backend"
)
def test_cholesky_solve_out_safe_dtype_cast():
    _, factor, rhs = _make_cholesky_solve_inputs((16, 4), torch.float32)
    ref_out = _reference_cholesky_solve(rhs, factor).to(torch.float64)
    out = torch.empty(rhs.shape, dtype=torch.float64, device=flag_gems.device)

    res_out = _solve_out_with_gems(rhs, factor, out)

    assert res_out is out
    assert out.dtype == torch.float64
    _assert_cholesky_solve_close(out, ref_out, torch.float64)


@pytest.mark.cholesky_solve_out
def test_cholesky_solve_out_rejects_incompatible_dtype():
    _, factor, rhs = _make_cholesky_solve_inputs((16, 4), torch.float32)
    out = torch.empty(rhs.shape, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="safely castable"):
        _solve_out_with_gems(rhs, factor, out)


@pytest.mark.cholesky_solve_out
def test_cholesky_solve_out_rejects_different_device():
    _, factor, rhs = _make_cholesky_solve_inputs((16, 4), torch.float32)
    out = torch.empty(rhs.shape, dtype=rhs.dtype, device="cpu")

    with pytest.raises(RuntimeError, match="same device"):
        _solve_out_with_gems(rhs, factor, out)


@pytest.mark.cholesky_solve
def test_cholesky_solve_empty_input():
    B = torch.empty(0, 0, dtype=torch.float32, device=flag_gems.device)
    L = torch.empty(0, 0, dtype=torch.float32, device=flag_gems.device)

    assert _solve_with_gems(B, L) is B


@pytest.mark.cholesky_solve
def test_cholesky_solve_invalid_inputs():
    B = torch.randn(2, 1, dtype=torch.float32, device=flag_gems.device)
    L = torch.randn(2, 3, dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(ValueError, match="square matrix"):
        _solve_with_gems(B, L)

    B_bad_n = torch.randn(3, 1, dtype=torch.float32, device=flag_gems.device)
    L_square = torch.eye(2, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(ValueError, match="second-to-last dimension"):
        _solve_with_gems(B_bad_n, L_square)

    B_bad_batch = torch.randn(3, 2, 1, dtype=torch.float32, device=flag_gems.device)
    L_bad_batch = torch.eye(2, dtype=torch.float32, device=flag_gems.device).expand(
        2, 2, 2
    )
    with pytest.raises(ValueError, match="not broadcastable"):
        _solve_with_gems(B_bad_batch, L_bad_batch)

    B_bad_dtype = torch.randn(2, 1, dtype=torch.float16, device=flag_gems.device)
    with pytest.raises(AssertionError, match="same dtype"):
        _solve_with_gems(B_bad_dtype, L_square)


@contextmanager
def _registered_cholesky_solve():
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["cholesky_solve"])
        yield
    finally:
        lib._destroy()


def _uses_solve_function():
    return getattr(flag_gems.cholesky_solve, "attaches_autograd", False)


def _solve_with_autograd(rhs, factor, upper=False):
    if _uses_solve_function():
        return _solve_with_gems(rhs, factor, upper=upper)
    # A forward-only backend gets its autograd node from the dispatcher.
    with _registered_cholesky_solve():
        return torch.cholesky_solve(rhs, factor, upper=upper)


def _assert_solve_grad_fn(out, ref):
    if _uses_solve_function():
        assert type(out.grad_fn).__name__.startswith("CholeskySolveFunction")
    else:
        assert type(out.grad_fn) is type(ref.grad_fn)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("shape", [(4, 4, 3), (2, 8, 8, 5), (6, 1)])
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_backward(shape, dtype, upper):
    # The VJP solves with the transposed factor, so the reference is ATen's
    # autograd over the forward rather than a hand-written formula.
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    ref_L = utils.to_reference(L.detach()).requires_grad_()
    ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(True)

    ref_out = _reference_cholesky_solve(ref_rhs, ref_L, upper=upper)
    # The upstream gradient is created on the *device* and handed to both
    # sides: the kernel needs a device pointer, while the reference can take a
    # device tensor even under --ref cpu (only ``ref_out`` lives on the CPU
    # then, so the grad must be transferred explicitly).
    out_grad = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    (ref_rhs_grad,) = torch.autograd.grad(ref_out, ref_rhs, out_grad.to(ref_out.device))

    res_rhs_grad = flag_gems.cholesky_solve_backward(out_grad.detach(), rhs, L, upper)

    utils.gems_assert_close(res_rhs_grad, ref_rhs_grad, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("shape", [(4, 4, 3), (2, 8, 8, 5), (6, 1)])
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("grad_rhs", [False, True])
@pytest.mark.parametrize("grad_factor", [False, True])
def test_cholesky_solve_function_autograd(shape, dtype, upper, grad_rhs, grad_factor):
    # Exercise the two partials independently, including a factor-only request.
    if not (grad_rhs or grad_factor):
        pytest.skip("at least one input must require grad")
    _, L, rhs = _make_cholesky_solve_inputs(shape, dtype)
    factor = L.mH.contiguous() if upper else L

    ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(grad_rhs)
    ref_factor = utils.to_reference(factor.detach()).requires_grad_(grad_factor)
    ref_out = _reference_cholesky_solve(ref_rhs, ref_factor, upper=upper)
    out_grad = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_inputs = tuple(
        inp for inp, want in ((ref_rhs, grad_rhs), (ref_factor, grad_factor)) if want
    )
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, out_grad.to(ref_out.device))

    res_rhs = rhs.detach().requires_grad_(grad_rhs)
    res_factor = factor.detach().requires_grad_(grad_factor)
    res_out = _solve_with_autograd(res_rhs, res_factor, upper=upper)
    _assert_solve_grad_fn(res_out, ref_out)
    res_inputs = tuple(
        inp for inp, want in ((res_rhs, grad_rhs), (res_factor, grad_factor)) if want
    )
    res_grads = torch.autograd.grad(res_out, res_inputs, out_grad)

    for res_grad, ref_grad in zip(res_grads, ref_grads):
        utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_backward_empty_rhs_zeroes_factor_grad(dtype, upper):
    """A zero-column right-hand side still needs a real (zero) factor grad.

    With ``k == 0`` no matrix work runs, but the factor gradient has the full
    ``(n, n)`` shape and must be exactly zero. The factor helper used to return
    ``torch.empty_like(factor)`` there, exposing uninitialised memory; a fresh
    page reads as zero, so only a poisoned allocator reveals it. ATen's own
    ``cholesky_solve`` returns an exact zero matrix for the same input.
    """
    n = 3
    factor = _make_cholesky_solve_inputs((n, n, 1), dtype)[1]
    rhs = torch.empty((n, 0), dtype=dtype, device=flag_gems.device)

    original_empty_like = torch.empty_like
    original_empty = torch.empty

    def poisoned(tensor):
        if tensor.is_floating_point():
            tensor.fill_(float("nan"))
        return tensor

    def poisoned_empty_like(*args, **kwargs):
        return poisoned(original_empty_like(*args, **kwargs))

    def poisoned_empty(*args, **kwargs):
        return poisoned(original_empty(*args, **kwargs))

    ref_rhs = utils.to_reference(rhs).requires_grad_(True)
    ref_factor = utils.to_reference(factor).requires_grad_(True)
    ref_out = _reference_cholesky_solve(ref_rhs, ref_factor, upper=upper)
    _, ref_factor_grad = torch.autograd.grad(
        ref_out,
        (ref_rhs, ref_factor),
        torch.ones(ref_out.shape, dtype=dtype, device=ref_out.device),
    )

    torch.empty_like = poisoned_empty_like
    torch.empty = poisoned_empty
    try:
        res_rhs = rhs.detach().requires_grad_(True)
        res_factor = factor.detach().requires_grad_(True)
        res_out = _solve_with_autograd(res_rhs, res_factor, upper=upper)
        (res_factor_grad,) = torch.autograd.grad(
            res_out,
            (res_factor,),
            torch.ones_like(res_out),
        )
    finally:
        torch.empty_like = original_empty_like
        torch.empty = original_empty

    assert res_factor_grad.shape == factor.shape
    assert res_factor_grad.dtype == dtype
    assert torch.isfinite(res_factor_grad).all(), "grad_factor left uninitialised"
    assert (res_factor_grad == 0).all()
    utils.gems_assert_close(res_factor_grad, ref_factor_grad.cpu(), dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_function_factor_grad_shares_batch(dtype):
    # A factor with its own leading batch dims broadcasts against a wider
    # right-hand side; autograd must reduce the oversized factor grad back.
    A_shape, rhs_shape = ((2, 1, 4, 4), (2, 3, 4, 5))
    _, factor, rhs = _make_cholesky_solve_broadcast_inputs(A_shape, rhs_shape, dtype)

    ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(True)
    ref_factor = utils.to_reference(factor.detach()).requires_grad_(True)
    ref_out = _reference_cholesky_solve(ref_rhs, ref_factor)
    out_grad = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_rhs_grad, ref_factor_grad = torch.autograd.grad(
        ref_out, (ref_rhs, ref_factor), out_grad.to(ref_out.device)
    )

    res_rhs = rhs.detach().requires_grad_(True)
    res_factor = factor.detach().requires_grad_(True)
    res_out = _solve_with_autograd(res_rhs, res_factor)
    res_rhs_grad, res_factor_grad = torch.autograd.grad(
        res_out, (res_rhs, res_factor), out_grad
    )

    assert res_factor_grad.shape == ref_factor_grad.shape
    utils.gems_assert_close(res_rhs_grad, ref_rhs_grad, dtype)
    utils.gems_assert_close(res_factor_grad, ref_factor_grad, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_backward_alternating_broadcast(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen autograd aborts in sum_to_size for "
            "alternating 5-D broadcast dims; covered under --ref cpu"
        )
    # Alternating broadcast dims (neither operand is contiguous across them)
    # leave more than four stride groups for the four-index kernel. The kernel
    # must still match the ATen gradient instead of rejecting the shape.
    n = 4
    base = torch.randn(n, n, dtype=dtype, device=flag_gems.device)
    A = base @ base.mH + torch.eye(n, dtype=dtype, device=flag_gems.device)
    factor = torch.linalg.cholesky(A)
    rhs = torch.randn(n, 2, dtype=dtype, device=flag_gems.device)
    factor = factor.expand(1, 3, 1, 3, 1, n, n).contiguous()
    rhs = rhs.expand(2, 1, 2, 1, 2, n, 2).contiguous()
    out_grad = torch.randn(2, 3, 2, 3, 2, n, 2, dtype=dtype, device=flag_gems.device)

    # The reference gradient runs the native CholeskySolveBackward0, whose
    # internal matmul rejects more than 6 dimensions on the NPU ("The self
    # tensor cannot be larger than 6 dimensions").  Compute that reference on
    # the CPU for this shape; the device side runs this backend's own autograd
    # node, which is what the comparison below is checking.
    ref_on_cpu = flag_gems.vendor_name == "ascend" and not utils.TO_CPU
    if ref_on_cpu:
        ref_rhs = rhs.detach().cpu().requires_grad_(True)
        ref_factor = factor.detach().cpu().requires_grad_(True)
        ref_grad = out_grad.cpu()
    else:
        ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(True)
        ref_factor = utils.to_reference(factor.detach()).requires_grad_(True)
        ref_grad = out_grad
    ref_out = _reference_cholesky_solve(ref_rhs, ref_factor, upper=False)
    ref_rhs_grad, ref_factor_grad = torch.autograd.grad(
        ref_out, (ref_rhs, ref_factor), ref_grad.to(ref_out.device)
    )

    res_rhs = rhs.detach().requires_grad_(True)
    res_factor = factor.detach().requires_grad_(True)
    res_out = _solve_with_autograd(res_rhs, res_factor, upper=False)
    res_rhs_grad, res_factor_grad = torch.autograd.grad(
        res_out, (res_rhs, res_factor), out_grad
    )

    utils.gems_assert_close(res_rhs_grad, ref_rhs_grad, dtype)
    utils.gems_assert_close(res_factor_grad, ref_factor_grad, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_solve_dispatcher_autograd(dtype, upper):
    """Check the registered implementation's autograd node and both gradients."""
    if utils.TO_CPU:
        pytest.skip("only_enable registers CUDA kernels; nothing to dispatch on CPU")

    _, L, rhs = _make_cholesky_solve_inputs((4, 4, 3), dtype)
    factor = L.mH.contiguous() if upper else L

    ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(True)
    ref_factor = utils.to_reference(factor.detach()).requires_grad_(True)
    ref_out = _reference_cholesky_solve(ref_rhs, ref_factor, upper=upper)
    out_grad = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_rhs_grad, ref_factor_grad = torch.autograd.grad(
        ref_out, (ref_rhs, ref_factor), out_grad.to(ref_out.device)
    )

    res_rhs = rhs.detach().requires_grad_(True)
    res_factor = factor.detach().requires_grad_(True)
    with _registered_cholesky_solve():
        res_out = torch.cholesky_solve(res_rhs, res_factor, upper=upper)
        _assert_solve_grad_fn(res_out, ref_out)
        res_rhs_grad, res_factor_grad = torch.autograd.grad(
            res_out, (res_rhs, res_factor), out_grad
        )

    utils.gems_assert_close(res_rhs_grad, ref_rhs_grad, dtype)
    utils.gems_assert_close(res_factor_grad, ref_factor_grad, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("grad_factor", [False, True])
def test_cholesky_solve_forward_only_override_keeps_autograd(monkeypatch, grad_factor):
    # A forward-only kernel returns a fresh tensor without an autograd node.
    # For the identity factor its solution is just a copy of the RHS.
    called = False

    def cholesky_solve(B, L, upper=False):
        nonlocal called
        called = True
        return B.detach().clone()

    rhs = torch.tensor([[2.0], [3.0]], device=flag_gems.device, requires_grad=True)
    factor = torch.eye(2, device=rhs.device, requires_grad=grad_factor)
    inputs = (rhs, factor) if grad_factor else (rhs,)

    ref_rhs = utils.to_reference(rhs.detach()).requires_grad_(True)
    ref_factor = utils.to_reference(factor.detach()).requires_grad_(grad_factor)
    ref_inputs = (ref_rhs, ref_factor) if grad_factor else (ref_rhs,)
    ref = _reference_cholesky_solve(ref_rhs, ref_factor)
    ref_grads = torch.autograd.grad(ref.sum(), ref_inputs)

    monkeypatch.setattr(flag_gems, "cholesky_solve", cholesky_solve)
    with _registered_cholesky_solve():
        out = torch.cholesky_solve(rhs, factor)
        assert called
        assert type(out.grad_fn) is type(ref.grad_fn)
        grads = torch.autograd.grad(out.sum(), inputs)

    for grad, ref_grad in zip(grads, ref_grads):
        utils.gems_assert_close(grad, ref_grad, rhs.dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.skipif(not _COMPLEX_DTYPES, reason="no complex support on this backend")
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
def test_cholesky_solve_complex_backward_rejected(dtype):
    """The generic backward rejects complex inputs to avoid a wrong factor gradient.

    The backward kernels are real-only and no FlagGems matmul accepts complex
    pointers, so the factor partial has no implementation to call. ATen cannot
    cover it either: its node runs ``_cholesky_solve_helper``, whose FlagGems
    override only handles float32/float64. A differentiable complex call must
    therefore fail loudly; the forward-only path keeps working.
    """
    _, L, rhs = _make_cholesky_solve_inputs((4, 3), dtype)
    rhs = rhs.detach().requires_grad_(True)

    if _uses_solve_function():
        with _registered_cholesky_solve():
            with pytest.raises(NotImplementedError, match="complex"):
                torch.cholesky_solve(rhs, L, upper=False)

    # Without a gradient the complex forward still runs on the Triton kernel.
    res = flag_gems.cholesky_solve(rhs.detach(), L, upper=False)
    ref = _reference_cholesky_solve(rhs.detach(), L, upper=False)
    _assert_cholesky_solve_close(res, ref, dtype)


@pytest.mark.cholesky_solve_backward
@pytest.mark.parametrize("dtype", _REAL_DTYPES)
def test_cholesky_solve_backward_invalid_grad_shape(dtype):
    # A grad whose row count disagrees with the factor would index past the end
    # of the factor in the kernel, so it must be rejected up front.
    _, L, _ = _make_cholesky_solve_inputs((4, 3), dtype)
    bad_grad = torch.randn(2, 5, 1, dtype=dtype, device=flag_gems.device)

    with pytest.raises(ValueError, match="factor order"):
        flag_gems.cholesky_solve_backward(bad_grad, L, upper=False)
