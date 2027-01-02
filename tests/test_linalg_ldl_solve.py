import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

if flag_gems.vendor_name == "ascend":
    pytestmark = pytest.mark.xfail(
        raises=pytest.RaisesExc(match="PlanMemory Traverse IR Failed"),
        reason="Ascend cannot plan memory for the generic LDL solve kernel",
    )

# Test for linalg_ldl_solve
LDL_SOLVE_SHAPES = [
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128),
    (32, 7),
]


# CUDA ldl_factor_ex used to build LD supports float32/float64/complex64/complex128 here.
# KunlunXin checks native factorization support in _skip_unsupported_dtype.
LDL_SOLVE_COMPLEX_SUPPORTED = utils.complex_is_supported and utils.fp64_is_supported
LDL_SOLVE_DTYPES = [torch.float32]
if IS_KUNLUNXIN or utils.fp64_is_supported:
    LDL_SOLVE_DTYPES.append(torch.float64)
if IS_KUNLUNXIN or utils.complex_is_supported:
    LDL_SOLVE_DTYPES.append(torch.complex64)
if LDL_SOLVE_COMPLEX_SUPPORTED:
    LDL_SOLVE_DTYPES.append(torch.complex128)


def _skip_unsupported_dtype(dtype):
    if not IS_KUNLUNXIN:
        return
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("native LDL path does not provide float64 support on this device")
    if dtype == torch.complex64 and not LDL_SOLVE_COMPLEX_SUPPORTED:
        pytest.skip(
            "native LDL factorization path does not support complex64 on this device"
        )


def _make_ldl_inputs(batch_shape, n, k, dtype, device):
    A = torch.randn(*batch_shape, n, n, dtype=dtype, device=device)
    A = A @ A.mT + torch.eye(n, dtype=dtype, device=device) * n
    B = torch.randn(*batch_shape, n, k, dtype=dtype, device=device)
    return A, B


def _assert_ldl_close(res_out, ref_out, dtype):
    if dtype == torch.complex128:
        res_out = utils.to_cpu(res_out, ref_out)
        torch.testing.assert_close(res_out, ref_out, atol=1e-7, rtol=1e-7)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


def _reference_ldl_solve(LD, pivots, B):
    """Run the native ldl_solve reference, falling back to CPU when needed.

    MACA registers the dispatcher entry with a cuSOLVER stub that raises
    "Unknown cusolver error number" for cusolverDnXsytrs_bufferSize; the CPU
    ATen kernel computes the same reference.
    """
    try:
        return torch.linalg.ldl_solve(LD, pivots, B)
    except RuntimeError as error:
        if "cusolverDnXsytrs_bufferSize" not in str(error):
            raise
    return torch.linalg.ldl_solve(LD.cpu(), pivots.cpu(), B.cpu())


@pytest.mark.linalg_ldl_solve
@pytest.mark.parametrize("shape", LDL_SOLVE_SHAPES)
@pytest.mark.parametrize("dtype", LDL_SOLVE_DTYPES)
def test_linalg_ldl_solve(shape, dtype):
    _skip_unsupported_dtype(dtype)
    n, k = shape
    A, B = _make_ldl_inputs((), n, k, dtype, flag_gems.device)

    # Compute LDL factorization
    LD, pivots, info = torch.linalg.ldl_factor_ex(A)
    assert info.eq(0).all()

    ref_A = utils.to_reference(A, upcast=dtype in (torch.float32, torch.complex64))
    ref_B = utils.to_reference(B, upcast=dtype in (torch.float32, torch.complex64))
    ref_LD, ref_pivots, ref_info = torch.linalg.ldl_factor_ex(ref_A)
    assert ref_info.eq(0).all()

    ref_out = _reference_ldl_solve(ref_LD, ref_pivots, ref_B)
    res_out = flag_gems.linalg_ldl_solve(LD, pivots, B)

    _assert_ldl_close(res_out, ref_out, dtype)


@pytest.mark.linalg_ldl_solve
@pytest.mark.parametrize("shape", LDL_SOLVE_SHAPES)
@pytest.mark.parametrize("dtype", LDL_SOLVE_DTYPES)
def test_linalg_ldl_solve_batched(shape, dtype):
    _skip_unsupported_dtype(dtype)
    batch_size = 4
    n, k = shape
    A, B = _make_ldl_inputs((batch_size,), n, k, dtype, flag_gems.device)

    # Compute LDL factorization
    LD, pivots, info = torch.linalg.ldl_factor_ex(A)
    assert info.eq(0).all()

    ref_A = utils.to_reference(A, upcast=dtype in (torch.float32, torch.complex64))
    ref_B = utils.to_reference(B, upcast=dtype in (torch.float32, torch.complex64))
    ref_LD, ref_pivots, ref_info = torch.linalg.ldl_factor_ex(ref_A)
    assert ref_info.eq(0).all()

    ref_out = _reference_ldl_solve(ref_LD, ref_pivots, ref_B)
    res_out = flag_gems.linalg_ldl_solve(LD, pivots, B)

    _assert_ldl_close(res_out, ref_out, dtype)
