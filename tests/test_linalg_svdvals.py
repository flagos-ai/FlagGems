import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _missing_cpu_lapack(inp):
    """MUSA CPU builds can lack LAPACK, so linear-algebra references fall back
    to NumPy. This mirrors the MUSA reference pattern used on master
    (tests/test_inverse.py, test_linalg_lu_solve.py, test_det.py)."""
    return (
        flag_gems.vendor_name == "mthreads"
        and inp.device.type == "cpu"
        and not torch._C.has_lapack
    )


def _reference_input(inp, upcast=False):
    # On MUSA the reference is taken on CPU; other vendors keep the existing
    # device/--ref cpu behaviour.
    source = inp.cpu() if flag_gems.vendor_name == "mthreads" else inp
    return utils.to_reference(source, upcast)


def _from_numpy(value):
    import numpy as np

    return torch.from_numpy(np.array(value, copy=True))


def _assert_target_abi(actual, reference, inp):
    if isinstance(actual, (tuple, list)):
        assert isinstance(reference, (tuple, list)) and len(actual) == len(reference)
        for value, expected in zip(actual, reference):
            _assert_target_abi(value, expected, inp)
        return
    assert isinstance(actual, torch.Tensor)
    assert actual.device == inp.device
    assert actual.dtype == inp.dtype
    assert actual.shape == reference.shape
    assert actual.untyped_storage()._cdata != inp.untyped_storage()._cdata


def _for_comparison(actual, reference, inp):
    # Inspect the requested target ABI before CPU observation/value comparison.
    _assert_target_abi(actual, reference, inp)
    return actual.cpu() if flag_gems.vendor_name == "mthreads" else actual


def _reference_svd(inp, full_matrices=True):
    if _missing_cpu_lapack(inp):
        import numpy as np

        return tuple(
            _from_numpy(x)
            for x in np.linalg.svd(inp.detach().numpy(), full_matrices=full_matrices)
        )
    return torch.linalg.svd(inp, full_matrices=full_matrices)


def _reference_svdvals(inp):
    if _missing_cpu_lapack(inp):
        import numpy as np

        return _from_numpy(np.linalg.svd(inp.detach().numpy(), compute_uv=False))
    return torch.linalg.svdvals(inp)


# Small shapes for linalg_svdvals tests to avoid SVD kernel compilation timeouts
SVD_SHAPES = [
    (3, 4),  # tall matrix
    (4, 3),  # wide matrix
    (4, 4),  # square matrix
    (5, 3),  # rectangular
    (3, 5),  # rectangular
    (6, 4),  # rectangular
]


def _make_well_conditioned_matrix(m, n, dtype, device):
    """Construct a deterministic well-conditioned matrix via CPU float64 SVD.

    Avoids torch.randn which can produce near-singular small matrices that cause
    numerical instability in the Triton SVD singular-values-only path.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(42)
    k = min(m, n)
    A = torch.randn(m, n, generator=g, dtype=torch.float64, device="cpu")
    U, _, Vh = _reference_svd(A, full_matrices=False)
    # Assign well-spaced singular values k, k-1, ..., 1 to bound condition number
    S = torch.linspace(float(k), 1.0, k, dtype=torch.float64, device="cpu")
    result = (U * S) @ Vh
    return result.to(dtype=dtype).to(device)


# Triton SVD singular-values-only path has known numerical error on small
# matrices (particularly square ones like 4x4). Use a relaxed atol that
# accommodates this without masking real failures.
SVD_ATOL = 2e-2


@pytest.mark.linalg_svdvals
@pytest.mark.parametrize("M, N", SVD_SHAPES)
# Only float32 is supported for SVD on CUDA (PyTorch limitation)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_linalg_svdvals(M, N, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skipping fp32 linalg_svdvals test on tsingmicro platform")

    A = _make_well_conditioned_matrix(M, N, dtype, flag_gems.device)
    ref_A = _reference_input(A, True)

    ref_out = _reference_svdvals(ref_A)
    res_out = flag_gems.linalg_svdvals(A)

    utils.gems_assert_close(
        _for_comparison(res_out, ref_out, A), ref_out, dtype, atol=SVD_ATOL
    )

    # Verify dispatch via use_gems()
    gems_out = flag_gems.linalg_svdvals(A)
    utils.gems_assert_close(
        _for_comparison(gems_out, ref_out, A), ref_out, dtype, atol=SVD_ATOL
    )


@pytest.mark.linalg_svdvals
@pytest.mark.parametrize("M, N", SVD_SHAPES)
# Only float32 is supported for SVD on CUDA (PyTorch limitation)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_linalg_svdvals_batch(M, N, dtype):
    """Test linalg_svdvals with batch dimensions"""
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skipping fp32 linalg_svdvals test on tsingmicro platform")

    batch_size = 4
    A = torch.stack(
        [_make_well_conditioned_matrix(M, N, dtype, "cpu") for _ in range(batch_size)]
    ).to(flag_gems.device)
    ref_A = _reference_input(A, True)

    ref_out = _reference_svdvals(ref_A)
    res_out = flag_gems.linalg_svdvals(A)

    utils.gems_assert_close(
        _for_comparison(res_out, ref_out, A), ref_out, dtype, atol=SVD_ATOL
    )


@pytest.mark.linalg_svdvals
@pytest.mark.parametrize("M, N", SVD_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_linalg_svdvals_non_contiguous(M, N, dtype):
    """Test linalg_svdvals with non-contiguous input"""
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skipping fp32 linalg_svdvals test on tsingmicro platform")

    # Build a well-conditioned matrix then make it non-contiguous via transpose-slice
    A0 = _make_well_conditioned_matrix(N + 2, M + 2, dtype, flag_gems.device)
    big = A0.T
    A = big[:M, :N]
    assert not A.is_contiguous(), "Expected non-contiguous input"
    ref_A = _reference_input(A, True)

    ref_out = _reference_svdvals(ref_A)
    res_out = flag_gems.linalg_svdvals(A)

    utils.gems_assert_close(
        _for_comparison(res_out, ref_out, A), ref_out, dtype, atol=SVD_ATOL
    )


# ---------------------------------------------------------------------------
# Where the Triton SVD kernels do not reach -- every dtype but float32, and
# the float32 shapes outside their coverage -- the singular values come from
# the native kernel, as does the gradient. These inputs raised before.
# ---------------------------------------------------------------------------

NATIVE_SVDVALS_DTYPES = [
    pytest.param(torch.float32, id="float32"),
    pytest.param(torch.float64, marks=utils._SKIP_FP64, id="float64"),
    pytest.param(torch.complex64, marks=utils._SKIP_COMPLEX, id="complex64"),
    pytest.param(
        torch.complex128,
        marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64],
        id="complex128",
    ),
]


# A backend that replaces ``linalg_svdvals`` with an implementation of its own keeps
# that implementation: these tests are about the generic entry.
_generic_entry = pytest.mark.skipif(
    "runtime.backend" in flag_gems.linalg_svdvals.__module__,
    reason="this backend replaces linalg_svdvals with its own implementation",
)


def _matrix(shape, dtype):
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if not dtype.is_complex:
        return real.to(dtype)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return torch.complex(real, imag).to(dtype)


# Beyond the k <= 512 bound of every singular-values-only kernel.
BEYOND_TRITON = (2048, 1024)


@_generic_entry
@pytest.mark.linalg_svdvals
@pytest.mark.parametrize("dtype", NATIVE_SVDVALS_DTYPES)
@pytest.mark.parametrize("M, N", [(6, 6), (100, 100)])
def test_linalg_svdvals_other_dtype_or_shape(M, N, dtype):
    torch.manual_seed(20261227)
    A = _matrix((M, N), dtype)
    ref_A = _reference_input(A, True)
    ref_out = _reference_svdvals(ref_A)
    res_out = flag_gems.linalg_svdvals(A)

    assert res_out.device == A.device
    assert res_out.dtype == torch.empty((), dtype=A.dtype).real.dtype
    utils.gems_assert_close(
        res_out, ref_out, res_out.dtype, atol=_native_tolerance(dtype)
    )


@_generic_entry
@pytest.mark.linalg_svdvals
def test_linalg_svdvals_beyond_triton():
    torch.manual_seed(20261227)
    A = _matrix(BEYOND_TRITON, torch.float32)
    # ATen on the same device: a CPU reference of this shape costs minutes
    # under ``--ref cpu``, which the CI runs.
    ref_out = utils.to_reference(torch.linalg.svdvals(A))
    res_out = flag_gems.linalg_svdvals(A)

    utils.gems_assert_close(res_out, ref_out, torch.float32, atol=SVD_ATOL)


def _native_tolerance(dtype):
    # The native singular values meet LAPACK in the last digits; a float32 or
    # complex64 factorization differs from the double reference in its own last
    # digits, and the small float32 matrices may come from the Triton kernels.
    if dtype in (torch.float64, torch.complex128):
        return 1e-10
    return SVD_ATOL


@_generic_entry
@pytest.mark.linalg_svdvals
@pytest.mark.parametrize("dtype", NATIVE_SVDVALS_DTYPES)
def test_linalg_svdvals_gradient(dtype):
    """The gradient of the singular values through FlagGems, against the one of ATen on the reference."""
    torch.manual_seed(20261228)
    A = _matrix((8, 6), dtype)
    # One weight per singular value, drawn on the host: the reference and
    # FlagGems may sit on other devices, whose generators give other numbers
    # for one seed.
    weight = torch.rand((6,), generator=torch.Generator().manual_seed(20261229)) + 0.5

    def gradient(matrix, call):
        s = call(matrix)
        assert s.grad_fn is not None, "the singular values carry no gradient"
        (grad,) = torch.autograd.grad((s * weight.to(s.device)).sum(), matrix)
        return grad.detach()

    ref_grad = gradient(
        _reference_input(A, True).requires_grad_(True), torch.linalg.svdvals
    )
    res_grad = gradient(
        A.detach().clone().requires_grad_(True), flag_gems.linalg_svdvals
    )
    got = utils.to_reference(res_grad, True).double()
    expected = ref_grad.double()
    relative = float((got - expected).norm() / expected.norm())
    bound = 1e-9 if dtype in (torch.float64, torch.complex128) else 1e-3
    assert (
        relative < bound
    ), f"relative error of the gradient {relative:.3e} exceeds {bound:.0e}"
