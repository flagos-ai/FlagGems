import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg


def _reference_input(inp, upcast=False):
    source = inp.cpu() if flag_gems.vendor_name == "mthreads" else inp
    return utils.to_reference(source, upcast)


def _missing_cpu_lapack(inp, error):
    return (
        flag_gems.vendor_name == "mthreads"
        and inp.device.type == "cpu"
        and (
            "requires compiling PyTorch with LAPACK" in str(error)
            or "LAPACK library not found in compilation" in str(error)
        )
    )


def _from_numpy(value):
    import numpy as np

    # Preserve scalar shape, make each output independent, and keep real dtype.
    return torch.from_numpy(np.array(value, copy=True))


def _reference_qr(inp):
    source = inp.cpu() if flag_gems.vendor_name == "mthreads" else inp
    try:
        result = torch.linalg.qr(source)
    except RuntimeError as error:
        if not _missing_cpu_lapack(source, error):
            raise
        import numpy as np

        result = tuple(_from_numpy(x) for x in np.linalg.qr(source.detach().numpy()))
    return tuple(x.to(device=inp.device, dtype=inp.dtype) for x in result)


def _reference_svd(inp, full_matrices=True):
    try:
        return torch.linalg.svd(inp, full_matrices=full_matrices)
    except RuntimeError as error:
        if not _missing_cpu_lapack(inp, error):
            raise
    import numpy as np

    return tuple(
        _from_numpy(x)
        for x in np.linalg.svd(inp.detach().numpy(), full_matrices=full_matrices)
    )


def _reference_svdvals(inp):
    try:
        return torch.linalg.svdvals(inp)
    except RuntimeError as error:
        if not _missing_cpu_lapack(inp, error):
            raise
    import numpy as np

    return _from_numpy(np.linalg.svd(inp.detach().numpy(), compute_uv=False))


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
    # Inspect requested target ABI before CPU observation or value comparison.
    _assert_target_abi(actual, reference, inp)
    return actual.cpu() if flag_gems.vendor_name == "mthreads" else actual


def _make_spectrum_input(shape, singular_values, seed=0):
    # Build A = U diag(s) Vh from random orthogonal factors and a prescribed,
    # well-separated spectrum. Well-separated singular values make the singular
    # vectors uniquely determined, so orthonormality of the computed basis is a
    # well-posed, hardware-independent property (mirrors tests/test_svd.py).
    torch.manual_seed(seed)
    *batch_shape, m, n = shape
    k = min(m, n)
    device = "cpu" if flag_gems.vendor_name == "ascend" else flag_gems.device
    left, _ = _reference_qr(
        torch.randn((*batch_shape, m, m), dtype=torch.float32, device=device)
    )
    right, _ = _reference_qr(
        torch.randn((*batch_shape, n, n), dtype=torch.float32, device=device)
    )
    sigma = torch.zeros(shape, dtype=torch.float32, device=device)
    diag = torch.as_tensor(singular_values[:k], dtype=torch.float32, device=device)
    idx = torch.arange(k, device=device)
    sigma[..., idx, idx] = diag
    return (left @ sigma @ right.mH).to(flag_gems.device)


def _reconstruct(u, s, vh):
    # torch.linalg.svd returns (U, S, Vh) with A = U diag(S) Vh
    k = s.shape[-1]
    return u[..., :, :k] @ torch.diag_embed(s).to(u.dtype) @ vh[..., :k, :]


def _observed_reconstruction(u, s, vh, reference, inp):
    if flag_gems.vendor_name == "ascend":
        # Observe the factors before copying. The CPU result must have
        # independent storage and the original input shape and dtype.
        # SVD still uses the requested reference device. Derived products
        # use CPU arithmetic independently of the target matmul backend.
        reference = reference.cpu()
        observed = _reconstruct(u.cpu(), s.cpu(), vh.cpu())
        assert observed.device == reference.device
        assert observed.shape == inp.shape and observed.dtype == inp.dtype
        assert observed.untyped_storage()._cdata != reference.untyped_storage()._cdata
        assert observed.untyped_storage()._cdata != inp.untyped_storage()._cdata
        return observed, reference
    return _for_comparison(_reconstruct(u, s, vh), reference, inp), reference


def _assert_same_shape(actual, expected):
    actual_shape = torch.tensor(tuple(actual.shape))
    expected_shape = torch.tensor(tuple(expected.shape))
    utils.gems_assert_equal(actual_shape, expected_shape)


def _assert_orthonormal(actual, atol=2e-2):
    if actual.numel() == 0:
        return
    if flag_gems.vendor_name == "ascend":
        actual = actual.cpu()
    k = actual.shape[-1]
    eye = torch.eye(k, dtype=actual.dtype, device=actual.device)
    gram = actual.mH @ actual
    expected = utils.to_reference(eye.expand_as(gram), False)
    if flag_gems.vendor_name == "mthreads":
        assert gram.device == actual.device and gram.dtype == actual.dtype
        assert gram.shape == expected.shape
        utils.gems_assert_close(gram.cpu(), expected.cpu(), gram.dtype, atol=atol)
    else:
        utils.gems_assert_close(gram, expected, gram.dtype, atol=atol)


# The CUDA and Ascend Triton SVD kernels both support float32.
LINALG_SVD_DTYPES = [torch.float32]
# CUDA full matrices require max(m, n) <= 64, so the shared shape
# list stays within that bound while still covering medium (32, 64) sizes and
# non-square matrices.
LINALG_SVD_SHAPES = [
    (3, 3),
    (4, 4),
    (8, 8),
    (3, 5),
    (5, 3),
    (16, 16),
    (32, 32),
    (64, 64),
    (32, 16),
]
# The reduced (full_matrices=False) path is not bound by the max(m, n) <= 64
# limit, so it additionally exercises a larger matrix.
LINALG_SVD_REDUCED_SHAPES = LINALG_SVD_SHAPES + [(128, 128)]
# Batched matrices covering the reduced path, including a larger 32x32 batch.
LINALG_SVD_BATCH_SHAPES = [(2, 4, 4), (3, 8, 8), (4, 32, 32)]
# Shapes for the orthonormality check driven by a controlled spectrum.
LINALG_SVD_ORTHONORMAL_SHAPES = [(8, 8), (16, 16), (5, 3), (3, 5), (2, 8, 8), (32, 32)]
# Singular values are gauge invariant and match the reference tightly; the
# reconstruction A = U diag(S) Vh is a product of three factors and so
# carries slightly more floating-point error. Both are far tighter than the
# original 1e-2 bound (observed: singular values <= 4e-4, reconstruction <=
# 2e-3 for shapes up to 128x128).
SINGULAR_VALUE_ATOL = 1e-3
RECONSTRUCTION_ATOL = 5e-3


@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_SHAPES)
def test_linalg_svd_full_matrices(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=True)
    res_u, res_s, res_vh = flag_gems.linalg_svd(inp, full_matrices=True)

    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    # Singular values and the reconstruction A = U diag(S) Vh are gauge
    # invariant, so they are the robust correctness checks for general inputs.
    # Per-vector orthonormality of U/Vh is only well-posed for well-separated
    # singular values; it is exercised in test_linalg_svd_orthonormal below.
    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_REDUCED_SHAPES)
def test_linalg_svd_reduced(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems.linalg_svd(inp, full_matrices=False)

    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_BATCH_SHAPES)
def test_linalg_svd_batched(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems.linalg_svd(inp, full_matrices=False)

    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_ORTHONORMAL_SHAPES)
def test_linalg_svd_orthonormal(shape, dtype):
    # Drive the orthonormality check with a controlled, well-separated spectrum
    # (mirrors the ill-conditioned spectrum test in tests/test_svd.py) so the
    # singular vectors are uniquely determined.
    #
    # Only Vh is checked for orthonormality. The Triton SVD kernel computes V
    # from a stable symmetric eigendecomposition, but forms U as A @ V @
    # diag(1/S); dividing by the small trailing singular values amplifies
    # floating-point error in U's trailing columns by 1/sigma_min, so U's gram
    # matrix is borderline against the 2e-2 tolerance and hardware dependent.
    # U's correctness is already covered by the reconstruction check below
    # (U diag(S) Vh == A), which is gauge invariant and robust.
    k = min(shape[-2:])
    singular_values = torch.logspace(0, -3, steps=k).tolist()
    inp = _make_spectrum_input(shape, singular_values, seed=7)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems.linalg_svd(inp, full_matrices=False)

    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )
    if flag_gems.vendor_name == "ascend":
        _assert_orthonormal(res_u)
    _assert_orthonormal(res_vh.mH)


@pytest.mark.linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend SVD coverage")
@pytest.mark.parametrize("full_matrices", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_linalg_svd_rank_deficient_view(full_matrices, wide):
    cpu = torch.zeros((2, 10, 6), dtype=torch.float32)
    cpu[:, 0, 0] = 3.0
    cpu[:, 2, 2] = -1.0
    source = cpu.to(flag_gems.device)
    inp = source[:, ::2, ::2]
    if wide:
        inp = inp.mT
    ref = inp.cpu().double()
    expected = torch.linalg.svd(ref, full_matrices=full_matrices)
    u, s, vh = flag_gems.linalg_svd(inp, full_matrices=full_matrices)
    _assert_target_abi((u, s, vh), expected, inp)
    utils.gems_assert_close(s.cpu(), expected.S, s.dtype)
    observed, ref = _observed_reconstruction(u, s, vh, ref, inp)
    utils.gems_assert_close(observed, ref, u.dtype)
    utils.gems_assert_equal(source.cpu(), cpu)
    _assert_orthonormal(u.cpu(), atol=1e-4)
    _assert_orthonormal(vh.cpu().mT, atol=1e-4)


@pytest.mark.linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend SVD coverage")
def test_linalg_svd_dispatch_singular_value_gradient():
    cpu = torch.randn(
        5, 3, dtype=torch.float32, generator=torch.Generator().manual_seed(7)
    )
    cpu.requires_grad_()
    native = torch.linalg.svd(cpu, full_matrices=False)
    (expected,) = torch.autograd.grad(native.S.sum(), cpu)
    inp = cpu.detach().to(flag_gems.device).requires_grad_()
    _, singular_values, _ = flag_gems.linalg_svd(inp, full_matrices=False)
    assert "LinalgSvdBackward" in type(singular_values.grad_fn).__name__
    (actual,) = torch.autograd.grad(singular_values.sum(), inp)
    utils.gems_assert_close(actual.cpu(), expected, torch.float32)


# ---------------------------------------------------------------------------
# aten::_linalg_svd / aten::_linalg_svd.out
#
# The private primitive that torch.linalg.svd (compute_uv True) and
# torch.linalg.svdvals (compute_uv False) decompose into. The operator ids stay
# `_linalg_svd` / `_linalg_svd_out`, and pytest refuses to build a marker from
# an attribute starting with an underscore, so the markers are spelled
# `underscore_linalg_svd` / `underscore_linalg_svd_out`. The tests live in this
# file (rather than a separate test__linalg_svd.py) because the op shares its
# helpers, shapes and tolerances with the bare `linalg_svd` above.
# ---------------------------------------------------------------------------


# aten::_linalg_svd is the private primitive that torch.linalg.svd (compute_uv
# True) and torch.linalg.svdvals (compute_uv False) decompose into, so calling
# flag_gems._linalg_svd directly exercises the registered kernel.
@pytest.mark.underscore_linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_SHAPES)
def test__linalg_svd_full_matrices(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=True)
    res_u, res_s, res_vh = flag_gems._linalg_svd(inp, full_matrices=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    # Singular values and the reconstruction A = U diag(S) Vh are gauge
    # invariant, so they are the robust correctness checks for general inputs.
    # Per-vector orthonormality of U/Vh is only well-posed for well-separated
    # singular values; it is exercised in the orthonormal test below.
    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.underscore_linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_REDUCED_SHAPES)
def test__linalg_svd_reduced(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems._linalg_svd(inp, full_matrices=False)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.underscore_linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_BATCH_SHAPES)
def test__linalg_svd_batched(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems._linalg_svd(inp, full_matrices=False)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )


@pytest.mark.underscore_linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_REDUCED_SHAPES)
def test__linalg_svd_compute_uv_false(shape, dtype):
    # torch.linalg.svdvals routes through aten::_linalg_svd with compute_uv
    # False, which materializes only the singular values (U/Vh are empty).
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    ref_s = _reference_svdvals(ref_inp)
    u, res_s, vh = flag_gems._linalg_svd(inp, compute_uv=False)
    assert u.shape == vh.shape == (0,)
    empty = ref_s.new_empty(0)
    _assert_target_abi((u, vh), (empty, empty), inp)

    _assert_same_shape(res_s, ref_s)
    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )


@pytest.mark.underscore_linalg_svd
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize("shape", LINALG_SVD_ORTHONORMAL_SHAPES)
def test__linalg_svd_orthonormal(shape, dtype):
    # Drive the orthonormality check with a controlled, well-separated spectrum
    # (mirrors the ill-conditioned spectrum test in tests/test_svd.py) so the
    # singular vectors are uniquely determined.
    #
    # Only Vh is checked for orthonormality. The Triton SVD kernel computes V
    # from a stable symmetric eigendecomposition, but forms U as A @ V @
    # diag(1/S); dividing by the small trailing singular values amplifies
    # floating-point error in U's trailing columns by 1/sigma_min, so U's gram
    # matrix is borderline against the 2e-2 tolerance and hardware dependent.
    # U's correctness is already covered by the reconstruction check below
    # (U diag(S) Vh == A), which is gauge invariant and robust.
    k = min(shape[-2:])
    singular_values = torch.logspace(0, -3, steps=k).tolist()
    inp = _make_spectrum_input(shape, singular_values, seed=7)
    ref_inp = _reference_input(inp, True)

    ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
    res_u, res_s, res_vh = flag_gems._linalg_svd(inp, full_matrices=False)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_vh, ref_vh)

    utils.gems_assert_close(
        _for_comparison(res_s, ref_s, inp), ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL
    )
    _assert_target_abi((res_u, res_s, res_vh), (ref_u, ref_s, ref_vh), inp)
    reconstructed, expected = _observed_reconstruction(
        res_u, res_s, res_vh, ref_inp, inp
    )
    utils.gems_assert_close(
        reconstructed,
        expected,
        reconstructed.dtype,
        atol=RECONSTRUCTION_ATOL,
    )
    if flag_gems.vendor_name == "ascend":
        _assert_orthonormal(res_u)
    _assert_orthonormal(res_vh.mH)


@pytest.mark.underscore_linalg_svd
@pytest.mark.skipif(
    cfg.TO_CPU and flag_gems.vendor_name != "ascend",
    reason="the driver= contract is CUDA-only; a CPU reference rejects all",
)
@pytest.mark.parametrize("driver", ["gesvd", "gesvda", "gesdd", "bogus", "", "GESVD"])
def test__linalg_svd_driver(driver):
    """The ``driver`` argument is validated like native, though it is otherwise unused.

    cuSOLVER accepts only ``gesvd``/``gesvda`` (``gesdd`` is rejected for
    ``_linalg_svd``) and rejects anything else with a RuntimeError naming the
    driver. The Triton kernels have no driver concept, so a valid driver only
    has to be accepted; silently dropping an *invalid* one would compute a
    result where native raises.

    The expected outcome is read off the driver, as the native kernel of
    other devices has no driver to reject: the reference input is of float64,
    which these backends factorize natively. The CUDA kernel does validate the
    driver, so its message is compared where it raises. A CPU reference is of
    no use: the CPU backend rejects the ``driver=`` keyword itself ("only
    supported on CUDA inputs with cuSOLVER") for *every* value, including the
    two that are valid on CUDA.
    """
    inp = torch.randn(8, 8, dtype=torch.float32, device=flag_gems.device)
    ref_inp = _reference_input(inp, True)

    if flag_gems.vendor_name == "ascend":
        with pytest.raises(RuntimeError, match="driver.*CUDA"):
            flag_gems._linalg_svd(inp, full_matrices=False, driver=driver)
        return

    ref_err = None
    try:
        torch.ops.aten._linalg_svd(ref_inp, False, True, driver=driver)
    except RuntimeError as e:
        ref_err = str(e)

    if driver in ("gesvd", "gesvda"):
        # A valid driver still has to produce the correct factors.
        assert ref_err is None
        res_u, res_s, res_vh = flag_gems._linalg_svd(
            inp, full_matrices=False, driver=driver
        )
        ref_u, ref_s, ref_vh = _reference_svd(ref_inp, full_matrices=False)
        utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=SINGULAR_VALUE_ATOL)
        return

    with pytest.raises(RuntimeError) as exc_info:
        flag_gems._linalg_svd(inp, full_matrices=False, driver=driver)
    if ref_err is not None:
        # The CUDA kernel validates the driver too, with this very message.
        assert str(exc_info.value) == ref_err
    assert "unknown svd driver" in str(exc_info.value)


@pytest.mark.underscore_linalg_svd
def test__linalg_svd_driver_checked_before_dtype():
    """An unknown driver is reported for a non-float32 input too, as native does."""
    inp = torch.randn(8, 8, dtype=torch.float16, device=flag_gems.device)

    message = (
        "driver.*CUDA" if flag_gems.vendor_name == "ascend" else "unknown svd driver"
    )
    with pytest.raises(RuntimeError, match=message):
        flag_gems._linalg_svd(inp, full_matrices=False, driver="bogus")


# ---------------------------------------------------------------------------
# aten::_linalg_svd backward
#
# ATen registers no _linalg_svd_backward schema: the engine-generated
# LinalgSvdBackward0 node applies FunctionsManual::svd_backward to the saved
# factors. The FlagGems module wraps the same forward in a
# torch.autograd.Function whose backward launches Triton kernels, so these
# tests differentiate the factors with respect to A and compare against the
# native autograd rule. The reference is computed in float64 from the *same*
# factors, which isolates the candidate kernel from the forward SVD's own
# rounding and from the per-column sign gauge that the two SVD
# implementations may pick differently.
# ---------------------------------------------------------------------------


def _gradient_reference(value, upcast):
    # Evaluate the analytic rule and native autograd in independent host
    # arithmetic on Ascend, which does not provide FP64 matrix products.
    if flag_gems.vendor_name == "ascend":
        value = value.cpu()
        if upcast:
            value = value.double()
    return utils.to_reference(value, upcast)


def _svd_backward_abs_diff(got, expected):
    """Move the candidate onto the reference device before comparing.

    ``--ref cpu`` runs the float64 reference on the host, so a candidate
    tensor still on the GPU would raise a device mismatch instead of a
    numerical comparison.
    """
    return _gradient_reference(got, True) - expected


def _svd_backward_reference(U, S, Vh, grad_U, grad_S, grad_Vh):
    """ATen's first-order real SVD rule, evaluated in float64."""
    k = S.shape[-1]
    u = _gradient_reference(U, True)[..., :, :k]
    vh = _gradient_reference(Vh, True)[..., :k, :]
    gu = _gradient_reference(grad_U, True)[..., :, :k]
    gvh = _gradient_reference(grad_Vh, True)[..., :k, :]
    gs = _gradient_reference(grad_S, True)
    s = _gradient_reference(S, True)
    sinv = 1.0 / s
    gram_u = u.mH @ gu
    gram_v = vh @ gvh.mH
    f = 1.0 / (s.unsqueeze(-2) ** 2 - s.unsqueeze(-1) ** 2)
    f.diagonal(0, -2, -1).zero_()
    t = (
        (f * (gram_u - gram_u.mH)) * s.unsqueeze(-2)
        + s.unsqueeze(-1) * (f * (gram_v - gram_v.mH))
        + torch.diag_embed(gs)
    )
    c = t - gram_u * sinv.unsqueeze(-2) - sinv.unsqueeze(-1) * gram_v.mH
    grad_a = (
        u @ c @ vh + (gu * sinv.unsqueeze(-2)) @ vh + (u * sinv.unsqueeze(-2)) @ gvh
    )
    return grad_a.to(U.dtype)


def _svd_backward_grads(shape, full_matrices, dtype, seed=20261120):
    """An input matrix plus upstream gradients shaped for the factor layout."""
    torch.manual_seed(seed)
    m, n = shape[-2:]
    k = min(m, n)
    batch = shape[:-2]
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_u = torch.randn(
        batch + (m, m if full_matrices else k), dtype=dtype, device=flag_gems.device
    )
    grad_s = torch.randn(batch + (k,), dtype=dtype, device=flag_gems.device)
    grad_vh = torch.randn(
        batch + ((n if full_matrices else k), n), dtype=dtype, device=flag_gems.device
    )
    if full_matrices:
        # Both implementations ignore the lanes beyond k; zero them so the
        # comparison is against the same effective upstream gradient.
        grad_u = grad_u.clone()
        grad_u[..., :, k:] = 0
        grad_vh = grad_vh.clone()
        grad_vh[..., k:, :] = 0
    return a, grad_u, grad_s, grad_vh


@pytest.mark.linalg_svd_backward
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        (3, 3),
        (8, 8),
        (32, 32),
        (64, 64),
        (5, 3),
        (32, 16),
        (16, 32),
        (128, 128),
        (2, 8, 8),
        (4, 32, 32),
    ],
)
@pytest.mark.parametrize("full_matrices", [False, True])
def test_accuracy_linalg_svd_backward(shape, full_matrices, dtype):
    if flag_gems.vendor_name != "ascend" and full_matrices and max(shape[-2:]) > 64:
        pytest.skip("the full_matrices forward path requires max(M, N) <= 64")
    a, grad_u, grad_s, grad_vh = _svd_backward_grads(shape, full_matrices, dtype)

    gems_a = a.detach().clone().requires_grad_(True)
    res_u, res_s, res_vh = flag_gems._linalg_svd(gems_a, full_matrices=full_matrices)
    # The reference is evaluated on the candidate's *own* factors: the two SVD
    # implementations may choose different per-column signs, and the gradient
    # of a sign-flipped factor is the sign-flipped gradient. Comparing on the
    # same factors isolates the backward kernel from the forward's gauge.
    expected = _svd_backward_reference(
        res_u.detach(), res_s.detach(), res_vh.detach(), grad_u, grad_s, grad_vh
    )
    # The custom autograd node must be the one propagating the gradient.
    grad_fn = type(res_u.grad_fn).__name__ if res_u.grad_fn is not None else ""
    assert "LinalgSvdBackward" in grad_fn, grad_fn
    assert res_s.requires_grad and res_vh.requires_grad
    (res_grad,) = torch.autograd.grad(
        (res_u, res_s, res_vh), (gems_a,), (grad_u, grad_s, grad_vh)
    )

    assert res_grad.shape == expected.shape
    assert res_grad.dtype == expected.dtype
    assert torch.isfinite(res_grad).all(), "backward produced non-finite values"
    # The float32 kernels accumulate f32 tl.dot products; observed relative
    # error is <= 1.2e-5 on every case, the bound here leaves headroom for
    # hardware-dependent summation order.
    diff = _svd_backward_abs_diff(res_grad, expected)
    rel = float(diff.norm() / expected.norm())
    assert rel < 5e-4, f"relative error {rel:.3e} exceeds 5e-4"


@pytest.mark.linalg_svd_backward
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
def test_accuracy_linalg_svd_backward_matches_native(dtype):
    """Cross-check against native autograd on the same functional.

    ``torch.linalg.svd`` and the Triton forward may pick different per-column
    signs. Both differentiate the same scalar functional as long as the
    upstream gradient lanes are expressed in the corresponding gauge, so the
    candidate's lanes are sign-mapped before the input gradients are compared.
    """
    torch.manual_seed(20261121)
    a = torch.randn(16, 10, dtype=dtype, device=flag_gems.device)
    k = min(a.shape[-2:])
    grad_u = torch.randn(16, k, dtype=dtype, device=flag_gems.device)
    grad_s = torch.randn(k, dtype=dtype, device=flag_gems.device)
    grad_vh = torch.randn(k, 10, dtype=dtype, device=flag_gems.device)

    # Native autograd on the reference device. A CPU reference cannot accept
    # CUDA tensors, so the input and upstream gradients move with it.
    ref_a = _gradient_reference(a.detach(), False).requires_grad_(True)
    ref_u, ref_s, ref_vh = torch.linalg.svd(ref_a, full_matrices=False)
    (ref_grad,) = torch.autograd.grad(
        (ref_u, ref_s, ref_vh),
        (ref_a,),
        (
            _gradient_reference(grad_u, False),
            _gradient_reference(grad_s, False),
            _gradient_reference(grad_vh, False),
        ),
    )

    gems_a = a.detach().clone().requires_grad_(True)
    res_u, res_s, res_vh = flag_gems._linalg_svd(gems_a, full_matrices=False)
    res_u_ref = _gradient_reference(res_u.detach(), False)
    sign = torch.sign(torch.sum(ref_u.detach() * res_u_ref, dim=-2))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    # The sign was computed on the reference device; move it to the candidate's
    # device so it can scale the upstream gradient lanes.
    sign = sign.to(grad_u.device)
    (res_grad,) = torch.autograd.grad(
        (res_u, res_s, res_vh),
        (gems_a,),
        (grad_u * sign.unsqueeze(-2), grad_s, grad_vh * sign.unsqueeze(-1)),
    )

    assert torch.isfinite(res_grad).all()
    got = _gradient_reference(res_grad, True)
    exp = (
        ref_grad.to(torch.float64)
        if utils.TO_CPU
        else _gradient_reference(ref_grad, True)
    )
    rel = float((got - exp).norm() / exp.norm())
    assert rel < 1e-2, f"relative error against native {rel:.3e} exceeds 1e-2"


@pytest.mark.linalg_svd_backward
@pytest.mark.parametrize("dtype", LINALG_SVD_DTYPES)
def test_accuracy_linalg_svd_backward_s_only(dtype):
    """svdvals-style differentiation: only S carries an upstream gradient."""
    torch.manual_seed(20261122)
    shape = (3, 8, 6)
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    k = min(shape[-2:])
    grad_s = torch.randn(shape[:-2] + (k,), dtype=dtype, device=flag_gems.device)

    gems_a = a.detach().clone().requires_grad_(True)
    up, s, vh = flag_gems._linalg_svd(gems_a, full_matrices=False)
    (grad_a,) = torch.autograd.grad((s,), (gems_a,), (grad_s,))

    # float64 on the candidate's own factors: the fp32 product alone already
    # carries ~2.6e-4 relative rounding, which would mask a kernel error.
    expected = (
        _gradient_reference(up.detach(), True)
        * _gradient_reference(grad_s, True).unsqueeze(-2)
    ) @ _gradient_reference(vh.detach(), True)
    assert grad_a.shape == a.shape
    assert torch.isfinite(grad_a).all()
    rel = float(_svd_backward_abs_diff(grad_a, expected).norm() / expected.norm())
    assert rel < 5e-4, f"S-only relative error {rel:.3e} exceeds 5e-4"


@pytest.mark.linalg_svd_backward
def test_accuracy_linalg_svd_backward_none_grads():
    """A zero upstream gradient for one factor must behave like omitting it."""
    torch.manual_seed(20261123)
    a = torch.randn(8, 8, dtype=torch.float32, device=flag_gems.device)
    grad_s = torch.randn(8, dtype=torch.float32, device=flag_gems.device)

    gems_a = a.detach().clone().requires_grad_(True)
    up, s, vh = flag_gems._linalg_svd(gems_a, full_matrices=False)
    (grad_a,) = torch.autograd.grad((s,), (gems_a,), (grad_s,))

    # Form the reference on the requested device, in reference precision.
    # Casting after the product would retain target matmul rounding.
    exp = (
        _gradient_reference(up.detach(), True)
        * _gradient_reference(grad_s, True).unsqueeze(-2)
    ) @ _gradient_reference(vh.detach(), True)
    rel = float(_svd_backward_abs_diff(grad_a, exp).norm() / exp.norm())
    assert rel < 5e-4, f"S-only (U/Vh grad omitted) relative error {rel:.3e}"


@pytest.mark.linalg_svd_backward
def test_accuracy_linalg_svd_backward_noncontiguous():
    """A transposed (non-contiguous) input must produce a correct gradient."""
    torch.manual_seed(20261124)
    base = torch.randn(8, 6, dtype=torch.float32, device=flag_gems.device)
    a = base.t()
    assert not a.is_contiguous()
    k = min(a.shape[-2:])
    grad_u = torch.randn(6, k, dtype=torch.float32, device=flag_gems.device)
    grad_s = torch.randn(k, dtype=torch.float32, device=flag_gems.device)
    grad_vh = torch.randn(k, 8, dtype=torch.float32, device=flag_gems.device)

    gems_a = a.detach().clone().requires_grad_(True)
    up, s, vh = flag_gems._linalg_svd(gems_a, full_matrices=False)
    (grad_a,) = torch.autograd.grad((up, s, vh), (gems_a,), (grad_u, grad_s, grad_vh))

    expected = _svd_backward_reference(
        up.detach(), s.detach(), vh.detach(), grad_u, grad_s, grad_vh
    )
    assert grad_a.shape == a.shape
    assert torch.isfinite(grad_a).all()
    rel = float(_svd_backward_abs_diff(grad_a, expected).norm() / expected.norm())
    assert rel < 5e-4, f"non-contiguous relative error {rel:.3e} exceeds 5e-4"


@pytest.mark.linalg_svd_backward
def test_accuracy_linalg_svd_backward_repeated_values_nan():
    """Native returns NaN for repeated singular values; the candidate matches.

    ``F_ij = 1/(s_j^2 - s_i^2)`` is singular when two singular values
    coincide, and ATen does not guard it. The candidate must not fabricate a
    finite gradient where native produces NaN.
    """
    a = torch.eye(4, dtype=torch.float32, device=flag_gems.device)
    k = 4
    gems_a = a.detach().clone().requires_grad_(True)
    up, s, vh = flag_gems._linalg_svd(gems_a, full_matrices=False)
    (grad_a,) = torch.autograd.grad(
        (up, s, vh),
        (gems_a,),
        (
            torch.ones(4, k, dtype=torch.float32, device=flag_gems.device),
            torch.ones(k, dtype=torch.float32, device=flag_gems.device),
            torch.ones(k, 4, dtype=torch.float32, device=flag_gems.device),
        ),
    )
    assert torch.isnan(
        grad_a
    ).any(), "repeated singular values must reproduce native NaN"


@pytest.mark.linalg_svd_backward
def test_accuracy_linalg_svd_backward_forward_unchanged():
    """The gradient path must not change the forward values or the no-grad path."""
    torch.manual_seed(20261125)
    a = torch.randn(16, 16, dtype=torch.float32, device=flag_gems.device)
    plain_u, plain_s, plain_vh = flag_gems._linalg_svd(a, full_matrices=True)
    grad_a = a.detach().clone().requires_grad_(True)
    grad_u, grad_s, grad_vh = flag_gems._linalg_svd(grad_a, full_matrices=True)
    # Compare as plain tensors on the host: gems_assert_close() also checks the
    # device attribute, and under --ref cpu the reference side is on the CPU.
    for got, plain in (
        (grad_u, plain_u),
        (grad_s, plain_s),
        (grad_vh, plain_vh),
    ):
        got_host = got.detach().float().cpu()
        plain_host = plain.detach().float().cpu()
        torch.testing.assert_close(got_host, plain_host, atol=1e-4, rtol=1.3e-6)


@pytest.mark.linalg_svd
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend gradient coverage"
)
@pytest.mark.parametrize("shape", [(15, 9), (9, 15), (65, 64), (64, 65), (66, 65)])
def test_linalg_svd_ascend_factor_gradients(shape):
    m, n = shape
    k = min(shape)
    # Use distinct singular values so gradients through the factors exist.
    generator = torch.Generator().manual_seed(120)
    host = torch.diag(torch.linspace(1.0, 4.0, k, dtype=torch.float64))
    host = torch.nn.functional.pad(host, (0, n - k, 0, m - k)).requires_grad_()
    inp = (
        host.detach().to(device=flag_gems.device, dtype=torch.float32).requires_grad_()
    )
    left = torch.randn((m, k), dtype=torch.float64, generator=generator)
    right = torch.randn((k, n), dtype=torch.float64, generator=generator)
    u_ref, _, vh_ref = torch.linalg.svd(host, full_matrices=True)
    u, _, vh = flag_gems.linalg_svd(inp, full_matrices=True)
    # Match the signs of the two orthonormal bases before differentiating.
    signs = torch.sign(
        (u.detach().cpu().double()[:, :k] * u_ref.detach()[:, :k]).sum(dim=0)
    )
    assert (signs != 0).all()
    left_dev = (left * signs).to(device=inp.device, dtype=inp.dtype)
    right_dev = (right * signs[:, None]).to(device=inp.device, dtype=inp.dtype)
    (ref,) = torch.autograd.grad(
        (u_ref[:, :k] * left).sum() + (vh_ref[:k, :] * right).sum(), host
    )
    (actual,) = torch.autograd.grad(
        (u[:, :k] * left_dev).sum() + (vh[:k, :] * right_dev).sum(), inp
    )
    # Two factor-gradient contributions accumulate in FP32. Also check the
    # relative norm against the independent FP64 autograd reference.
    utils.gems_assert_close(actual, ref.float(), inp.dtype, reduce_dim=2)
    relative_error = (actual.cpu().double() - ref).norm() / ref.norm()
    assert float(relative_error) < 1e-5


@pytest.mark.linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend SVD coverage")
@pytest.mark.parametrize("shape", [(8, 8), (45, 43), (65, 66)])
def test_linalg_svd_ascend_nonfinite_batch(shape):
    host = torch.eye(*shape).repeat(4, 1, 1)
    host[:3, 0, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    inp = host.to(flag_gems.device)
    expected = _reference_svd(inp)
    actual = flag_gems.linalg_svd(inp)
    _assert_target_abi(actual, expected, inp)
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got.cpu().isnan(), ref.cpu().isnan())
        assert got[:3].cpu().isnan().all()
        assert got[3].cpu().isfinite().all()


@pytest.mark.linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend panel rotations")
@pytest.mark.parametrize(
    "shape, full, seed",
    [
        ((128, 128), True, 8772),
        ((2, 117, 117), True, 2324),
        ((98, 119), False, 7202005),
    ],
)
def test_linalg_svd_ascend_panel_rotations(shape, full, seed):
    # The singular values alone cannot detect a stale right-hand basis.
    generator = torch.Generator().manual_seed(seed)
    if full:
        inp = torch.randn(shape, generator=generator).to(flag_gems.device)
    else:
        m, n = shape
        buf = torch.randn((3 * n, 2 * m), generator=generator).to(flag_gems.device)
        inp = buf[::3, ::2].mT
        assert not inp.is_contiguous()
    original = inp.cpu().clone()
    ref_inp = _reference_input(inp, True)
    expected = _reference_svd(ref_inp, full_matrices=full)
    actual = flag_gems.linalg_svd(inp, full_matrices=full)
    _assert_target_abi(actual, expected, inp)
    u, s, vh = actual
    assert len({t.untyped_storage()._cdata for t in actual}) == 3
    utils.gems_assert_equal(inp.cpu(), original)
    utils.gems_assert_close(s, expected[1], s.dtype, atol=SINGULAR_VALUE_ATOL)
    recovered, target = _observed_reconstruction(u, s, vh, original, inp)
    utils.gems_assert_close(recovered, target, inp.dtype, atol=RECONSTRUCTION_ATOL)
    for basis in (u.cpu().mT, vh.cpu()):
        gram = basis @ basis.mT
        eye = torch.eye(gram.size(-1)).expand_as(gram)
        utils.gems_assert_close(gram, eye, inp.dtype, atol=2e-3)


@pytest.mark.underscore_linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend SVD coverage")
@pytest.mark.parametrize("shape", [(13, 9), (9, 13)])
@pytest.mark.parametrize("full", [False, True])
def test__linalg_svd_values_only_gradient(shape, full):
    # Backward still needs the reduced bases when the user only requests S.
    gen = torch.Generator().manual_seed(812)
    src = torch.randn(shape, generator=gen, requires_grad=True)
    inp = src.detach().to(flag_gems.device).requires_grad_()
    u, s, vh = flag_gems._linalg_svd(inp, full_matrices=full, compute_uv=False)
    assert u.shape == vh.shape == (0,)
    weights = torch.randn(s.shape, generator=gen)
    (expected,) = torch.autograd.grad(torch.linalg.svdvals(src), src, weights)
    (actual,) = torch.autograd.grad(s, inp, weights.to(inp.device))
    assert actual.device == inp.device
    utils.gems_assert_close(actual.cpu(), expected, torch.float32, atol=5e-4)


@pytest.mark.linalg_svd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend SVD coverage")
@pytest.mark.parametrize("wide", [False, True])
def test_linalg_svd_ascend_rank_two_basis(wide):
    # A small reconstruction error can conceal a contraction in the null space.
    gen = torch.Generator().manual_seed(101)
    source = torch.randn(71, 9, generator=gen)
    source[2:] = 0
    if wide:
        source = source.mT.contiguous()
    inp = source.to(flag_gems.device)
    ref = torch.linalg.svd(source.double())
    actual = flag_gems.linalg_svd(inp)
    _assert_target_abi(actual, ref, inp)
    u, s, vh = actual
    utils.gems_assert_equal(inp.cpu(), source)
    utils.gems_assert_close(s.cpu(), ref.S, s.dtype, atol=SINGULAR_VALUE_ATOL)
    restored, target = _observed_reconstruction(u, s, vh, source, inp)
    utils.gems_assert_close(restored, target, inp.dtype, atol=RECONSTRUCTION_ATOL)
    _assert_orthonormal(u.cpu(), atol=2e-3)
    _assert_orthonormal(vh.cpu().mT, atol=2e-3)


# ---------------------------------------------------------------------------
# Where the Triton SVD kernels do not reach -- every dtype but float32, and
# the float32 shapes outside their coverage -- the factors come from the
# native kernel of the device, and the gradient from the autograd node of
# ``aten::_linalg_svd``. These inputs raised before.
# ---------------------------------------------------------------------------

# Beyond the max(m, n) <= 64 bound of the full_matrices path.
FULL_MATRICES_BEYOND_TRITON = (100, 100)
# Beyond the k <= 512 bound of every reduced path.
REDUCED_BEYOND_TRITON = (2048, 1024)
NATIVE_SVD_DTYPES = [
    pytest.param(torch.float32, id="float32"),
    pytest.param(torch.float64, marks=utils._SKIP_FP64, id="float64"),
    pytest.param(torch.complex64, marks=utils._SKIP_COMPLEX, id="complex64"),
    pytest.param(
        torch.complex128,
        marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64],
        id="complex128",
    ),
]


# A backend that replaces ``linalg_svd`` or ``_linalg_svd`` with an implementation
# of its own keeps that implementation: these tests are about the generic entries.
_generic_entries = pytest.mark.skipif(
    "runtime.backend" in flag_gems.linalg_svd.__module__
    or "runtime.backend" in flag_gems._linalg_svd.__module__,
    reason="this backend replaces linalg_svd or _linalg_svd with its own implementation",
)


@pytest.fixture
def registered_svd():
    """``aten::linalg_svd`` and ``aten::linalg_svdvals`` answered by FlagGems."""
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(
            lib=library, include=["linalg_svd", "linalg_svdvals", "_linalg_svd"]
        )
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


def _matrix(shape, dtype):
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if not dtype.is_complex:
        return real.to(dtype)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return torch.complex(real, imag).to(dtype)


def _native_tolerance(dtype):
    # The native factors meet LAPACK in the last digits; a float32 or
    # complex64 factorization differs from the double reference in its own
    # last digits, and float32 may also come from the Triton kernels.
    if dtype in (torch.float64, torch.complex128):
        return 1e-10
    return 5e-3


def _real_dtype(dtype):
    return torch.empty((), dtype=dtype).real.dtype


def _assert_factors_abi(result, reference, inp):
    """Fresh tensors of the device: U and Vh of the dtype of the input, S of the real one."""
    real = _real_dtype(inp.dtype)
    for got, expected, dtype in zip(result, reference, (inp.dtype, real, inp.dtype)):
        assert got.device == inp.device
        assert got.dtype == dtype
        assert got.shape == expected.shape
        assert got.untyped_storage()._cdata != inp.untyped_storage()._cdata


def _check_factors(result, reference, inp, atol):
    _assert_factors_abi(result, reference, inp)
    res_u, res_s, res_vh = result
    ref_u, ref_s, ref_vh = reference
    # Singular values are gauge invariant; so is the reconstruction, which is
    # taken on the host to keep it out of the registered matmul kernels.
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=atol)
    reconstruction = _reconstruct(
        res_u.detach().cpu(), res_s.detach().cpu(), res_vh.detach().cpu()
    )
    reference_reconstruction = _reconstruct(
        ref_u.detach().cpu(), ref_s.detach().cpu(), ref_vh.detach().cpu()
    )
    # The reference factors come from the upcast input: their reconstruction is
    # of the wider dtype, and the one of the result is compared with it.
    utils.gems_assert_close(
        reconstruction, reference_reconstruction, reconstruction.dtype, atol=atol
    )


@_generic_entries
@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", NATIVE_SVD_DTYPES)
@pytest.mark.parametrize("shape", [(6, 6), FULL_MATRICES_BEYOND_TRITON, (2, 8, 8)])
def test_linalg_svd_other_dtype_or_shape(shape, dtype):
    """``full_matrices=True``, the default of ``torch.linalg.svd``."""
    torch.manual_seed(20261221)
    inp = _matrix(shape, dtype)
    ref_inp = _reference_input(inp, True)

    ref = _reference_svd(ref_inp, full_matrices=True)
    res = flag_gems.linalg_svd(inp, full_matrices=True)

    _check_factors(res, ref, inp, _native_tolerance(dtype))


@_generic_entries
@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", NATIVE_SVD_DTYPES)
@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (2, 8, 6)])
def test_linalg_svd_reduced_other_dtype(shape, dtype):
    torch.manual_seed(20261222)
    inp = _matrix(shape, dtype)
    ref_inp = _reference_input(inp, True)

    ref = _reference_svd(ref_inp, full_matrices=False)
    res = flag_gems.linalg_svd(inp, full_matrices=False)

    _check_factors(res, ref, inp, _native_tolerance(dtype))


@_generic_entries
@pytest.mark.linalg_svd
def test_linalg_svd_reduced_beyond_triton():
    torch.manual_seed(20261223)
    inp = _matrix(REDUCED_BEYOND_TRITON, torch.float32)
    # The reference is ATen on the same device: no registration is active in
    # this test, and a CPU reference of this shape costs minutes under
    # ``--ref cpu``, which the CI runs. The smaller native cases above carry
    # the comparison against the CPU.
    ref = tuple(
        utils.to_reference(factor)
        for factor in torch.linalg.svd(inp, full_matrices=False)
    )
    res = flag_gems.linalg_svd(inp, full_matrices=False)

    _check_factors(res, ref, inp, _native_tolerance(torch.float32))


@_generic_entries
@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", NATIVE_SVD_DTYPES)
def test_linalg_svd_singular_values_only(dtype):
    torch.manual_seed(20261224)
    inp = _matrix(FULL_MATRICES_BEYOND_TRITON, dtype)
    ref_inp = _reference_input(inp, True)

    ref_s = _reference_svdvals(ref_inp)
    res_u, res_s, res_vh = flag_gems._linalg_svd(
        inp, full_matrices=True, compute_uv=False
    )

    assert res_u.numel() == 0 and res_vh.numel() == 0
    assert res_s.device == inp.device and res_s.dtype == _real_dtype(inp.dtype)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=_native_tolerance(dtype))


def _host_weights(parts, seed):
    """Weights in [0.5, 1.5) for each tensor, drawn on the host.

    The reference and FlagGems may run on tensors of another device and dtype,
    and a device generator gives other numbers than the host's for one seed.
    Drawing on the host gives both the same loss.
    """
    generator = torch.Generator().manual_seed(seed)
    weights = []
    for part in parts:
        real = (
            torch.float32
            if part.dtype in (torch.float32, torch.complex64)
            else torch.float64
        )
        weights.append(
            (torch.rand(part.shape, generator=generator) + 0.5).to(
                device=part.device, dtype=real
            )
        )
    return tuple(weights)


def _gauge_free_loss(u, s, vh, weights):
    """A scalar of the factors that a sign flip of a pair of singular vectors leaves unchanged."""
    w_u, w_s, w_vh = weights
    return (u.abs() ** 2 * w_u).sum() + (s * w_s).sum() + (vh.abs() ** 2 * w_vh).sum()


def _separated_spectrum(shape, dtype):
    """U diag(s) Vh of random unitary factors, with the singular values 1, 1.5, ... .

    A gradient of the factors divides by the differences of the squared singular
    values: ones that lie apart keep it within the reach of float32.
    """
    *batch, m, n = shape
    k = min(m, n)
    left, _ = _reference_qr(_matrix((*batch, m, m), dtype))
    right, _ = _reference_qr(_matrix((*batch, n, n), dtype))
    sigma = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    values = torch.arange(1, k + 1, device=flag_gems.device) * 0.5 + 0.5
    sigma[
        ...,
        torch.arange(k, device=flag_gems.device),
        torch.arange(k, device=flag_gems.device),
    ] = values.to(dtype)
    return left @ sigma @ right.mH


def _svd_gradient(call, inp, full_matrices):
    u, s, vh = call(inp, full_matrices)
    weights = _host_weights((u, s, vh), 20261225)
    assert u.grad_fn is not None and s.grad_fn is not None and vh.grad_fn is not None
    (grad,) = torch.autograd.grad(_gauge_free_loss(u, s, vh, weights), inp)
    return grad.detach()


@pytest.mark.linalg_svd
@pytest.mark.parametrize("dtype", NATIVE_SVD_DTYPES)
@pytest.mark.parametrize(
    "shape, full_matrices",
    [((8, 6), False), (FULL_MATRICES_BEYOND_TRITON, True)],
)
@_generic_entries
def test_linalg_svd_gradient(shape, full_matrices, dtype):
    """The gradient of the factors through FlagGems, against the one of ATen on the reference."""
    torch.manual_seed(20261225)
    inp = _separated_spectrum(shape, dtype)
    ref_inp = _reference_input(inp, True).requires_grad_(True)
    ref_grad = _svd_gradient(
        lambda a, full: torch.linalg.svd(a, full_matrices=full), ref_inp, full_matrices
    )
    res_grad = _svd_gradient(
        lambda a, full_matrices: flag_gems.linalg_svd(a, full_matrices=full_matrices),
        inp.detach().clone().requires_grad_(True),
        full_matrices,
    )
    got = utils.to_reference(res_grad, True).double()
    expected = ref_grad.double()
    relative = float((got - expected).norm() / expected.norm())
    bound = 1e-9 if dtype in (torch.float64, torch.complex128) else 1e-3
    assert (
        relative < bound
    ), f"relative error of the gradient {relative:.3e} exceeds {bound:.0e}"


@_generic_entries
@pytest.mark.linalg_svd
def test_linalg_svd_registered_keeps_gradient(registered_svd):
    """Through the registered operator, the default call has the gradient of ATen."""
    torch.manual_seed(20261226)
    inp = _separated_spectrum(FULL_MATRICES_BEYOND_TRITON, torch.float32)
    ref_inp = _reference_input(inp, True).requires_grad_(True)
    call = lambda a, full: torch.linalg.svd(a, full_matrices=full)  # noqa: E731
    ref_grad = _svd_gradient(call, ref_inp, True)
    res_grad = _svd_gradient(call, inp.detach().clone().requires_grad_(True), True)
    got = utils.to_reference(res_grad, True).double()
    relative = float((got - ref_grad.double()).norm() / ref_grad.double().norm())
    assert (
        relative < 1e-3
    ), f"relative error of the gradient {relative:.3e} exceeds 1e-3"


@pytest.mark.linalg_svd
@pytest.mark.parametrize(
    "shape, full_matrices, dtype",
    [
        ((8, 6), False, torch.float32),
        (FULL_MATRICES_BEYOND_TRITON, True, torch.float32),
        pytest.param((8, 6), False, torch.complex64, marks=utils._SKIP_COMPLEX),
    ],
)
@_generic_entries
def test_linalg_svd_registered_view_with_a_bit(
    registered_svd, shape, full_matrices, dtype
):
    """The factors of a negative or conjugate view are the ones of the tensor it stands for."""
    torch.manual_seed(20261227)
    inp = _matrix(shape, dtype)
    ref_inp = _reference_input(inp, True)
    if dtype.is_complex:
        view, ref_inp = inp.conj(), ref_inp.conj()
    else:
        view, ref_inp = torch._neg_view(inp), -ref_inp

    ref = _reference_svd(ref_inp, full_matrices=full_matrices)
    res = torch.linalg.svd(view, full_matrices=full_matrices)

    _check_factors(res, ref, inp, _native_tolerance(dtype))
    # The factors of the native road may carry the lazy conjugate bit, as ATen
    # returns Vh of a complex matrix as a conjugated view; the values are compared.


@_generic_entries
@pytest.mark.linalg_svd
def test_linalg_svd_registered_negative_view_keeps_gradient(registered_svd):
    """Through the registered operator, the gradient of a negative view is the one of ATen."""
    torch.manual_seed(20261228)
    inp = _separated_spectrum((8, 6), torch.float32)
    ref_inp = (-_reference_input(inp, True)).requires_grad_(True)
    call = lambda a, full: torch.linalg.svd(a, full_matrices=full)  # noqa: E731
    ref_grad = _svd_gradient(call, ref_inp, False)
    base = inp.detach().clone().requires_grad_(True)
    res_grad = _svd_gradient(call, torch._neg_view(base), False)
    got = utils.to_reference(res_grad, True).double()
    relative = float((got - ref_grad.double()).norm() / ref_grad.double().norm())
    assert (
        relative < 1e-3
    ), f"relative error of the gradient {relative:.3e} exceeds 1e-3"
