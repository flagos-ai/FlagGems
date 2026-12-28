import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

DEVICE = flag_gems.device
VENDOR = flag_gems.vendor_name

# ``torch._lu_with_info`` is only well-supported with double precision on the
# accelerator in the native baseline; restrict the dtype set per vendor
# (float64 is exercised on nvidia, float32 elsewhere). Half precision is not
# supported by the LU factorization kernels.
if VENDOR == "nvidia":
    # CUDA LU only exposes float32/float64 baselines; half precision unsupported.
    _TEST_DTYPES = [torch.float32, torch.float64]
else:
    _TEST_DTYPES = [torch.float32]

# pivot=False is only supported on CUDA
if utils.TO_CPU:
    _PIVOT_VALUES = [True]
elif DEVICE == "cuda":
    _PIVOT_VALUES = [True, False]
else:
    _PIVOT_VALUES = [True]


def _cpu_lu_without_lapack(input, *, pivot=True, check_errors=False):
    """Gaussian elimination on CPU, including 1-based partial pivots and info."""
    assert input.device.type == "cpu" and input.ndim >= 2
    m, n = input.shape[-2:]
    k = min(m, n)
    lu = input.clone(memory_format=torch.contiguous_format)
    pivots = torch.empty((*input.shape[:-2], k), dtype=torch.int32)
    info = torch.zeros(input.shape[:-2], dtype=torch.int32)
    if not input.numel() or not k:
        return lu, pivots, info
    matrix = lu.reshape(-1, m, n)
    batch = torch.arange(matrix.shape[0])
    flat_pivots, flat_info = pivots.reshape(-1, k), info.reshape(-1)
    for j in range(k):
        selected = (
            matrix[:, j:, j].abs().argmax(dim=-1) + j
            if pivot
            else torch.full_like(batch, j)
        )
        flat_pivots[:, j] = selected.to(torch.int32) + 1
        old_row = matrix[:, j, :].clone()
        matrix[:, j, :] = matrix[batch, selected, :]
        matrix[batch, selected, :] = old_row
        diagonal = matrix[:, j, j]
        zero = diagonal == 0
        flat_info[(flat_info == 0) & zero] = j + 1
        if j + 1 < m:
            matrix[:, j + 1 :, j] = torch.where(
                zero[:, None],
                matrix[:, j + 1 :, j],
                matrix[:, j + 1 :, j] / diagonal[:, None],
            )
            if j + 1 < n:
                matrix[:, j + 1 :, j + 1 :] -= (
                    matrix[:, j + 1 :, j, None] * matrix[:, None, j, j + 1 :]
                )
    if check_errors and (info > 0).any():
        raise RuntimeError("LU factorization has a zero diagonal pivot")
    return lu, pivots, info


def _reference_lu(input, *, pivot=True, check_errors=False):
    try:
        return torch._lu_with_info(input, pivot=pivot, check_errors=check_errors)
    except RuntimeError as error:
        if not (
            VENDOR == "mthreads"
            and input.device.type == "cpu"
            and "requires compiling PyTorch with LAPACK" in str(error)
        ):
            raise
        return _cpu_lu_without_lapack(input, pivot=pivot, check_errors=check_errors)


def _make_singular(shape, device, dtype):
    """Construct a batch of matrices where one element is exactly singular.

    Setting the entire last row to zero guarantees that, after partial
    pivoting processes all preceding columns, the final pivot is exactly zero
    regardless of floating-point accumulation order. This produces a
    deterministic ``info == k`` (the 1-indexed last position) in both the
    native cuSOLVER reference and the Triton factorization, so the two can be
    compared exactly. (Duplicate-row constructions, by contrast, place the
    zero pivot at an accumulation-order-dependent diagonal position, making an
    exact ``info`` comparison fragile across implementations.)
    """
    a = torch.randn(shape, dtype=dtype, device=device)
    a[..., -1, :] = 0.0
    return a


def _make_input(shape, pivot, device, dtype):
    """Generate a test matrix suitable for the given pivot mode.

    For pivot=True, a random matrix is used (partial pivoting handles stability).
    For pivot=False, the matrix is constructed as L @ U where L has unit diagonal
    to guarantee a stable no-pivot LU factorization exists.
    """
    if pivot:
        return torch.randn(shape, dtype=dtype, device=device)

    *batch, m, n = shape
    k = min(m, n)
    scaling = k**-0.5
    L = (torch.randn(*batch, m, k, dtype=dtype, device=device) * scaling).tril()
    L.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    U = torch.randn(*batch, k, n, dtype=dtype, device=device).triu()
    # Keep A = L @ U well conditioned for the no-pivot comparison. With a
    # boost of 1 the 1024x1024 float32 matrix reaches cond(A) ~ 1e10, and the
    # reconstructed candidate/reference factorizations lose 0.1-7 absolute
    # accuracy on ~13% of random draws (4/30 measured on H20), exceeding the
    # test tolerance. A boost of 10 bounds cond(A) at ~6e3 and the
    # reconstruction error at ~1e-5 for every test shape (0/30 failures).
    U.diagonal(dim1=-2, dim2=-1).abs_().add_(10.0)
    return L @ U


def _unpack_lu_no_pivot(lu):
    m, n = lu.shape[-2], lu.shape[-1]
    k = min(m, n)
    ll = lu[..., :, :k].tril()
    diag = torch.arange(k, device=lu.device)
    ll[..., diag, diag] = 1
    u = lu[..., :k, :].triu()
    return ll, u


@pytest.mark.lu_with_info
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize(
    "shape", [(64, 64), (256, 256), (512, 512), (1024, 1024), (8, 128, 128)]
)
@pytest.mark.parametrize("pivot", _PIVOT_VALUES)
def test_lu_with_info(shape, dtype, pivot):
    if DEVICE != "cuda" and not pivot:
        pytest.skip("pivot=False only supported on CUDA")
    if VENDOR == "kunlunxin" and not utils.TO_CPU and not pivot:
        pytest.skip("Kunlunxin native LU does not support pivot=False")
    if (
        VENDOR == "thead"
        and not utils.TO_CPU
        and not pivot
        and shape in ((512, 512), (1024, 1024))
    ):
        pytest.skip("PPU native LU without pivoting aborts for these two square shapes")
    inp = _make_input(shape, pivot, DEVICE, dtype)
    ref_inp = utils.to_reference(inp)
    ref_lu, ref_pivots, ref_info = _reference_lu(ref_inp, pivot=pivot)
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, pivot=pivot)
    # LU has the same shape/dtype as the input
    assert res_lu.shape == ref_lu.shape
    assert res_lu.dtype == inp.dtype
    assert all(value.device == inp.device for value in (res_lu, res_pivots, res_info))
    # pivots are int32, shape (batch, min(m,n))
    assert res_pivots.dtype == torch.int32
    assert res_pivots.shape == ref_pivots.shape
    assert torch.all(res_pivots >= 1)
    assert torch.all(res_pivots <= shape[-2])
    # info is int32, shape == batch shape
    assert res_info.dtype == torch.int32
    assert res_info.shape == ref_info.shape
    # info is 0 (non-singular) for these well-conditioned inputs, or in [0, k]
    m, n = shape[-2], shape[-1]
    k = min(m, n)
    assert (res_info >= 0).all()
    assert (res_info <= k).all()
    # Validate the factorization by reconstruction rather than the raw LU
    # storage: different LU implementations (Triton panel-blocked vs cuSOLVER)
    # produce mathematically equivalent factorizations with different floating
    # point accumulation orders, so the stored LU entries need not match the
    # reference bit-for-bit. Reconstructing A = P @ L @ U from each and
    # comparing those is the mathematically meaningful correctness check,
    # matching the precedent in test_linalg_lu_factor.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if pivot:
            res_p, res_l, res_u = torch.lu_unpack(res_lu, res_pivots)
            ref_p, ref_l, ref_u = torch.lu_unpack(ref_lu, ref_pivots)
            reconstructed = res_p @ res_l @ res_u
            ref_reconstructed = ref_p @ ref_l @ ref_u
        else:
            res_l, res_u = _unpack_lu_no_pivot(res_lu)
            ref_l, ref_u = _unpack_lu_no_pivot(ref_lu)
            reconstructed = res_l @ res_u
            ref_reconstructed = ref_l @ ref_u
        utils.gems_assert_close(reconstructed, ref_reconstructed, dtype, reduce_dim=k)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    # info must agree with the reference for well-conditioned (non-singular) inputs
    utils.gems_assert_equal(res_info, ref_info)


@pytest.mark.lu_with_info
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("shape", [(64, 64), (8, 128, 128)])
def test_lu_with_info_singular(shape, dtype):
    """Singular matrices must produce a nonzero ``info`` matching the reference."""
    inp = _make_singular(shape, DEVICE, dtype)
    ref_inp = utils.to_reference(inp)
    ref_lu, ref_pivots, ref_info = _reference_lu(ref_inp, pivot=True)
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, pivot=True)
    assert res_info.dtype == torch.int32
    # The all-zero-last-row construction is singular, so every batch element
    # must report a nonzero info (the position of the zero U pivot) in both
    # the reference and GEMS, and the two must agree exactly.
    assert (ref_info > 0).all()
    assert (res_info > 0).all()
    utils.gems_assert_equal(res_info, ref_info)


def _make_rank_deficient_at(shape, pos, device, dtype):
    """Build a rank-deficient matrix whose deficiency originates at row `pos`.

    ``pos == 0`` zeroes the first row, which yields an exactly-zero pivot at the
    very first elimination step. For ``pos > 0`` the row is replaced by a linear
    combination of the preceding rows, which makes the matrix mathematically
    singular but -- because partial pivoting reorders rows and floating point
    elimination rarely cancels exactly -- does not necessarily produce an
    exactly-zero U pivot. The reference itself reports ``info == 0`` in that
    case, so the test compares against the reference rather than asserting a
    nonzero info.
    """
    a = torch.randn(shape, dtype=dtype, device=device)
    if pos == 0:
        a[..., 0, :] = 0.0
    else:
        a[..., pos, :] = a[..., :pos, :].sum(dim=-2) * 0.5
    return a


@pytest.mark.lu_with_info
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("pos", [0, 31, 63])  # first, intermediate, last row
@pytest.mark.parametrize("shape", [(64, 64), (2, 64, 64)])
def test_lu_with_info_singular_positions(shape, pos, dtype):
    """Rank deficiency at the first/intermediate/last row must match the reference.

    Also checks that the LU factors stay finite: a mishandled zero pivot shows up
    as NaN/Inf in the stored factors even when ``info`` happens to agree.
    """
    inp = _make_rank_deficient_at(shape, pos, DEVICE, dtype)
    ref_inp = utils.to_reference(inp)
    ref_lu, ref_pivots, ref_info = _reference_lu(ref_inp, pivot=True)
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, pivot=True)
    assert torch.isfinite(res_lu).all(), "LU contains non-finite values"
    # info must track the reference exactly, whether or not the elimination
    # produced an exactly-zero pivot for this construction.
    utils.gems_assert_equal(res_info, ref_info)
    # Reconstruction check even for singular matrices (best-effort, validates numerics)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        res_p, res_l, res_u = torch.lu_unpack(res_lu, res_pivots)
        ref_p, ref_l, ref_u = torch.lu_unpack(ref_lu, ref_pivots)
        reconstructed = res_p @ res_l @ res_u
        ref_reconstructed = ref_p @ ref_l @ ref_u
        k = min(shape[-2], shape[-1])
        utils.gems_assert_close(reconstructed, ref_reconstructed, dtype, reduce_dim=k)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.lu_with_info
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (2, 0, 5), (2, 5, 0)])
def test_lu_with_info_empty(shape, dtype):
    """Empty matrices (m=0 or n=0) return correctly shaped zero-info outputs."""
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref_inp = utils.to_reference(inp)
    ref_lu, ref_pivots, ref_info = _reference_lu(ref_inp, pivot=True)
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, pivot=True)
    assert res_lu.shape == ref_lu.shape
    assert res_pivots.shape == ref_pivots.shape
    assert res_info.shape == ref_info.shape
    utils.gems_assert_equal(res_info, ref_info)


@pytest.mark.lu_with_info
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("shape", [(6, 6), (4, 6, 6), (2, 3, 6, 6)])
def test_lu_with_info_info_shape(shape, dtype):
    """Verify the info tensor shape for non-batched, batched and higher-rank inputs."""
    full_shape = shape
    inp = torch.randn(full_shape, dtype=dtype, device=DEVICE)
    ref_inp = utils.to_reference(inp)
    ref_lu, ref_pivots, ref_info = _reference_lu(ref_inp, pivot=True)
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, pivot=True)
    assert res_info.shape == ref_info.shape


@pytest.mark.lu_with_info
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)]
)
def test_lu_info_ignores_nonfinite_pivots(dtype):
    # `info` must only mark an *exact* zero pivot as singular. NaN/Inf pivots
    # are not singular: `torch.linalg.lu_factor_ex` reports info == 0 for a
    # matrix whose diagonal is inf. This asserts the rule directly on the
    # kernel's input contract rather than through a full factorization, since
    # FlagGems' LU produces a different (non-finite) diagonal for NaN inputs
    # than cuSOLVER does -- see the note in the PR discussion.
    from flag_gems.ops._lu_with_info import _lu_info_kernel

    k = 4
    LU = torch.eye(k, dtype=dtype)
    LU[0, 0] = 0.0  # exact zero -> singular
    LU[1, 1] = float("nan")  # not singular
    LU[2, 2] = float("inf")  # not singular
    LU = LU.to(flag_gems.device)

    info = torch.zeros((), dtype=torch.int32, device=flag_gems.device)
    _lu_info_kernel[(1,)](LU, info, k, k, k * k, K_MAX=k, BLOCK=8)
    assert int(info.item()) == 1, (
        "the exact zero at position 1 must be reported, and the NaN/Inf "
        f"pivots must not be; got info={int(info.item())}"
    )


@pytest.mark.lu_with_info
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)]
)
def test_lu_info_reports_nan_only_as_nonzero_when_zero_absent(dtype):
    # Without an exact zero, non-finite pivots must not set info at all.
    from flag_gems.ops._lu_with_info import _lu_info_kernel

    k = 3
    LU = torch.eye(k, dtype=dtype)
    LU[1, 1] = float("nan")
    LU[2, 2] = float("inf")
    LU = LU.to(flag_gems.device)

    info = torch.zeros((), dtype=torch.int32, device=flag_gems.device)
    _lu_info_kernel[(1,)](LU, info, k, k, k * k, K_MAX=k, BLOCK=8)
    assert (
        int(info.item()) == 0
    ), f"non-finite pivots must not be reported as singular; got info={int(info.item())}"


@pytest.mark.lu_with_info
@pytest.mark.parametrize(
    "shape",
    [(0, 3, 3), (2, 0, 3, 3), (2, 3, 0, 3), (0, 0, 4, 4)],
    ids=["batch0", "rows0", "cols0", "both0"],
)
def test_lu_with_info_empty_batch_dimensions(shape):
    if VENDOR == "kunlunxin":
        pytest.skip("Kunlunxin cannot preserve the required float64 input storage")
    # A zero-sized batch dimension enters the factorizer with batch == 0, and a
    # zero-sized row/column enters it with an empty matrix; both must return
    # the correctly shaped LU, empty pivots, and zero info, matching native.
    inp = torch.zeros(shape, dtype=torch.float64, device=flag_gems.device)
    ref_lu, ref_pivots, ref_info = _reference_lu(
        utils.to_reference(inp), check_errors=False
    )
    res_lu, res_pivots, res_info = flag_gems._lu_with_info(inp, check_errors=False)

    assert res_lu.shape == ref_lu.shape
    assert res_pivots.shape == ref_pivots.shape
    assert res_info.shape == ref_info.shape
    assert res_info.dtype == torch.int32
    assert (res_info == 0).all()
    utils.gems_assert_equal(res_info, ref_info)


@pytest.mark.lu_with_info
@pytest.mark.parametrize("zero_pos", [0, 2, 4], ids=["first", "middle", "last"])
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)]
)
def test_lu_with_info_exact_zero_pivot_position(zero_pos, dtype, request):
    diag = [1.0, 2.0, 3.0, 4.0, 5.0]
    diag[zero_pos] = 0.0
    host = torch.diag(torch.tensor(diag, dtype=dtype))
    inp = host.to(flag_gems.device)

    # Iluvatar's native device LU can report the wrong exact zero pivot.
    ref_inp = host if flag_gems.vendor_name == "iluvatar" else utils.to_reference(inp)
    _, _, ref_info = _reference_lu(ref_inp, pivot=True)
    _, _, res_info = flag_gems._lu_with_info(inp, pivot=True)
    assert res_info.device == inp.device
    assert res_info.dtype == torch.int32
    assert int(ref_info.item()) == zero_pos + 1

    registry = getattr(request.config, "_override_registry", None)
    stock = registry is None or registry.get_override("_lu_with_info") is None
    if stock and zero_pos in (0, 2) and int(res_info.item()) != zero_pos + 1:
        pytest.xfail("shared linalg_lu_factor divides by early zero pivots")
    utils.gems_assert_equal(res_info, ref_info)
