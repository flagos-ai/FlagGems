import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
if flag_gems.vendor_name == "ascend":
    DTYPES = [torch.float32]
elif flag_gems.runtime.device.support_fp64:
    DTYPES = [torch.float32] if QUICK_MODE else (utils.FLOAT_DTYPES + [torch.float64])
else:
    DTYPES = [torch.float32] if QUICK_MODE else utils.FLOAT_DTYPES

_SEED = 0

_KLX_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="kunlunxin linalg_matrix_norm kernel regression test",
)

# Dispatch boundary shapes + key sizes
_SHAPES_2D = [
    (8, 1),
    (1, 8),
    (2, 5),
    (2, 128),
    (128, 2),
    (2, 2048),
    (2048, 2),
    (3, 4),
    (5, 3),
    (16, 16),
    (4, 64),
    (16, 64),
    (256, 16),
    (32, 32),
    (32, 128),
    (128, 64),
    (256, 256),
    (512, 512),
    (512, 32),
    (256, 1024),
    (1024, 256),
    (2, 256),
    (256, 2),
    (8, 256),
    (16, 256),
    (256, 16),
    (1024, 64),
    (128, 1024),
    (1024, 384),
    (1024, 512),
]

_SHAPES_BATCH = [
    (3, 8, 8),
    (4, 32, 64),
    (8, 64, 128),
    (16, 2, 256),
    (2, 128, 512),
    (4, 4, 64, 64),
    (2, 5, 1),
    (8, 4, 32, 32),
    (16, 2, 16),
    (32, 16, 2),
    (32, 2, 2),
    (32, 8, 8),
    (16, 2, 2048),
]

if QUICK_MODE:
    _SHAPES_2D = [(8, 8), (4, 4), (3, 4), (8, 1), (2, 128)]
    _SHAPES_BATCH = [(3, 8, 8), (4, 32, 64), (16, 2, 2048)]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_input(shape, dtype, device):
    g = torch.Generator(device=device)
    g.manual_seed(_SEED)
    return torch.randn(shape, dtype=dtype, generator=g, device=device)


def _is_svd(ord):
    return ord == "nuc" if isinstance(ord, str) else abs(float(ord)) == 2


def _skip_non_svd_on_ascend(ord):
    """Ascend: non-SVD ords (1/-1/inf/-inf/fro) crash/hang CANN native.
    Only SVD-based ords (2, -2, nuc) are available via pure Triton kernels."""
    if flag_gems.vendor_name == "ascend" and not _is_svd(ord):
        pytest.skip("non-SVD ord crashes CANN native on Ascend")


def _svd_ok(shape):
    k, rows = min(shape[-2], shape[-1]), max(shape[-2], shape[-1])
    return k >= 2 and k <= 512 and rows <= 2048


def _svd_dtype_ok(dtype):
    """torch does not support fp16/bf16 SVD."""
    return dtype not in (torch.float16, torch.bfloat16)


def _reduce_dim(shape, ord):
    return min(shape[-2], shape[-1]) if (isinstance(ord, str) and ord == "nuc") else 1


def _get_atol(dtype, ord):
    from .conftest import TO_CPU

    if flag_gems.vendor_name == "iluvatar" and _is_svd(ord):
        return 2e-3  # same as test_svd.py
    if flag_gems.vendor_name == "metax" and not TO_CPU and _is_svd(ord):
        return 2e-3  # same as test_svd.py
    if flag_gems.vendor_name == "thead" and _is_svd(ord):
        return 2e-3  # same as test_svd.py
    if flag_gems.vendor_name == "hygon" and _is_svd(ord):
        return 2e-3  # same as test_svd.py
    return 1e-4


def _compute_ref(A, ord, dim=(-2, -1), keepdim=False, dtype=None):
    from .conftest import TO_CPU

    ref = utils.to_reference(A)
    if _is_svd(ord):
        k = min(A.shape[-2], A.shape[-1])
        if k >= 64 or flag_gems.vendor_name in ("ascend", "iluvatar"):
            # Use CPU fp64 as gold standard for k >= 64: cuSOLVER GESDD
            # on GPU uses fp32 accumulation for fp32 inputs, so the
            # nuclear norm (sum of k singular values) accumulates k×ε
            # error.  For k=128 this is ~0.04 absolute—larger than the
            # FlagGems Triton result (which uses fp64 internally).
            # CPU LAPACK also uses fp64 internally and is the gold
            # standard for both fp32 and fp64 inputs.
            #
            # Ascend: CANN native matrix_norm for SVD-based ords goes
            # through the op-compile path (SetPrecisionMode →
            # AclSetCompileopt), which fails to initialize on CI runners
            # whose CANN python adapter cannot import the `decorator`
            # module (EC0010, ACL error 500001).  CANN native linalg is
            # unreliable on Ascend anyway (see _skip_non_svd_on_ascend),
            # so always compute the SVD reference on CPU there.
            ref = ref.cpu().double()
            result = torch.linalg.matrix_norm(ref, ord, dim, keepdim=keepdim)
            # Narrow to the requested dtype after the fp64 computation:
            # matrix_norm(..., dtype=fp32) on a fp64 input is rejected by
            # torch (narrowing is not implicit), and computing in fp64 first
            # is strictly more accurate than torch's own fp32 reference.
            if dtype is not None:
                result = result.to(dtype=dtype)
            if not TO_CPU:
                # Cast on the CPU first, then do a pure device copy: torch_npu
                # 2.x cannot handle fp64 sources in its .to() conversion kernel
                # and warns "Device do not support double dtype now, dtype cast
                # replace with float" (ToKernelNpu.cpp). Keeping the dtype cast
                # on the CPU side means no fp64 tensor ever reaches the NPU.
                result = result.to(dtype=dtype if dtype is not None else A.dtype).to(
                    A.device
                )
            return result
    # Kunlunxin device torch.linalg.matrix_norm hangs (no completion / device
    # error 299) when dim selects dimensions other than the trailing matrix
    # pair, e.g. shape (3, 8, 8) with dim=(0, 2) in the default reference
    # mode.  Compute this reference on CPU in the same dtype and move it back
    # to the device so the default comparison contract is preserved.
    if (
        not TO_CPU
        and flag_gems.vendor_name == "kunlunxin"
        and not _is_svd(ord)
        and (
            A.numel() == 0 or tuple(d % A.ndim for d in dim) != (A.ndim - 2, A.ndim - 1)
        )
    ):
        return torch.linalg.matrix_norm(
            ref.cpu(), ord, dim, keepdim=keepdim, dtype=dtype
        ).to(A.device)
    # For non-SVD ords with --ref cpu: upcast to fp64 so the reference uses
    # accurate accumulation.  PyTorch CPU linalg.matrix_norm for fp32 input
    # uses fp32 summation; FlagGems uses fp64 accumulation (_use_fp64_acc)
    # on fp64-capable backends, so the GPU result is more accurate than the
    # fp32 CPU reference.  For large reductions (e.g. -inf summing 2048
    # |A[i,j]| values) the CPU fp32 error (~1.5e-6 relative) can exceed the
    # fp32 rtol and cause false-positive failures.  fro additionally has the
    # ~2e-3-after-sqrt squared-sum error.
    if TO_CPU and not _is_svd(ord):
        ref = ref.double()
        if dtype is not None and dtype != ref.dtype:
            result = torch.linalg.matrix_norm(ref, ord, dim, keepdim=keepdim)
            result = result.to(dtype=dtype)
            if not TO_CPU:
                result = result.to(device=A.device)
            return result
    return torch.linalg.matrix_norm(ref, ord, dim, keepdim=keepdim, dtype=dtype)


def _call_op(A, ord, dim=(-2, -1), keepdim=False, dtype=None):
    res_out = flag_gems.linalg_matrix_norm(
        A, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype
    )
    return res_out


# ===========================================================================
# 2D — all ords × all shapes  (dtype outer → output grouped by dtype)
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "ord", [2, -2, 1, -1, float("inf"), float("-inf"), "fro", "nuc"]
)
@pytest.mark.parametrize("shape", _SHAPES_2D)
def test_2d(dtype, ord, shape):
    _skip_non_svd_on_ascend(ord)
    if _is_svd(ord) and not _svd_dtype_ok(dtype):
        pytest.skip("torch does not support fp16/bf16 SVD")
    if _is_svd(ord) and not _svd_ok(shape):
        pytest.skip("SVD shape out of range")
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord)
    res = _call_op(A, ord)
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# 2D — keepdim
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("ord", [2, 1, float("inf"), "fro", "nuc"])
@pytest.mark.parametrize(
    "shape", [(3, 4), (8, 8), (3, 8, 8)]
)  # (3, 8, 8): batched keepdim
def test_2d_keepdim(dtype, ord, shape, keepdim):
    _skip_non_svd_on_ascend(ord)
    if _is_svd(ord) and not _svd_dtype_ok(dtype):
        pytest.skip("torch does not support fp16/bf16 SVD")
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, keepdim=keepdim)
    res = _call_op(A, ord, keepdim=keepdim)
    assert res.shape == ref.shape, f"{res.shape} vs {ref.shape}"
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# Batched — all ords × dims  (default dim = (-2, -1))
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "ord", [2, -2, 1, -1, float("inf"), float("-inf"), "fro", "nuc"]
)
@pytest.mark.parametrize("shape", _SHAPES_BATCH)
def test_batch(dtype, ord, shape):
    _skip_non_svd_on_ascend(ord)
    dim = (-2, -1)
    if _is_svd(ord):
        if not _svd_dtype_ok(dtype):
            pytest.skip("torch does not support fp16/bf16 SVD")
        mk, mr = min(shape[-2], shape[-1]), max(shape[-2], shape[-1])
        if not (mk >= 2 and mk <= 512 and mr <= 2048):
            pytest.skip("SVD shape out of range")
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, dim=dim)
    res = _call_op(A, ord, dim=dim)
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# Batched — non-default dims (non-SVD ords, single dtype)
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dim", [(0, 2), (-3, -1)])
@pytest.mark.parametrize("ord", [1, float("inf"), "fro"])
@pytest.mark.parametrize("shape", [(3, 8, 8), (2, 3, 4, 5)])
def test_batch_nondefault_dim(dim, ord, shape):
    _skip_non_svd_on_ascend(ord)
    dw = tuple(d % len(shape) for d in dim)
    if dw[0] == dw[1]:
        pytest.skip("identical dims")
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, dim=dim)
    res = _call_op(A, ord, dim=dim)
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# dtype= parameter (output dtype / upcast computation)
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("ord", [2, 1, "fro"])
def test_dtype_param(ord):
    """dtype= upcasts the computation/output.  fp64 output is exercised only
    on fp64-capable backends (ascend/iluvatar/kunlunxin lack an fp64 compute
    path)."""
    _skip_non_svd_on_ascend(ord)
    A = _make_input((3, 4), torch.float32, flag_gems.device)
    out_dtype = (
        torch.float32
        # The backend of ASCEND, iluvatar and kunlunxin do not support f64
        if flag_gems.vendor_name in ("ascend", "iluvatar", "kunlunxin")
        else torch.float64
    )
    ref = _compute_ref(A, ord, dtype=out_dtype)
    res = _call_op(A, ord, dtype=out_dtype)
    assert res.dtype == out_dtype, f"{res.dtype} vs {out_dtype}"
    utils.gems_assert_close(
        res,
        ref,
        out_dtype,
        reduce_dim=_reduce_dim((3, 4), ord) if _is_svd(ord) else 1,
        atol=_get_atol(torch.float32, ord),
    )


# ===========================================================================
# Edge shapes
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ord", [2, -2, 1, "fro", "nuc"])
@pytest.mark.parametrize("shape", [(2, 2), (2, 8), (8, 1), (64, 1), (2, 4, 4)])
def test_edge(dtype, ord, shape):
    _skip_non_svd_on_ascend(ord)
    if _is_svd(ord) and not _svd_dtype_ok(dtype):
        pytest.skip("torch svd does not support fp16/bf16 SVD")
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, dim=(-2, -1))
    res = _call_op(A, ord, dim=(-2, -1))
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# Large matrix stress  (non-SVD, float32 only)
# ===========================================================================


@pytest.mark.linalg_matrix_norm
@pytest.mark.skipif(QUICK_MODE, reason="large matrices; skipped in quick mode")
@pytest.mark.parametrize("ord", [1, float("inf"), "fro"])
@pytest.mark.parametrize("shape", [(128, 256), (512, 512), (1024, 64)])
def test_large(ord, shape):
    _skip_non_svd_on_ascend(ord)
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, (-2, -1))
    res = _call_op(A, ord, dim=(-2, -1))
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# Kunlunxin kernel regression tests (review follow-ups)
# ===========================================================================


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("shape", [(2, 10240), (4, 16384)])
@pytest.mark.parametrize("ord", [1, -1])
def test_large_n_col_norm_kunlunxin(ord, shape):
    """Column reductions with pn = ceil(N / bn) > 64 must not drop blocks."""
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, (-2, -1))
    res = _call_op(A, ord, dim=(-2, -1))
    utils.gems_assert_close(res, ref, dtype, reduce_dim=1, atol=_get_atol(dtype, ord))


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("shape", [(64, 32, 32), (1024, 32, 32)])
def test_large_batch_fro_kunlunxin(shape):
    """Large-batch fro uses the packed kernel with a bounded BG accumulator."""
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, "fro", (-2, -1))
    res = _call_op(A, "fro", dim=(-2, -1))
    utils.gems_assert_close(res, ref, dtype, reduce_dim=1, atol=_get_atol(dtype, "fro"))


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape", [(0, 4, 8), (2, 0, 4, 8)])
@pytest.mark.parametrize("ord", [1, -1, float("inf"), float("-inf"), "fro"])
def test_empty_batch_kunlunxin(ord, shape, keepdim):
    """Empty batch must return an empty result without dividing by B."""
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, keepdim=keepdim)
    res = _call_op(A, ord, keepdim=keepdim)
    assert res.shape == ref.shape, f"{res.shape} vs {ref.shape}"
    assert res.dtype == dtype
    utils.gems_assert_close(res, ref, dtype, reduce_dim=1, atol=_get_atol(dtype, ord))


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("dim", [(2, 3), (1, 3)])
@pytest.mark.parametrize("ord", [1, -1, float("inf"), float("-inf"), "fro"])
def test_noncontiguous_permuted_dim_kunlunxin(ord, dim):
    """Non-contiguous sliced/permuted input with trailing and non-trailing dims."""
    dtype = torch.float32
    base = _make_input((2, 3, 4, 6), dtype, flag_gems.device)
    A = base[:, ::2, :, :].permute(0, 2, 1, 3)
    ref = _compute_ref(A, ord, dim=dim)
    res = _call_op(A, ord, dim=dim)
    utils.gems_assert_close(res, ref, dtype, reduce_dim=1, atol=_get_atol(dtype, ord))


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("ord", [2, -2, "nuc"])
def test_high_rank_noncontiguous_kunlunxin(ord):
    """>5-D non-contiguous views must not fall back to the stalling tle_copy."""
    dtype = torch.float32
    base = _make_input((2, 3, 2, 2, 2, 16), dtype, flag_gems.device)
    # Non-uniform leading strides (per-batch offsets) and sliced last dim
    # (uniform leading strides): both >5-D paths in _native_contiguous.
    inputs = [
        base.permute(0, 2, 1, 3, 4, 5),
        _make_input((2, 3, 2, 2, 2, 16), dtype, flag_gems.device)[..., ::2],
    ]
    for A in inputs:
        assert not A.is_contiguous()
        ref = _compute_ref(A, ord, dim=(-2, -1))
        res = _call_op(A, ord, dim=(-2, -1))
        utils.gems_assert_close(
            res,
            ref,
            dtype,
            reduce_dim=_reduce_dim(A.shape, ord),
            atol=_get_atol(dtype, ord),
        )


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("shape", [(2, 2048), (4, 2, 128)])
@pytest.mark.parametrize("ord", [2, -2, "nuc"])
def test_rank2_ord_kunlunxin(ord, shape):
    """Closed-form rank-2 SVD path for ord=2/-2/nuc."""
    dtype = torch.float32
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, (-2, -1))
    res = _call_op(A, ord, dim=(-2, -1))
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord),
        atol=_get_atol(dtype, ord),
    )


# ===========================================================================
# Error paths
# ===========================================================================


@pytest.mark.linalg_matrix_norm
def test_1d_rejected():
    A = torch.randn(5, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.linalg_matrix_norm(A)


@pytest.mark.linalg_matrix_norm
def test_same_dim_rejected():
    A = torch.randn(3, 4, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.linalg_matrix_norm(A, 2, (0, 0))


@pytest.mark.linalg_matrix_norm
def test_unsupported_ord_rejected():
    A = torch.randn(3, 4, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.linalg_matrix_norm(A, 3)


# ===========================================================================
# Out variant — torch.linalg.matrix_norm(..., out=) must route to the
# flag_gems linalg_matrix_norm_out impl (numeric ord → linalg_matrix_norm.out,
# string ord → linalg_matrix_norm.str_ord_out), write into and return the
# exact pre-allocated tensor (mirrors the lu_factor out tests).
# ===========================================================================


def _expected_matrix_norm_out_shape(A, keepdim):
    """Shape torch produces for linalg_matrix_norm over the trailing two dims."""
    if keepdim:
        return (*A.shape[:-2], 1, 1)
    return A.shape[:-2]


@pytest.mark.linalg_matrix_norm_out
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("ord", [2, -2, 1, "fro", "nuc"])
@pytest.mark.parametrize("shape", [(3, 4), (8, 8), (2, 3, 4, 4)])
def test_out(shape, dtype, ord, keepdim):
    _skip_non_svd_on_ascend(ord)
    if _is_svd(ord) and not _svd_dtype_ok(dtype):
        pytest.skip("torch does not support fp16/bf16 SVD")
    A = _make_input(shape, dtype, flag_gems.device)
    ref = _compute_ref(A, ord, keepdim=keepdim)

    # out dtype equals the computed result dtype: when dtype=None the result
    # keeps A's dtype (SVD fp16/bf16 inputs are skipped above).
    res_out = torch.empty(
        _expected_matrix_norm_out_shape(A, keepdim),
        dtype=A.dtype,
        device=A.device,
    )
    res = flag_gems.linalg_matrix_norm(A, ord, keepdim=keepdim, out=res_out)

    assert res is res_out, "out variant must return the pre-allocated tensor"
    assert res.shape == ref.shape, f"{res.shape} vs {ref.shape}"
    utils.gems_assert_close(
        res,
        ref,
        dtype,
        reduce_dim=_reduce_dim(shape, ord) if _is_svd(ord) else 1,
        atol=_get_atol(dtype, ord),
    )


@_KLX_ONLY
@pytest.mark.linalg_matrix_norm
@pytest.mark.parametrize("length", [2, 3])
@pytest.mark.parametrize("transpose", [False, True])
def test_klx_small_singular_value(length, transpose):
    a = torch.zeros((2, length), dtype=torch.float32)
    a[:, 0] = 4096.0
    a[1, 1] = 1.0
    if transpose:
        a = a.t().contiguous()
    expected = torch.linalg.matrix_norm(a, ord=-2)
    result = flag_gems.linalg_matrix_norm(a.to(flag_gems.device), -2)
    utils.gems_assert_close(result.cpu(), expected, torch.float32)


@pytest.mark.linalg_matrix_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="KLX rank-two and empty reductions"
)
@pytest.mark.parametrize("shape", [(2, 2), (2, 3), (3, 2), (4, 0), (0, 4), (0, 0)])
@pytest.mark.parametrize(
    "order", ["fro", "nuc", 1, -1, 2, -2, float("inf"), -float("inf")]
)
def test_klx_matrix_norm_scale_empty(shape, order):
    x = torch.zeros((2, *shape))
    if x.numel():
        x[0, 0, 0] = 2e10
        x[0, 1, 1] = 1e10
    # Only singular-value orders exercise the rank-two kernels.
    y = x.to(flag_gems.device)
    try:
        ref = torch.linalg.matrix_norm(x, ord=order)
    except (IndexError, RuntimeError) as e:
        with pytest.raises(type(e)):
            flag_gems.linalg_matrix_norm(y, ord=order)
    else:
        utils.gems_assert_close(
            flag_gems.linalg_matrix_norm(y, ord=order), ref, x.dtype
        )
