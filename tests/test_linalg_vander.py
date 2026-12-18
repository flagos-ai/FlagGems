import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import _SKIP_FP64

COMPLEX_DTYPES = (
    [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
    if utils.complex_is_supported
    else []
)

# linalg_vander tests
VANDER_SHAPES = [
    (4,),  # 1D input
    (8,),  # 1D input
    (16,),  # 1D input
    (2, 4),  # 2D input (batch=2)
    (4, 8),  # 2D input (batch=4)
    (2, 3, 4),  # 3D input (batch=6)
]

# Use float32 only on metax since torch.linalg.vander doesn't support float16/bfloat16 there
if flag_gems.vendor_name == "metax":
    # torch.linalg.vander is not implemented for float16/bfloat16 on metax GPUs
    VANDER_DTYPES = [torch.float32]
else:
    VANDER_DTYPES = utils.ALL_FLOAT_DTYPES


def _make_complex_input(shape, dtype):
    if flag_gems.vendor_name in ("iluvatar", "ascend"):
        # Device Complex128 RNG can silently generate all-zero inputs.
        return torch.randn(shape, dtype=dtype, device="cpu").to(flag_gems.device)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _complex_reference_input(x):
    if flag_gems.vendor_name in ("iluvatar", "ascend"):
        # The native device reference can drop nonzero powers for complex128.
        return x.cpu()
    return utils.to_reference(x, False)


def _assert_vander_close(res_out, ref_out, dtype):
    # flag_gems.testing.RESOLUTION has no entry for complex128 (only complex32/64),
    # so bypass gems_assert_close for complex128 and compare via torch.testing
    # directly, mirroring the approach used by test_linalg_ldl_solve.
    if dtype == torch.complex128:
        res_out = utils.to_cpu(res_out, ref_out)
        torch.testing.assert_close(res_out, ref_out, atol=1e-7, rtol=1e-7)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.linalg_vander
@pytest.mark.parametrize("shape", VANDER_SHAPES)
@pytest.mark.parametrize("dtype", VANDER_DTYPES)
def test_linalg_vander(shape, dtype):
    # linalg_vander: input (*, n) -> output (*, n, N)
    # if N is not specified, N = n
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # torch.linalg.vander does not support float16/bfloat16 (CPU nor GPU),
    # so upcast the reference input via to_reference(..., True).
    ref_x = (
        utils.to_reference(x, True)
        if dtype in [torch.float16, torch.bfloat16]
        else utils.to_reference(x, False)
    )
    ref_out = torch.linalg.vander(ref_x)

    res_out = flag_gems.linalg_vander(x)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.linalg_vander
@pytest.mark.parametrize("shape", VANDER_SHAPES)
@pytest.mark.parametrize("N", [2, 3, 4, 8])
@pytest.mark.parametrize("dtype", VANDER_DTYPES)
def test_linalg_vander_with_N(shape, N, dtype):
    # Test with explicit N parameter
    # N is the number of columns in the Vandermonde matrix (shape (*, n, N)).
    # torch.linalg.vander supports any N >= 1, independent of input dimension n,
    # and the Triton kernel also handles N > n correctly via flat indexing.
    # N values that exceed shape[-1] produce rectangular matrices with more
    # columns than input elements, which is valid and tested here.

    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # torch.linalg.vander does not support float16/bfloat16 (CPU nor GPU),
    # so upcast the reference input via to_reference(..., True).
    ref_x = (
        utils.to_reference(x, True)
        if dtype in [torch.float16, torch.bfloat16]
        else utils.to_reference(x, False)
    )
    ref_out = torch.linalg.vander(ref_x, N=N)

    res_out = flag_gems.linalg_vander(x, N=N)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.linalg_vander
@pytest.mark.parametrize("shape", VANDER_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend torch.randn does not support complex input dtypes",
)
def test_linalg_vander_complex(shape, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        pytest.skip("Kunlunxin native complex vander is not implemented")
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU native aten torch.linalg.vander complex64 reference "
            "aborts (RC=250); use --ref cpu"
        )
    # Complex dtype coverage: torch.linalg.vander supports complex inputs.
    # No upcast is needed because the reference supports complex natively.
    x = _make_complex_input(shape, dtype)
    ref_x = _complex_reference_input(x)

    ref_out = torch.linalg.vander(ref_x)

    res_out = flag_gems.linalg_vander(x)

    assert res_out.device == x.device
    assert res_out.dtype == x.dtype
    _assert_vander_close(res_out, ref_out, dtype)


@pytest.mark.linalg_vander
@pytest.mark.parametrize("shape", VANDER_SHAPES)
@pytest.mark.parametrize("N", [2, 3, 4, 8])
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend torch.randn does not support complex input dtypes",
)
def test_linalg_vander_with_N_complex(shape, N, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        pytest.skip("Kunlunxin native complex vander is not implemented")
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU native aten torch.linalg.vander complex64 reference "
            "aborts (RC=250); use --ref cpu"
        )
    # Test complex dtype with explicit N parameter.
    x = _make_complex_input(shape, dtype)
    ref_x = _complex_reference_input(x)

    ref_out = torch.linalg.vander(ref_x, N=N)

    res_out = flag_gems.linalg_vander(x, N=N)

    assert res_out.device == x.device
    assert res_out.dtype == x.dtype
    _assert_vander_close(res_out, ref_out, dtype)


@pytest.mark.linalg_vander
@pytest.mark.parametrize("dtype", VANDER_DTYPES)
def test_linalg_vander_strided_input(dtype):
    raw = torch.tensor(
        [1.0, 99.0, 2.0, 99.0, 3.0, 99.0], dtype=dtype, device=flag_gems.device
    )
    x = raw[::2]
    assert not x.is_contiguous()

    ref_x = utils.to_reference(x, False)
    ref_out = torch.linalg.vander(ref_x, N=3)
    res_out = flag_gems.linalg_vander(x, N=3)

    utils.gems_assert_close(res_out, ref_out, dtype)
