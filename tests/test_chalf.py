import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = utils._SKIP_COMPLEX


@pytest.mark.chalf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    # Compare via view_as_real (complex32 -> float16 pairs). Leave ref_out on the
    # reference device so gems_assert_close's TO_CPU handling stays consistent.
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
# Small representative shapes covering 1D/2D/3D + a large 2D case for the complex path.
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4), (1024, 1024)])
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_chalf_complex(shape, dtype):
    if dtype == torch.complex32 and flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: torch.Tensor.to(complex32) aborts the process on this "
            "backend, so a complex32 input cannot be constructed"
        )

    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    res_inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_chalf_real_low_precision(shape, dtype):
    # Native chalf accepts int8/uint8/fp8 real inputs and always yields
    # complex32, so the reference path here is the native one.
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            res_inp = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            res_inp = torch.randint(
                -100, 100, shape, dtype=dtype, device=flag_gems.device
            )
    else:
        res_inp = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-2, 2)
            .to(dtype)
        )
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )
