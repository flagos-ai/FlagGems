import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.isposinf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_isposinf(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = torch.masked_fill(inp, inp > 1.0, float("inf"))
    inp = torch.masked_fill(inp, inp < -1.0, -float("inf"))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.isposinf(ref_inp)
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_isposinf_int(shape, dtype):
    # Integer dtypes can never hold inf, so the result is all-False; ATen
    # accepts them and the gems kernel matches.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "native torch.isposinf aborts (SIGABRT) on int8/uint8 GCU device "
            "tensors; the device reference is unavailable on this backend"
        )
    low = 0 if dtype is torch.uint8 else -100
    inp = torch.randint(low, 101, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_isposinf_fp8(dtype):
    # ATen raises NotImplementedError for fp8 isposinf on this torch build, so
    # the expectation is written out manually: e5m2 carries real infinities and
    # e4m3fn has none (its range saturates to NaN). The gems kernel handles
    # both, matching the IEEE sign/isinf definition.
    if dtype is torch.float8_e5m2:
        inp = torch.tensor(
            [float("inf"), 1.0, float("-inf"), 0.0],
            dtype=dtype,
            device=flag_gems.device,
        )
        expected = [True, False, False, False]
    else:
        inp = torch.tensor([1.5, -2.0, 0.0], dtype=dtype, device=flag_gems.device)
        expected = [False, False, False]

    res_out = flag_gems.isposinf(inp)
    assert res_out.dtype is torch.bool
    assert res_out.tolist() == expected
