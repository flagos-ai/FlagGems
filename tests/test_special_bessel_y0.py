import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# torch.special.bessel_y0 supports float32 and float64
FLOAT_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])
# Pointwise shapes covering small, medium, and batched 2D tensors
POINTWISE_SHAPES = [(128,), (512, 256), (2, 128, 128)]

# Ascend: BiShengHIR ub overflow on large shapes — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_bessel_y0 ub overflow on Ascend (BiShengHIR tiling)",
)


@pytest.mark.special_bessel_y0
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_special_bessel_y0(shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("float64 is not supported by this device")
    # bessel_y0 requires positive inputs (returns NaN for negative values)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).abs() + 0.1
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.bessel_y0(ref_inp)
    res_out = flag_gems.special_bessel_y0(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# bessel_y0 requires positive inputs (returns NaN for negative values), so
# the int grid is [0, 20].
# (Ascend gate reused from the main test above.)


@pytest.mark.special_bessel_y0
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_bessel_y0_small_int(shape, dtype):
    inp = torch.randint(0, 21, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.bessel_y0(ref_inp)
    res_out = flag_gems.special_bessel_y0(inp)
    assert res_out.dtype == torch.float32
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no bessel_y0 CUDA kernel for float8; the FlagGems wrapper rejects
# fp8 input the same way (contract matching special_psi).
@pytest.mark.special_bessel_y0
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_bessel_y0_rejects_fp8(dtype):
    inp = torch.randn(8, dtype=torch.float32, device=flag_gems.device).abs() + 0.1
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.special_bessel_y0(inp.to(dtype))
