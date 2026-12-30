import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# special.bessel_y1 only supports float32/float64; float16/bf16 raise RuntimeError.
# On the Kunlunxin XPU backend a float64 request is silently downgraded to float32,
# so it can never match a true-fp64 reference; skip fp64 on that backend only.
# Every other vendor keeps running float64 exactly as before.
_SKIP_FP64_ON_KUNLUNXIN = pytest.mark.skipif(
    flag_gems.runtime.device.vendor_name in ("kunlunxin", "enflame"),
    reason=(
        "Kunlunxin XPU has no real float64 (silently downgraded to float32); "
        "enflame/GCU does not support FP64/FP4/COMPLEX128"
    ),
)
_FLOAT_DTYPES = [
    torch.float32,
    pytest.param(torch.float64, marks=_SKIP_FP64_ON_KUNLUNXIN),
]

# Ascend: BiShengHIR ub overflow on large shapes — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_bessel_y1 ub overflow on Ascend (BiShengHIR tiling)",
)


@pytest.mark.special_bessel_y1
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_special_bessel_y1(shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("Skipping fp64 test on platform without fp64 support")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # MetaX's native bessel_y1 kernel exceeds the configured private memory limit.
    use_cpu_oracle = flag_gems.vendor_name == "metax"
    if use_cpu_oracle:
        ref_inp = ref_inp.cpu()
    ref_out = torch.special.bessel_y1(ref_inp)
    res_out = flag_gems.special_bessel_y1(inp)
    assert res_out.device == inp.device
    if use_cpu_oracle:
        res_out = res_out.cpu()

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# bessel_y1 requires positive inputs (returns NaN for negative values), so
# the int grid is [0, 20].
# (Ascend gate reused from the main test above.)


@pytest.mark.special_bessel_y1
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_bessel_y1_small_int(shape, dtype):
    inp = torch.randint(0, 21, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.bessel_y1(ref_inp)
    res_out = flag_gems.special_bessel_y1(inp)
    assert res_out.dtype == torch.float32
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# ATen has no bessel_y1 CUDA kernel for float8; the FlagGems wrapper rejects
# fp8 input the same way (contract matching special_psi).
@pytest.mark.special_bessel_y1
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_bessel_y1_rejects_fp8(dtype):
    inp = torch.randn(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.special_bessel_y1(inp.to(dtype))
