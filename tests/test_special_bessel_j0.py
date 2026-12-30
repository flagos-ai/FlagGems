import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# torch.special.bessel_j0 supports float32 and float64. On the Kunlunxin XPU
# backend a float64 request is silently downgraded to float32, so it can never
# match a true-fp64 reference; skip fp64 on that backend only. Every other
# vendor keeps running float64 exactly as before.
_SKIP_FP64_ON_KUNLUNXIN = pytest.mark.skipif(
    flag_gems.runtime.device.vendor_name in ("kunlunxin", "enflame"),
    reason=(
        "Kunlunxin XPU has no real float64 (silently downgraded to float32); "
        "enflame/GCU does not support FP64/FP4/COMPLEX128"
    ),
)
FLOAT_DTYPES = [
    torch.float32,
    pytest.param(torch.float64, marks=_SKIP_FP64_ON_KUNLUNXIN),
]

# Pointwise shapes covering small, medium, and batched 2D tensors
POINTWISE_SHAPES = [(128,), (512, 256), (2, 128, 128)]

# Ascend: BiShengHIR ub overflow on large shapes — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_bessel_j0 ub overflow on Ascend (BiShengHIR tiling)",
)


@pytest.mark.special_bessel_j0
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_special_bessel_j0(shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("backend declares no fp64 support; float64 unavailable")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.bessel_j0(ref_inp)
    res_out = flag_gems.special_bessel_j0(inp)
    assert res_out.device == inp.device
    assert res_out.dtype == inp.dtype
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, dtype)
