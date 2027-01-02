import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Dedicated shapes that exercise squeeze_copy semantics (removing size-1
# dimensions). The generic POINTWISE_SHAPES only has one case that actually
# triggers a squeeze, so these explicitly cover interleaved/leading/trailing
# size-1 dims as well as the no-op copy and 0-d scalar cases.
SQUEEZE_COPY_SHAPES = [
    (),  # 0-d scalar, nothing to squeeze
    (1,),  # all size-1 dims -> 0-d
    (1, 3, 1, 4),  # interleaved size-1 dims -> (3, 4)
    (1, 1, 5),  # leading size-1 dims -> (5,)
    (8, 1, 1),  # trailing size-1 dims -> (8,)
    (1024, 1024),  # no size-1 dim, no-op copy
]


@pytest.mark.squeeze_copy
@pytest.mark.parametrize("shape", SQUEEZE_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_squeeze_copy(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.squeeze_copy(ref_inp)
    res_out = flag_gems.squeeze_copy(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.squeeze_copy
@pytest.mark.parametrize("shape", SQUEEZE_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_squeeze_copy_small_int(shape, dtype):
    # squeeze_copy is a pure copy: ATen implements it for every dtype,
    # including int8/uint8, and the result keeps the input dtype.
    inp = torch.randint(
        -128, 128, shape, dtype=torch.int32, device=flag_gems.device
    ).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.squeeze_copy(ref_inp)
    res_out = flag_gems.squeeze_copy(inp)

    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.squeeze_copy
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_squeeze_copy_float8(dtype):
    # ATen implements squeeze_copy for float8 on CPU; on CUDA the FlagGems
    # kernel is byte-exact against the fp32 upcast round-trip of the input.
    inp = (
        torch.empty((32, 1, 17), dtype=torch.float32, device=flag_gems.device)
        .uniform_(-2.0, 2.0)
        .to(dtype)
    )

    res_out = flag_gems.squeeze_copy(inp)

    assert res_out.dtype == dtype
    ref_out = utils.to_reference(inp.float()).squeeze().to(dtype)
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)
