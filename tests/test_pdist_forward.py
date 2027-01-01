import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Covers representative (N, M) pairs exercising different grid sizes and BLOCK_M widths.
PDIST_SHAPES = [
    (4, 8),
    (8, 16),
    (16, 32),
    (32, 64),
    (64, 128),
    (128, 256),
]


@pytest.mark.pdist_forward
@pytest.mark.parametrize("shape", PDIST_SHAPES)
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    p = 2.0
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
@pytest.mark.parametrize("shape", PDIST_SHAPES)
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward_p1(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    p = 1.0
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
@pytest.mark.parametrize("shape", PDIST_SHAPES)
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward_pinf(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # Native Ascend pdist can return all NaNs for finite inputs at p=inf.
    # CPU ATen provides the independent Chebyshev-distance reference.
    if ref_inp.device.type == "npu":
        ref_inp = ref_inp.cpu()
    p = float("inf")
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
@pytest.mark.parametrize("shape", PDIST_SHAPES)
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward_general_p(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    p = 3.0
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
@pytest.mark.parametrize("shape", PDIST_SHAPES + [(4, 2050)])
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward_p0(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randint(0, 3, shape, device=flag_gems.device).to(dtype)
    # Include identical rows to exercise zero-distance pairs alongside differing coordinates
    inp[1] = inp[0]
    ref_inp = utils.to_reference(inp)

    p = 0.0
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
def test_pdist_forward_p0_special_values():
    inp = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
            [9.0, 2.0, 3.0, 4.0],
            [9.0, 8.0, 3.0, 4.0],
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref_out = torch.ops.aten._pdist_forward(utils.to_reference(inp), 0.0)
    res_out = flag_gems._pdist_forward(inp, 0.0)
    utils.gems_assert_close(res_out, ref_out, torch.float32)

    nan_inp = torch.tensor(
        [[float("nan"), 1.0], [1.0, 1.0], [float("inf"), 1.0], [float("inf"), 1.0]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    # For p=0, pre-2.12 CUDA counts a NaN difference as one, unlike CPU.
    # Compare this case to the installed CUDA operator on CUDA.
    ref_input = nan_inp if nan_inp.device.type == "cuda" else nan_inp.cpu()
    ref_nan = utils.to_reference(torch.ops.aten._pdist_forward(ref_input, 0.0))
    res_nan = flag_gems._pdist_forward(nan_inp, 0.0)
    utils.gems_assert_equal(res_nan, ref_nan, equal_nan=True)
