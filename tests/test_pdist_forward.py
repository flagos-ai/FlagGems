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
@pytest.mark.parametrize("shape", PDIST_SHAPES)
# _pdist_forward only supports float32 in the reference implementation
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pdist_forward_p0(shape, dtype):
    if shape[0] < 2:
        pytest.skip("pdist requires at least 2 rows")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    p = 0.0
    ref_out = torch.ops.aten._pdist_forward(ref_inp, p)
    res_out = flag_gems._pdist_forward(inp, p)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.pdist_forward
def test_pdist_forward_p0_edge_cases():
    # Identical rows (0), 1 differing coordinate (previously NaN), >=2 differing (previously +inf)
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

    # Multi-block column width (M > 1024) with partial matches
    inp_wide = torch.randint(0, 3, (4, 1500), device=flag_gems.device).to(torch.float32)
    ref_wide = torch.ops.aten._pdist_forward(utils.to_reference(inp_wide), 0.0)
    res_wide = flag_gems._pdist_forward(inp_wide, 0.0)
    utils.gems_assert_close(res_wide, ref_wide, torch.float32)

    # Signed zero, inf, and NaN semantics match ATen
    inp_special = torch.tensor(
        [
            [0.0, 1.0, float("inf"), 2.0],
            [-0.0, 1.0, 0.0, 2.0],
            [0.0, 1.0, float("inf"), float("nan")],
            [0.0, 1.0, -float("inf"), 2.0],
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref_special = torch.ops.aten._pdist_forward(utils.to_reference(inp_special), 0.0)
    res_special = flag_gems._pdist_forward(inp_special, 0.0)
    utils.gems_assert_close(res_special, ref_special, torch.float32, equal_nan=True)
