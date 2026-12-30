import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _reference_inputs(x, n):
    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin advertises no fp64, so utils.to_reference(..., upcast=True)
        # keeps float32 unless --ref cpu is used. PyTorch's float32
        # implementation returns wrong values for some x near 1 (e.g.
        # x = 0.9999999403953552 gives +1/-1/+1 for n = 8/9/10 instead of
        # 17/19/21), while the float64 CPU reference matches the kernel.
        # Compute that float64 CPU reference here, matching --ref cpu.
        return x.cpu().to(torch.float64), n.cpu().to(torch.float64)
    return utils.to_reference(x, True), utils.to_reference(n, True)


# TODO: Reference GitHub issue for multi-backend support
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "thead", "enflame", "kunlunxin"),
    reason="Only nvidia, thead, enflame and kunlunxin backends support this op",
)
@pytest.mark.special_shifted_chebyshev_polynomial_w
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# PyTorch reference only supports float32 for this operator
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_shifted_chebyshev_polynomial_w(shape, dtype):
    # x: the values to evaluate the polynomial at
    # n: the degree of the shifted Chebyshev polynomial
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # Cover full supported range n ∈ [0, 10]
    inp2 = torch.randint(0, 11, shape, dtype=torch.int32, device=flag_gems.device)

    ref_inp1, ref_inp2 = _reference_inputs(inp1, inp2)

    ref_out = torch.special.shifted_chebyshev_polynomial_w(ref_inp1, ref_inp2)
    res_out = flag_gems.special_shifted_chebyshev_polynomial_w(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Regression test for the Kunlunxin kernel's non-finite input handling",
)
@pytest.mark.special_shifted_chebyshev_polynomial_w
def test_special_shifted_chebyshev_polynomial_w_non_finite():
    # W_0 and the n < 0 arm must stay 1.0/0.0 even when x is non-finite;
    # deriving them from `x * 0` turned +/-inf and NaN into NaN.
    x = torch.tensor(
        [float("inf"), float("-inf"), float("nan")] * 2,
        dtype=torch.float32,
        device=flag_gems.device,
    )
    n = torch.tensor([0, 0, 0, -1, -1, -1], dtype=torch.int32, device=flag_gems.device)

    ref_inp1, ref_inp2 = _reference_inputs(x, n)
    ref_out = torch.special.shifted_chebyshev_polynomial_w(ref_inp1, ref_inp2)
    res_out = flag_gems.special_shifted_chebyshev_polynomial_w(x, n)

    utils.gems_assert_equal(res_out, ref_out.to(res_out.dtype))


@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "thead", "enflame", "kunlunxin"),
    reason="Only nvidia, thead, enflame and kunlunxin backends support this op",
)
@pytest.mark.special_shifted_chebyshev_polynomial_w
def test_special_shifted_chebyshev_polynomial_w_n_out_of_range():
    # Verify that n > 10 raises an error.
    # The validation lives in the Python wrapper function, not in the Triton kernel.
    # On Nvidia with PyTorch 2.10, torch.special dispatch goes through PyTorch's
    # native CUDA kernel and never reaches our wrapper, so we test the wrapper directly.
    x = torch.randn(3, dtype=torch.float32, device=flag_gems.device)
    n = torch.tensor([0, 5, 11], dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(ValueError, match="n must be <= 10"):
        flag_gems.special_shifted_chebyshev_polynomial_w(x, n)
