import pytest
import torch

import flag_gems


@pytest.mark.neg
@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
@pytest.mark.parametrize("inplace", [False, True])
def test_negative_static_dtype_branch(dtype, inplace):
    if dtype.is_floating_point:
        values = torch.tensor(
            [0.0, -0.0, 1.0, -2.0, float("inf"), float("-inf"), float("nan")],
            dtype=dtype,
        )
    else:
        values = torch.tensor(
            [0, 1, -2, torch.iinfo(dtype).min, torch.iinfo(dtype).max], dtype=dtype
        )
    expected = -values
    x = values.to(flag_gems.device)
    actual = (flag_gems.neg_(x) if inplace else flag_gems.neg(x)).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    if dtype.is_floating_point:
        torch.testing.assert_close(
            torch.signbit(actual[:2]), torch.signbit(expected[:2])
        )


@pytest.mark.neg
def test_negative_noncontiguous_backward():
    x = torch.randn((5, 7), device=flag_gems.device, requires_grad=True)
    y = flag_gems.neg(x)
    grad = torch.randn((7, 5), device=flag_gems.device).T
    y.backward(grad)
    torch.testing.assert_close(x.grad, -grad, atol=0, rtol=0)
