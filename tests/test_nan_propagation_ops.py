import pytest
import torch
import torch.nn.functional as F

import flag_gems

FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _make_special_tensor(dtype):
    return torch.tensor(
        [
            float("nan"),
            float("-inf"),
            -5.0,
            -0.5,
            0.0,
            0.5,
            3.0,
            8.0,
            float("inf"),
        ],
        device=flag_gems.device,
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "op",
    [
        "relu6",
        "relu6_",
        "threshold",
        "selu",
        "hardshrink",
        "hardsigmoid",
        "minimum_xy",
        "minimum_yx",
    ],
)
def test_nan_preserved_across_activations_and_minimum(op, dtype):
    x = _make_special_tensor(dtype)
    y = torch.ones_like(x)

    def run(t):
        if op == "relu6":
            return F.relu6(t)
        if op == "relu6_":
            return F.relu6(t.clone(), inplace=True)
        if op == "threshold":
            return F.threshold(t, 0.0, 99.0)
        if op == "selu":
            return F.selu(t)
        if op == "hardshrink":
            return F.hardshrink(t, 0.5)
        if op == "hardsigmoid":
            return F.hardsigmoid(t)
        if op == "minimum_xy":
            return torch.minimum(t, y)
        return torch.minimum(y, t)

    ref = run(x)
    with flag_gems.use_gems():
        got = run(x)

    assert torch.equal(got.isnan(), ref.isnan())
    mask = ~ref.isnan()
    torch.testing.assert_close(got[mask], ref[mask], atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_threshold_backward_preserves_grad_on_nan(dtype):
    x = _make_special_tensor(dtype)
    x_ref = x.clone().requires_grad_(True)
    F.threshold(x_ref, 0.0, 99.0).sum().backward()

    x_got = x.clone().requires_grad_(True)
    with flag_gems.use_gems():
        F.threshold(x_got, 0.0, 99.0).sum().backward()

    torch.testing.assert_close(x_got.grad, x_ref.grad, equal_nan=True)
