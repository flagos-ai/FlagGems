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

    if op == "relu6":
        ref = F.relu6(x)
        got = flag_gems.relu6(x)
    elif op == "relu6_":
        ref = F.relu6(x.clone(), inplace=True)
        got = flag_gems.relu6_(x.clone())
    elif op == "threshold":
        ref = F.threshold(x, 0.0, 99.0)
        got = flag_gems.threshold(x, 0.0, 99.0)
    elif op == "selu":
        ref = F.selu(x)
        got = flag_gems.selu(x)
    elif op == "hardshrink":
        ref = F.hardshrink(x, 0.5)
        got = flag_gems.hardshrink(x, 0.5)
    elif op == "hardsigmoid":
        ref = F.hardsigmoid(x)
        got = flag_gems.hardsigmoid(x)
    elif op == "minimum_xy":
        ref = torch.minimum(x, y)
        got = flag_gems.minimum(x, y)
    else:
        ref = torch.minimum(y, x)
        got = flag_gems.minimum(y, x)

    assert torch.equal(got.isnan(), ref.isnan())
    mask = ~ref.isnan()
    torch.testing.assert_close(got[mask], ref[mask], atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_threshold_backward_preserves_grad_on_nan(dtype):
    x = _make_special_tensor(dtype)
    grad_out = torch.ones_like(x)
    x_ref = x.clone().requires_grad_(True)
    F.threshold(x_ref, 0.0, 99.0).backward(grad_out)

    got_grad = flag_gems.threshold_backward(grad_out, x, 0.0)

    torch.testing.assert_close(got_grad, x_ref.grad, equal_nan=True)
