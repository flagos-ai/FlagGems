import importlib

import pytest
import torch
import triton

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic


DEVICE = flag_gems.device
FLOAT_DTYPES = (torch.float16, torch.float32)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def add_for_test(x, y):
    return x + y


def _dynamic_kernels(module):
    return [
        value
        for value in vars(module).values()
        if callable(getattr(value, "materialize", None))
    ]


def _was_dispatched(kernel):
    return bool(kernel.overloads)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", ((31,), (7, 13), (2, 3, 5)))
def test_dynamic_generator_and_shared_add(dtype, shape):
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    y = torch.randn(shape, dtype=dtype, device=DEVICE)

    torch.testing.assert_close(add_for_test(x, y), x + y)
    assert _was_dispatched(add_for_test)
    torch.testing.assert_close(flag_gems.add(x, y, alpha=0.25), torch.add(x, y, alpha=0.25))
    assert any(
        _was_dispatched(kernel)
        for kernel in _dynamic_kernels(importlib.import_module(flag_gems.add.__module__))
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("approximate", ("none", "tanh"))
def test_gelu_backend_override(dtype, approximate):
    x = torch.randn((19, 23), dtype=dtype, device=DEVICE).t()
    result = flag_gems.gelu(x, approximate=approximate)
    expected = torch.nn.functional.gelu(x, approximate=approximate)
    torch.testing.assert_close(result, expected, rtol=2e-3, atol=2e-3)

    module = importlib.import_module(flag_gems.gelu.__module__)
    kernels = _dynamic_kernels(module)
    assert kernels, f"{module.__name__} did not define PointwiseDynamic kernels"
    assert any(_was_dispatched(kernel) for kernel in kernels)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_silu_backend_override(dtype):
    x = torch.randn((11, 17), dtype=dtype, device=DEVICE)
    result = flag_gems.silu(x)
    expected = torch.nn.functional.silu(x)
    torch.testing.assert_close(result, expected, rtol=2e-3, atol=2e-3)

    module = importlib.import_module(flag_gems.silu.__module__)
    kernels = _dynamic_kernels(module)
    assert kernels, f"{module.__name__} did not define PointwiseDynamic kernels"
    assert any(_was_dispatched(kernel) for kernel in kernels)


def test_broadcast_and_noncontiguous_dynamic_inputs():
    x = torch.randn((5, 1, 17), device=DEVICE)
    y = torch.randn((1, 17, 11), device=DEVICE).transpose(1, 2)
    torch.testing.assert_close(add_for_test(x, y), x + y)


@pytest.mark.skipif(flag_gems.mul is None, reason="no PointwiseDynamic Mul in this backend")
def test_backend_mul():
    x = torch.randn((7, 1, 17), device=DEVICE)
    y = torch.randn((1, 11, 17), device=DEVICE)
    torch.testing.assert_close(flag_gems.mul(x, y), x * y)


def test_active_backend_policy_is_selected():
    from flag_gems.utils.codegen_config_utils import get_codegen_config

    policy = get_codegen_config()
    assert policy is not None
    assert policy.max_tile_size > 0
    assert policy.max_num_warps_per_cta > 0
    assert torch_device_fn.is_available()
