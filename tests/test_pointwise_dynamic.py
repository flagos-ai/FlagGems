import importlib
from pathlib import Path

import pytest
import torch
import triton

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic


DEVICE = flag_gems.device
FLOAT_DTYPES = (torch.float16, torch.float32)


@pytest.fixture(scope="session", autouse=True)
def verify_demo_import():
    source = Path(__file__).resolve().parents[1] / "src" / "flag_gems"
    assert Path(flag_gems.__file__).resolve().is_relative_to(source)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def add_for_test(x, y):
    return x + y


def _dynamic_kernels(module):
    return [
        value
        for value in vars(module).values()
        if callable(getattr(value, "instantiate", None))
        and hasattr(value, "overloads")
    ]


def _was_dispatched(kernel):
    return bool(kernel.overloads)


def assert_matches(result, expected, **kwargs):
    torch.testing.assert_close(result.cpu(), expected.cpu(), **kwargs)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", ((31,), (7, 13), (2, 3, 5)))
def test_dynamic_generator_and_shared_add(dtype, shape):
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    y = torch.randn(shape, dtype=dtype, device=DEVICE)

    assert_matches(add_for_test(x, y), x + y)
    assert _was_dispatched(add_for_test)
    assert_matches(flag_gems.add(x, y, alpha=0.25), torch.add(x, y, alpha=0.25))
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
    assert_matches(result, expected, rtol=2e-3, atol=2e-3)

    module = importlib.import_module(flag_gems.gelu.__module__)
    kernels = _dynamic_kernels(module)
    assert kernels, f"{module.__name__} did not define PointwiseDynamic kernels"
    assert any(_was_dispatched(kernel) for kernel in kernels)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_silu_backend_override(dtype):
    x = torch.randn((11, 17), dtype=dtype, device=DEVICE)
    result = flag_gems.silu(x)
    expected = torch.nn.functional.silu(x)
    assert_matches(result, expected, rtol=2e-3, atol=2e-3)

    module = importlib.import_module(flag_gems.silu.__module__)
    kernels = _dynamic_kernels(module)
    assert kernels, f"{module.__name__} did not define PointwiseDynamic kernels"
    assert any(_was_dispatched(kernel) for kernel in kernels)


def test_broadcast_and_noncontiguous_dynamic_inputs():
    x = torch.randn((5, 1, 17), device=DEVICE)
    y = torch.randn((1, 17, 11), device=DEVICE).transpose(1, 2)
    assert_matches(add_for_test(x, y), x + y)


def test_matched_transposed_operands_follow_allocated_output_layout():
    lhs = torch.arange(35, dtype=torch.float32, device=DEVICE).reshape(5, 7).t()
    rhs = torch.full((5, 7), 0.5, device=DEVICE).t()
    assert_matches(add_for_test(lhs, rhs), lhs + rhs)
    assert_matches(flag_gems.add(lhs, rhs), torch.add(lhs, rhs))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_backend_mul(dtype):
    x = torch.randn((7, 1, 17), device=DEVICE, dtype=dtype)
    y = torch.randn((1, 11, 17), device=DEVICE, dtype=dtype)
    assert_matches(flag_gems.mul(x, y), x * y)


def test_explicit_output_and_inplace_alias():
    lhs = torch.randn((5, 7), device=DEVICE)
    rhs = torch.randn((5, 7), device=DEVICE)
    expected = lhs + rhs
    out = torch.empty_like(lhs.t()).contiguous().t()
    assert_matches(add_for_test(lhs, rhs, out0=out), expected)
    assert_matches(out, expected)
    assert_matches(add_for_test(lhs, rhs, out0=lhs), expected)
    assert_matches(lhs, expected)


def test_mixed_dtype_promotion():
    lhs = torch.randn((11, 17), device=DEVICE, dtype=torch.float16)
    rhs = torch.randn((11, 17), device=DEVICE, dtype=torch.float32)
    assert_matches(add_for_test(lhs, rhs), lhs + rhs)


def test_active_backend_policy_is_selected():
    from flag_gems.utils.codegen_config_utils import get_codegen_config

    policy = get_codegen_config()
    assert policy is not None
    assert policy.max_tile_size > 0
    assert policy.max_num_warps_per_cta > 0
    assert torch_device_fn.is_available()
