import gc
import weakref

import pytest
import torch

import flag_gems
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS
from flag_gems.utils.output_allocation import empty_output

pytestmark = pytest.mark.skipif(
    not CUDA_FAST_PATHS or not torch.cuda.is_available(),
    reason="Exercises the cached CUDA implementation",
)


@pytest.mark.parametrize("strided_columns", [False, True])
def test_cat_releases_reallocated_inputs(strided_columns):
    warmup = torch.randn((17,), device="cuda")
    del warmup
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    references = []
    for _ in range(64):
        a = torch.randn((13, 17), device="cuda")
        b = torch.randn((13, 58), device="cuda")
        b = b[:, ::2] if strided_columns else b[:, :29]
        references.extend([weakref.ref(a), weakref.ref(b)])
        expected = torch.cat([a, b], dim=-1)
        result = flag_gems.cat([a, b], dim=-1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert not torch._C._is_alias_of(result, a)
        assert not torch._C._is_alias_of(result, b)
        del a, b, expected, result
        gc.collect()
        torch.cuda.synchronize()
    assert all(reference() is None for reference in references)
    assert torch.cuda.memory_allocated() == baseline


@pytest.mark.parametrize("offset", [1, 2, 3, 5, 7])
def test_cat_unaligned_storage(offset):
    a = torch.arange(129, dtype=torch.float32, device="cuda")[offset : offset + 17]
    b = torch.arange(257, dtype=torch.float32, device="cuda")[offset : offset + 19]
    expected = torch.cat([a, b])
    result = flag_gems.cat([a, b])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("cols", [17, 1031, 9003, 20001])
def test_max_preserves_nan_and_first_tie(dtype, cols):
    a = torch.randn((3, cols), device="cuda").to(dtype)
    if dtype.is_floating_point:
        a[0, 2] = float("nan")
        a[0, 3] = float("nan")
        a[1, 1] = float("inf")
        a[1, 5] = float("inf")
        a[2].fill_(float("-inf"))
        a[2, 0] = -0.0
        a[2, 4] = 0.0
    else:
        a[1].zero_()
        a[1, 1] = 9
        a[1, 5] = 9
    expected = torch.max(a, dim=-1)
    result = flag_gems.max_dim(a, dim=-1)
    torch.testing.assert_close(
        result.values, expected.values, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(result.indices, expected.indices, rtol=0, atol=0)
    if dtype.is_floating_point:
        assert torch.equal(
            torch.signbit(result.values[2]), torch.signbit(expected.values[2])
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_complete_output_preserves_determinism_and_releases_storage(dtype):
    from torch.utils import deterministic

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        deterministic.fill_uninitialized_memory = True
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        references = []
        for _ in range(8):
            output = empty_output((7, 1031), dtype=dtype, device="cuda")
            references.append(weakref.ref(output))
            flag_gems.fill_scalar_(output, 1)
            expected = torch.ones((7, 1031), dtype=dtype, device="cuda")
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert output.is_contiguous()
            del output, expected
        gc.collect()
        torch.cuda.synchronize()
        assert all(reference() is None for reference in references)
        assert torch.cuda.memory_allocated() == baseline
        assert torch.are_deterministic_algorithms_enabled()
        assert deterministic.fill_uninitialized_memory
        # Public torch.empty retains its deterministic initialization.
        native = torch.empty((1031,), dtype=torch.float32, device="cuda")
        assert torch.isnan(native).all()
    finally:
        deterministic.fill_uninitialized_memory = fill
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("shape,dim", [((0, 5), 1), ((2, 0, 5), 0)])
def test_cat_all_empty_multidimensional_inputs(shape, dim):
    a = torch.empty(shape, device="cuda")
    b = torch.empty(shape, device="cuda", dtype=torch.float64)
    expected = torch.cat([a, b], dim=dim)
    result = flag_gems.cat([a, b], dim=dim)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_cat_empty_input_preserves_promotion_and_gradient():
    a = torch.randn((7, 1031), device="cuda", requires_grad=True)
    empty = torch.empty((7, 0), device="cuda", dtype=torch.float64)
    with flag_gems.use_gems(include=["cat"]):
        output = torch.cat([a, empty], dim=-1)
    expected = torch.cat([a, empty], dim=-1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert not torch._C._is_alias_of(output, a)
    output.sum().backward()
    torch.testing.assert_close(a.grad, torch.ones_like(a), rtol=0, atol=0)


def test_cached_launcher_uses_current_stream():
    # Warm the exact signature on the default stream, then reuse another stream.
    warm = flag_gems.zeros((1031,), dtype=torch.float32, device="cuda")
    flag_gems.fill_scalar_(warm, 7)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        output = flag_gems.zeros((1031,), dtype=torch.float32, device="cuda")
        flag_gems.fill_scalar_(output, 7)
        observed = output.clone()
    stream.synchronize()
    torch.testing.assert_close(observed, torch.full_like(observed, 7), rtol=0, atol=0)
