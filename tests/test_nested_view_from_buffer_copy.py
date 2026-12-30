import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = pytest.mark.nested_view_from_buffer_copy


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.parametrize("metadata_placement", ["host", "device", "mixed"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nested_view_from_buffer_copy(dtype, metadata_placement):
    buffer_size = 100000
    buffer = torch.randn(buffer_size, dtype=dtype, device=flag_gems.device)
    sizes_data = [[1000], [2000], [3000]]
    strides_data = [[1], [1], [1]]
    offsets_data = [0, 1000, 3000]
    metadata_device = flag_gems.device

    sizes = torch.tensor(
        sizes_data,
        dtype=torch.int64,
        device=metadata_device if metadata_placement == "device" else "cpu",
    )
    strides = torch.tensor(
        strides_data,
        dtype=torch.int64,
        device=metadata_device if metadata_placement != "mixed" else "cpu",
    )
    offsets = torch.tensor(
        offsets_data,
        dtype=torch.int64,
        device=(
            metadata_device if metadata_placement in ("device", "mixed") else "cpu"
        ),
    )

    ref_out_cpu = torch.ops.aten._nested_view_from_buffer_copy.default(
        buffer.cpu(),
        sizes.cpu(),
        strides.cpu(),
        offsets.cpu(),
    )
    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)

    assert res_out.is_nested
    assert res_out.device == buffer.device
    assert ref_out_cpu.is_nested

    res_unbind = res_out.unbind()
    ref_unbind = ref_out_cpu.unbind()
    assert len(res_unbind) == len(ref_unbind)
    for res_t, ref_t in zip(res_unbind, ref_unbind):
        assert res_t.shape == ref_t.shape
        ref_t_matched = ref_t if utils.TO_CPU else ref_t.to(res_t.device)
        utils.gems_assert_close(res_t, ref_t_matched, dtype)


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nested_view_from_buffer_copy_oversized_tail(dtype):
    buffer = torch.randn(100000, dtype=dtype, device=flag_gems.device)
    sizes = torch.tensor(
        [[1000], [2000], [3000]], dtype=torch.int64, device=flag_gems.device
    )
    strides = torch.ones((3, 1), dtype=torch.int64, device=flag_gems.device)
    offsets = torch.tensor([0, 1000, 3000], dtype=torch.int64, device=flag_gems.device)

    ref_out_cpu = torch.ops.aten._nested_view_from_buffer_copy.default(
        buffer.cpu(), sizes.cpu(), strides.cpu(), offsets.cpu()
    )
    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)

    assert res_out.is_nested
    assert res_out.device == buffer.device
    for res_t, ref_t in zip(res_out.unbind(), ref_out_cpu.unbind()):
        ref_t_matched = ref_t if utils.TO_CPU else ref_t.to(res_t.device)
        utils.gems_assert_close(res_t, ref_t_matched, dtype)


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nested_view_from_buffer_copy_packed(dtype):
    """Exactly packed buffer: the components partition the whole buffer.

    This is the layout the vendor copy op and the benchmark use, and it takes
    the implementation's direct nested-view path instead of the per-component
    fallback exercised by the oversized-tail case above.
    """
    buffer = torch.randn(6000, dtype=dtype, device=flag_gems.device)
    sizes = torch.tensor([[1000], [2000], [3000]], dtype=torch.int64)
    strides = torch.ones((3, 1), dtype=torch.int64)
    offsets = torch.tensor([0, 1000, 3000], dtype=torch.int64)

    ref_out_cpu = torch.ops.aten._nested_view_from_buffer_copy.default(
        buffer.cpu(), sizes.cpu(), strides.cpu(), offsets.cpu()
    )
    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)

    assert res_out.is_nested
    assert res_out.device == buffer.device
    res_unbind = res_out.unbind()
    ref_unbind = ref_out_cpu.unbind()
    assert len(res_unbind) == len(ref_unbind)
    for res_t, ref_t in zip(res_unbind, ref_unbind):
        assert res_t.shape == ref_t.shape
        ref_t_matched = ref_t if utils.TO_CPU else ref_t.to(res_t.device)
        utils.gems_assert_close(res_t, ref_t_matched, dtype)


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin packed fast-path regression",
)
def test_nested_view_from_buffer_copy_packed_backward():
    """Grad-requiring packed inputs must keep the autograd edge to the buffer.

    The packed fast path builds its result through the shared
    `_nested_view_from_buffer` helper (CUDA-only dispatch key set), so it has
    to stay off grad-requiring inputs and let the differentiable fallback run.
    """
    device = flag_gems.device
    buffer = torch.randn(6000, dtype=torch.float32, device=device, requires_grad=True)
    sizes = torch.tensor([[1000], [2000], [3000]], dtype=torch.int64)
    strides = torch.ones((3, 1), dtype=torch.int64)
    offsets = torch.tensor([0, 1000, 3000], dtype=torch.int64)

    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)
    assert res_out.is_nested
    assert res_out.requires_grad
    assert res_out.grad_fn is not None

    weights_cpu = [
        torch.randn(1000, dtype=torch.float32),
        torch.randn(2000, dtype=torch.float32),
        torch.randn(3000, dtype=torch.float32),
    ]
    weights = [weight.to(device) for weight in weights_cpu]
    loss = sum(
        (component * weight).sum()
        for component, weight in zip(res_out.unbind(), weights)
    )
    loss.backward()

    assert buffer.grad is not None
    utils.gems_assert_close(buffer.grad, torch.cat(weights_cpu), torch.float32)


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin packed fast-path regression",
)
@pytest.mark.parametrize("dtype", [torch.complex64])
def test_nested_view_from_buffer_copy_packed_complex(dtype):
    """Complex packed inputs must use the fallback, not the raw Triton copy."""
    buffer = torch.randn(6000, dtype=dtype, device=flag_gems.device)
    sizes = torch.tensor([[1000], [2000], [3000]], dtype=torch.int64)
    strides = torch.ones((3, 1), dtype=torch.int64)
    offsets = torch.tensor([0, 1000, 3000], dtype=torch.int64)

    ref_out_cpu = torch.ops.aten._nested_view_from_buffer_copy.default(
        buffer.cpu(), sizes, strides, offsets
    )
    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)

    assert res_out.is_nested
    assert res_out.device == buffer.device
    res_unbind = res_out.unbind()
    ref_unbind = ref_out_cpu.unbind()
    assert len(res_unbind) == len(ref_unbind)
    for res_t, ref_t in zip(res_unbind, ref_unbind):
        assert res_t.shape == ref_t.shape
        ref_t_matched = ref_t if utils.TO_CPU else ref_t.to(res_t.device)
        utils.gems_assert_close(res_t, ref_t_matched, dtype)


@pytest.mark.nested_view_from_buffer_copy
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin packed fast-path regression",
)
@pytest.mark.parametrize(
    "sizes_data,strides_data,offsets_data",
    [
        ([[2], [2]], [[1], [1]], [0, 0]),
        ([[2], [2]], [[2], [2]], [0, 0]),
        ([[2], [2]], [[1], [1]], [0, 1]),
    ],
)
def test_nested_view_from_buffer_copy_non_partition_mutation(
    sizes_data, strides_data, offsets_data
):
    """Non-partition metadata must use the copy fallback, not a shared view.

    The fast path requires unit strides and offsets equal to the exclusive
    prefix sums; otherwise overlapping components in a view of the copied
    buffer alias each other, unlike ATen's copy op.
    """
    buffer = torch.arange(4, dtype=torch.float32, device=flag_gems.device)
    buffer_before = buffer.cpu().clone()
    sizes = torch.tensor(sizes_data, dtype=torch.int64)
    strides = torch.tensor(strides_data, dtype=torch.int64)
    offsets = torch.tensor(offsets_data, dtype=torch.int64)

    ref_out_cpu = torch.ops.aten._nested_view_from_buffer_copy.default(
        buffer.cpu(), sizes, strides, offsets
    )
    res_out = flag_gems._nested_view_from_buffer_copy(buffer, sizes, strides, offsets)

    assert res_out.is_nested
    assert res_out.device == buffer.device
    res_unbind = res_out.unbind()
    ref_unbind = ref_out_cpu.unbind()
    assert len(res_unbind) == len(ref_unbind)
    for res_t, ref_t in zip(res_unbind, ref_unbind):
        assert res_t.shape == ref_t.shape
        ref_t_matched = ref_t if utils.TO_CPU else ref_t.to(res_t.device)
        utils.gems_assert_close(res_t, ref_t_matched, torch.float32)

    second_before = res_unbind[1].cpu().clone()
    res_unbind[0][-1] = 99.0
    utils.gems_assert_close(res_unbind[1], second_before, torch.float32)
    utils.gems_assert_equal(buffer.cpu(), buffer_before)
