import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.embedding_bag_per_sample_weights_backward
@pytest.mark.parametrize(
    "Batch, num_bags, bag_size, embedding_dim",
    [
        (2, 2, 3, 4),
        (4, 4, 8, 16),
        (1, 1, 10, 32),
        (3, 3, 5, 8),
    ],
)
# Keep the existing cross-backend reference dtype.
@pytest.mark.parametrize("dtype", [torch.float32])
def test_embedding_bag_per_sample_weights_backward(
    Batch, num_bags, bag_size, embedding_dim, dtype
):
    torch.manual_seed(42)

    num_samples = Batch * bag_size
    num_embeddings = 64

    input_device = "cpu" if flag_gems.vendor_name == "ascend" else flag_gems.device
    grad = torch.randn(num_bags, embedding_dim, dtype=dtype, device=input_device)
    weight = torch.randn(
        num_embeddings, embedding_dim, dtype=dtype, device=input_device
    )
    indices = torch.randint(
        0, num_embeddings, (num_samples,), device=input_device, dtype=torch.long
    )
    offsets = torch.tensor(
        [i * bag_size for i in range(num_bags + 1)],
        device=input_device,
        dtype=torch.long,
    )
    offset2bag = torch.tensor(
        [i // bag_size for i in range(num_samples)],
        device=input_device,
        dtype=torch.long,
    )

    inputs = grad, weight, indices, offsets, offset2bag
    if flag_gems.vendor_name == "ascend":
        ref_out = (grad[offset2bag] * weight[indices]).sum(dim=-1)
    else:
        ref_inputs = tuple(utils.to_reference(tensor) for tensor in inputs)
        ref_out = torch.ops.aten._embedding_bag_per_sample_weights_backward.default(
            *ref_inputs, 0, -1
        )

    device_inputs = tuple(tensor.to(flag_gems.device) for tensor in inputs)
    res_out = flag_gems._embedding_bag_per_sample_weights_backward(
        *device_inputs, 0, -1
    )

    assert res_out.device == device_inputs[0].device
    assert ref_out.device == (
        grad.device if flag_gems.vendor_name == "ascend" else ref_inputs[0].device
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.embedding_bag_per_sample_weights_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend contract")
@pytest.mark.parametrize(
    "samples, dim, layout, derived, padding, dtype, index_dtype",
    [
        (0, 17, "dense", True, False, torch.float32, torch.int64),
        (8, 0, "dense", False, False, torch.float32, torch.int64),
        (1, 1, "dense", False, False, torch.float32, torch.int32),
        (7, 4, "dense", False, False, torch.float32, torch.int64),
        (8, 5, "dense", True, True, torch.float32, torch.int32),
        (9, 5, "strided", True, False, torch.float32, torch.int64),
        (23, 31, "dense", False, True, torch.float32, torch.int64),
        (24, 32, "dense", False, True, torch.float32, torch.int64),
        (25, 31, "dense", False, True, torch.float32, torch.int32),
        (25, 32, "dense", False, False, torch.float16, torch.int64),
        (27, 33, "dense", False, False, torch.bfloat16, torch.int32),
        (129, 129, "strided", False, True, torch.float32, torch.int32),
        (193, 129, "dense", False, True, torch.float16, torch.int32),
        (513, 256, "dense", False, True, torch.bfloat16, torch.int64),
        (513, 1024, "dense", False, True, torch.float32, torch.int64),
        (513, 1023, "dense", False, False, torch.float32, torch.int64),
        (65, 1024, "dense", False, True, torch.float32, torch.int32),
        (67, 1025, "strided", False, True, torch.float32, torch.int64),
        (9, 4097, "dense", False, False, torch.float32, torch.int32),
        (65537, 33, "dense", False, False, torch.float32, torch.int64),
        (262145, 3, "dense", False, False, torch.float32, torch.int32),
    ],
)
def test_embedding_bag_per_sample_weights_backward_dynamic(
    samples, dim, layout, derived, padding, dtype, index_dtype, caplog
):
    if dtype == torch.bfloat16 and not flag_gems.runtime.device.support_bf16:
        pytest.skip("device does not support bfloat16")

    rng = torch.Generator().manual_seed(143)
    num_bags, num_weights = 5, 53
    starts = [0, 0, samples // 3, samples // 3, 2 * samples // 3]
    # Cover both legal conventions for the terminal offset.
    boundaries = starts + ([samples] if samples % 2 == 0 else [])
    indices = torch.randint(
        0, num_weights, (samples,), generator=rng, dtype=index_dtype
    )
    grad = torch.randn(num_bags, dim, generator=rng, dtype=dtype)
    weight = torch.randn(num_weights, dim, generator=rng, dtype=dtype)
    offsets = torch.tensor(boundaries, dtype=index_dtype)
    bag = (
        torch.searchsorted(
            offsets, torch.arange(samples, dtype=index_dtype), right=True
        )
        - 1
    )
    padding_idx = 0 if padding else -1
    if padding:
        weight[0].fill_(float("nan"))
        indices[::3] = 0

    expected = (grad.double()[bag.long()] * weight.double()[indices.long()]).sum(dim=1)
    expected[indices == padding_idx] = 0
    device = flag_gems.device
    mapping = bag[:0] if derived else bag.to(index_dtype)
    if layout == "strided":
        grad_input = grad.t().contiguous().to(device).t()
        weight_input = weight.t().contiguous().to(device).t()
        indices_input = torch.stack((indices, indices), dim=1).to(device)[:, 0]
        offsets_input = torch.stack((offsets, offsets), dim=1).to(device)[:, 0]
        mapping_input = torch.stack((mapping, mapping), dim=1).to(device)[:, 0]
    else:
        grad_input, weight_input, indices_input, offsets_input, mapping_input = (
            t.to(device) for t in (grad, weight, indices, offsets, mapping)
        )

    function = flag_gems._embedding_bag_per_sample_weights_backward
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(function)):
        result = function(
            grad_input,
            weight_input,
            indices_input,
            offsets_input,
            mapping_input,
            0,
            padding_idx,
        )
    prefix = utils.gems_log_prefix(function)
    assert f"{prefix} _EMBEDDING_BAG_PER_SAMPLE_WEIGHTS_BACKWARD" in caplog.text
    assert result.shape == (samples,)
    assert result.dtype == dtype
    assert result.device == grad_input.device
    assert expected.device.type == "cpu"
    utils.gems_assert_close(result, expected.to(dtype), dtype)
    if padding:
        zeros = result.cpu()[indices == padding_idx]
        assert torch.all(zeros == 0) and not torch.any(torch.signbit(zeros))


@pytest.mark.embedding_bag_per_sample_weights_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend contract")
def test_embedding_bag_per_sample_weights_backward_sum_only():
    device = flag_gems.device
    grad = torch.tensor([[1.0, 2.0], [3.0, -1.0]], device=device)
    weight = torch.tensor([[2.0, 3.0], [4.0, 5.0]], device=device)
    indices = torch.tensor([1, 0, 1], device=device)
    offsets = torch.tensor([0, 1, 3], device=device)
    bag = torch.tensor([0, 1, 1], device=device)
    function = flag_gems._embedding_bag_per_sample_weights_backward
    with pytest.raises(RuntimeError, match="only supported for mode"):
        function(grad, weight, indices, offsets, bag, 1, 0)
    with pytest.raises(RuntimeError, match="same device"):
        function(grad, weight, indices.cpu(), offsets, bag, 0, 0)


@pytest.mark.embedding_bag_per_sample_weights_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend cached launch")
def test_embedding_bag_per_sample_weights_backward_cached_runtime_shape():
    device = flag_gems.device
    stream = torch.get_device_module(device).Stream()
    function = flag_gems._embedding_bag_per_sample_weights_backward
    for samples, dim, padding in (
        (11, 5, 0),
        (18, 8, 1),
        (13, 7, 0),
        (11, 1024, 0),
        (18, 1025, 1),
        (13, 2048, 0),
        (11, 1023, 1),
    ):
        # A shifted contiguous view has different alignment from its base.
        with torch.get_device_module(device).stream(stream):
            grad = torch.ones(2 * dim + 1, device=device)[1:].view(2, dim)
            weight = torch.full((3 * dim + 1,), 2.0, device=device)[1:].view(3, dim)
            indices = torch.arange(samples, device=device) % 3
            offsets = torch.tensor([0, samples // 2, samples], device=device)
            bag = torch.arange(samples, device=device).ge(samples // 2).long()
            output = function(grad, weight, indices, offsets, bag, 0, padding)
        stream.synchronize()
        expected = torch.full((samples,), 2.0 * dim)
        expected[torch.arange(samples) % 3 == padding] = 0.0
        assert output.device == grad.device
        assert expected.device.type == "cpu"
        utils.gems_assert_equal(output, expected)


@pytest.mark.embedding_bag_per_sample_weights_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend negative views")
@pytest.mark.parametrize("negative", [(0,), (1,), (0, 1), (2,), (3,), (4,)])
def test_embedding_bag_per_sample_weights_backward_negative_views(negative):
    grad = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    weight = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    indices = torch.tensor([1, 0, 1])
    offsets = torch.tensor([0, 1, 3])
    bag = torch.tensor([0, 1, 1])
    inputs = [grad, weight, indices, offsets, bag[:0] if 3 in negative else bag]
    args = []
    for pos, tensor in enumerate(inputs):
        # Integer views keep their logical indices in range.
        if pos in negative:
            base = -tensor if pos >= 2 else tensor
            arg = torch._neg_view(base.to(flag_gems.device))
            assert arg.is_neg()
        else:
            arg = tensor.to(flag_gems.device)
        args.append(arg)
    versions = [arg._version for arg in args]
    out = flag_gems._embedding_bag_per_sample_weights_backward(*args, 0, 0)
    expected = torch.tensor([14.0, 0.0, 7.0])
    if negative in ((0,), (1,)):
        expected = torch.tensor([-14.0, 0.0, -7.0])
    assert expected.device.type == "cpu"
    assert out.device == args[0].device
    assert all(out.data_ptr() != arg.data_ptr() for arg in args)
    assert versions == [arg._version for arg in args]
    utils.gems_assert_equal(out, expected)
    assert not torch.signbit(out.cpu()[1])
