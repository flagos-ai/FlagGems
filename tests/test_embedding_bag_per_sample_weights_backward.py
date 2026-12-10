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
# _embedding_bag_per_sample_weights_backward only supports float32 in PyTorch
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

    utils.gems_assert_close(res_out, ref_out, dtype)
