import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _canonical_sum_bag_meta(num_bags, bag_sizes_list, device):
    """Build the canonical offset2bag/bag_size/maximum_indices for mode=0.

    For mode=0 (SUM) aten::_embedding_bag returns an empty offset2bag and zero
    bag_size on CPU (and on Ascend), so the native backward reference raises
    IndexError. Feeding the canonical metadata built from the bag sizes makes
    the reference computable and consistent with the FlagGems kernel (same
    workaround documented in the enflame skip note).
    """
    offset2bag = torch.repeat_interleave(
        torch.arange(num_bags, dtype=torch.long),
        torch.tensor(bag_sizes_list, dtype=torch.long),
    ).to(device)
    bag_size = torch.tensor(bag_sizes_list, dtype=torch.long, device=device)
    maximum_indices = torch.zeros(num_bags, dtype=torch.long, device=device)
    return offset2bag, bag_size, maximum_indices


def _native_dense_backward_reference(
    grad,
    indices,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    per_sample_weights,
    padding_idx,
    dtype,
):
    """Native aten::_embedding_bag_dense_backward oracle.

    On Ascend (and on Kunlunxin XPU, where the native op also runs the CPU
    kernel) the float16 / bfloat16 path accumulates in reduced precision and
    differs by several low-precision ulps from the CUDA fp32-opmath kernel that
    FlagGems mirrors; the CPU bfloat16 path additionally reorders samples with
    std::sort, so no fixed-order kernel can match it bit for bit.  Evaluate the
    reference on CPU in fp32 opmath and cast the result back to ``dtype``;
    other backends keep the native device reference.
    """
    if flag_gems.vendor_name in ("ascend", "kunlunxin"):
        ref = torch.ops.aten._embedding_bag_dense_backward(
            grad.cpu().float(),
            indices.cpu(),
            offset2bag.cpu(),
            bag_size.cpu(),
            maximum_indices.cpu(),
            num_weights,
            scale_grad_by_freq,
            mode,
            (
                per_sample_weights.cpu().float()
                if per_sample_weights is not None
                else None
            ),
            padding_idx,
        )
        return ref.to(dtype)
    return utils.to_reference(
        torch.ops.aten._embedding_bag_dense_backward(
            grad,
            indices,
            offset2bag,
            bag_size,
            maximum_indices,
            num_weights,
            scale_grad_by_freq,
            mode,
            per_sample_weights,
            padding_idx,
        )
    )


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.embedding_bag_dense_backward
@pytest.mark.parametrize("num_bags", [3, 8, 16])
@pytest.mark.parametrize("embedding_dim", [16, 32])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason=(
        "PyTorch semantics issue (backend independent; reproduces with plain CPU tensors): "
        "aten::_embedding_bag with mode=0 (SUM) does not produce offset2bag by design (it returns "
        "an empty tensor with bag_size all 0), while aten::_embedding_bag_dense_backward in SUM "
        "mode needs offset2bag to map each sample back to its bag, so it necessarily raises "
        "IndexError: index out of range in self. Measured: (1) the same inputs raise the same "
        "error on torch CPU; (2) feeding a correct offset2bag by hand makes the reference "
        "computable and consistent with the flag_gems kernel; (3) the 12 analogous mode=1 (MEAN) "
        "cases all pass. The reference is unusable, this is not a kernel numeric error, and "
        "--ref cpu / fallback_cpu=all_ops cannot work around it. Upstream can restore the "
        "coverage by switching these cases to mean mode or building offset2bag itself."
    ),
)
def test_embedding_bag_dense_backward(num_bags, embedding_dim, dtype):
    """Test _embedding_bag_dense_backward accuracy."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    num_weights = 50
    num_samples = num_bags * 3  # Average 3 samples per bag

    # Create inputs
    indices = torch.randint(
        0, num_weights, (num_samples,), dtype=torch.long, device=flag_gems.device
    )

    # Create offsets with varying bag sizes
    bag_sizes_list = []
    remaining = num_samples
    for _ in range(num_bags - 1):
        bs = max(1, remaining // 2)
        bag_sizes_list.append(min(bs, remaining - num_bags + 1))
        remaining -= bag_sizes_list[-1]
    bag_sizes_list.append(remaining)
    # mode=0 (SUM) forward returns an empty offset2bag from aten::_embedding_bag,
    # so build the canonical metadata from the bag sizes instead.
    offset2bag, bag_size, maximum_indices = _canonical_sum_bag_meta(
        num_bags, bag_sizes_list, flag_gems.device
    )
    grad = torch.randn((num_bags, embedding_dim), dtype=dtype, device=flag_gems.device)

    ref_out = _native_dense_backward_reference(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        0,
        None,
        -1,
        dtype,
    )
    res_out = flag_gems._embedding_bag_dense_backward(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        0,
        None,
        -1,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.embedding_bag_dense_backward
@pytest.mark.parametrize("num_bags", [3, 8])
@pytest.mark.parametrize("embedding_dim", [16, 32])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason=(
        "Same as test_embedding_bag_dense_backward: this variant also takes offset2bag from a "
        "mode=0 (SUM) forward, where aten returns an empty offset2bag, so the backward reference "
        "necessarily hits IndexError (it reproduces on CPU as well); with_weights itself is not involved"
    ),
)
def test_embedding_bag_dense_backward_with_weights(num_bags, embedding_dim, dtype):
    """Test _embedding_bag_dense_backward accuracy with per_sample_weights."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    num_weights = 50
    num_samples = num_bags * 3

    # Create inputs
    indices = torch.randint(
        0, num_weights, (num_samples,), dtype=torch.long, device=flag_gems.device
    )
    per_sample_weights = torch.rand(num_samples, dtype=dtype, device=flag_gems.device)

    # Create offsets
    bag_sizes_list = []
    remaining = num_samples
    for _ in range(num_bags - 1):
        bs = max(1, remaining // 2)
        bag_sizes_list.append(min(bs, remaining - num_bags + 1))
        remaining -= bag_sizes_list[-1]
    bag_sizes_list.append(remaining)
    # mode=0 (SUM) forward returns an empty offset2bag; build canonical metadata.
    offset2bag, bag_size, maximum_indices = _canonical_sum_bag_meta(
        num_bags, bag_sizes_list, flag_gems.device
    )
    grad = torch.randn((num_bags, embedding_dim), dtype=dtype, device=flag_gems.device)

    ref_out = _native_dense_backward_reference(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        0,
        per_sample_weights,
        -1,
        dtype,
    )
    res_out = flag_gems._embedding_bag_dense_backward(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        0,
        per_sample_weights,
        -1,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.embedding_bag_dense_backward
@pytest.mark.parametrize("num_bags", [3, 8])
@pytest.mark.parametrize("embedding_dim", [16, 32])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_embedding_bag_dense_backward_mode_sum(num_bags, embedding_dim, dtype):
    """Test _embedding_bag_dense_backward accuracy with mode=1 (sum)."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    num_weights = 50
    num_samples = num_bags * 3

    # Create inputs
    weight = torch.randn(
        num_weights,
        embedding_dim,
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=True,
    )
    indices = torch.randint(
        0, num_weights, (num_samples,), dtype=torch.long, device=flag_gems.device
    )

    # Create offsets
    bag_sizes_list = []
    remaining = num_samples
    for _ in range(num_bags - 1):
        bs = max(1, remaining // 2)
        bag_sizes_list.append(min(bs, remaining - num_bags + 1))
        remaining -= bag_sizes_list[-1]
    bag_sizes_list.append(remaining)
    offsets = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(bag_sizes_list), dim=0).tolist())[:-1],
        dtype=torch.long,
        device=flag_gems.device,
    )

    # Forward pass with mode=1 (sum)
    output, offset2bag, bag_size, maximum_indices = torch.ops.aten._embedding_bag(
        weight, indices, offsets, False, 1, False, None, False, -1
    )

    # Compute backward
    grad = torch.randn_like(output)

    ref_out = _native_dense_backward_reference(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        1,
        None,
        -1,
        dtype,
    )
    res_out = flag_gems._embedding_bag_dense_backward(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        False,
        1,
        None,
        -1,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
