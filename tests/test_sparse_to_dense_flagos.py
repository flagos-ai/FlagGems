import pytest
import torch

import flag_gems

pytestmark = pytest.mark.sparse_to_dense


@pytest.fixture
def device():
    if flag_gems.vendor_name != "hygon" or not hasattr(torch, "flagos"):
        pytest.skip("requires Hygon FlagOS")
    return torch.device("flagos", 0)


def _assert_dense(indices, values, shape, device, coalesced=False):
    ref = torch.sparse_coo_tensor(indices, values, shape, is_coalesced=coalesced)
    sparse = torch.sparse_coo_tensor(
        indices.to(device), values.to(device), shape, is_coalesced=coalesced
    )
    expected = ref.to_dense()
    with flag_gems.use_gems(include=["sparse_to_dense"]):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::_to_dense", "SparsePrivateUse1"
        )
        actual = sparse.to_dense()
    assert actual.device == device and actual.layout == torch.strided
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


def test_sparse_to_dense_issue_852(device):
    _assert_dense(
        torch.tensor([[0, 0, 1], [0, 1, 1]]),
        torch.tensor([1.0, 2.0, 3.0]),
        (2, 2),
        device,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int64,
        torch.bool,
        torch.complex64,
    ],
)
@pytest.mark.parametrize("coalesced", [False, True])
def test_sparse_to_dense_hybrid(dtype, coalesced, device):
    coords = [[0, 0], [1, 2], [3, 1]] if coalesced else [[3, 1], [0, 0], [3, 1]]
    indices = torch.tensor(coords).T
    values = torch.tensor([[0, 2, 1], [3, 0, -1]]).T.to(dtype)
    _assert_dense(indices, values, (4, 3, 2), device, coalesced)


@pytest.mark.parametrize("shape", [(2, 3), (0, 3), (2, 3, 0)])
def test_sparse_to_dense_empty(shape, device):
    _assert_dense(
        torch.empty(2, 0, dtype=torch.long),
        torch.empty((0, *shape[2:])),
        shape,
        device,
    )
