"""Regression coverage for layout-based optimizations, outside core_shapes.yaml."""

import pytest
import torch

import flag_gems

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.mark.parametrize("shape,dim", [((3, 29), 1), ((2, 37, 11), 1), ((5, 7, 13), 0)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("op", ["amax", "min", "prod", "aminmax"])
def test_general_reduction_layouts(shape, dim, dtype, keepdim, op):
    inp = (1 + torch.randn(shape, device=flag_gems.device) * 0.03).to(dtype)
    reference_input = inp.cpu()
    if op == "min":
        actual = getattr(flag_gems, op + "_dim")(inp, dim, keepdim)
        reference = getattr(torch, op)(reference_input, dim, keepdim)
    elif op == "prod":
        actual = flag_gems.prod_dim(inp, dim, keepdim)
        reference = torch.prod(reference_input.double(), dim, keepdim).to(dtype)
    else:
        actual = getattr(flag_gems, op)(inp, dim=dim, keepdim=keepdim)
        reference = getattr(torch, op)(reference_input, dim=dim, keepdim=keepdim)
    if isinstance(actual, tuple):
        for result, expected in zip(actual, reference):
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    else:
        tolerance = max(1.3e-6, 2 * torch.finfo(dtype).eps) if op == "prod" else 0
        torch.testing.assert_close(
            actual.cpu(), reference, rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize("op", ["min"])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_reduction_ties_nan_indices(op, dim):
    inp = torch.ones((3, 37, 9), device=flag_gems.device)
    inp.select(dim, inp.size(dim) - 1).fill_(float("nan"))
    reference = getattr(torch, op)(inp.cpu(), dim)
    actual = getattr(flag_gems, op + "_dim")(inp, dim)
    torch.testing.assert_close(actual.values.cpu(), reference.values, equal_nan=True)
    torch.testing.assert_close(actual.indices.cpu(), reference.indices, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
def test_index_select_strided_index(dim, dtype):
    inp = torch.randn((7, 13, 5), dtype=dtype, device=flag_gems.device)
    storage = torch.tensor([0, 0, inp.size(dim) - 1, 0, 0, 0], device=inp.device)
    index = storage[::2]
    actual = flag_gems.index_select(inp, dim, index)
    reference = torch.index_select(inp.cpu(), dim, index.cpu())
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1])
def test_index_select_noncontiguous_input(dim):
    inp = torch.randn((7, 13), device=flag_gems.device).t()
    index = torch.tensor([0, inp.size(dim) - 1, 0], device=inp.device)
    actual = flag_gems.index_select(inp, dim, index)
    torch.testing.assert_close(
        actual.cpu(), torch.index_select(inp.cpu(), dim, index.cpu())
    )


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_index_add_duplicates(dim, dtype, inplace):
    inp = torch.randn((5, 7, 11), dtype=dtype, device=flag_gems.device)
    index = torch.tensor([1, 1, 3, 0], device=inp.device)
    shape = list(inp.shape)
    shape[dim] = index.numel()
    src = torch.randn(shape, dtype=dtype, device=inp.device)
    expected = inp.cpu().index_add(dim, index.cpu(), src.cpu(), alpha=0.5)
    actual = getattr(flag_gems, "index_add_" if inplace else "index_add")(
        inp, dim, index, src, alpha=0.5
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.002, atol=0.002)


def test_index_bounds_revalidated_after_storage_mutation():
    inp = torch.ones((3, 7), device=flag_gems.device)
    index = torch.tensor([0, 1], device=inp.device)
    src = torch.ones((3, 2), device=inp.device)
    flag_gems.index_add(inp, 1, index, src)
    index.data.fill_(7)
    with pytest.raises(AssertionError, match="0 <= index"):
        flag_gems.index_add(inp, 1, index, src)


@pytest.mark.parametrize("reduce", [None, "add"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_scatter_strided_source(reduce, dtype):
    if reduce is not None and dtype == torch.bfloat16:
        inp = torch.ones((5, 11), dtype=dtype, device=flag_gems.device)
        index = torch.zeros((5, 7), dtype=torch.int64, device=inp.device)
        src = torch.ones((5, 7), dtype=dtype, device=inp.device)
        with pytest.raises(AssertionError, match="Unsupported operation"):
            flag_gems.scatter(inp, 1, index, src, reduce=reduce)
        return
    inp = torch.randn((5, 11), dtype=dtype, device=flag_gems.device)
    src = torch.randn((10, 14), dtype=dtype, device=inp.device)[::2, ::2]
    index = torch.arange(7, device=inp.device).expand(5, 7).contiguous()
    expected = torch.scatter(
        inp.cpu(), 1, index.cpu(), src.cpu(), **({"reduce": reduce} if reduce else {})
    )
    actual = flag_gems.scatter(inp, 1, index, src, reduce=reduce)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_fill_broadcast_and_alias(broadcast, dtype):
    inp = torch.randn((5, 13, 7), dtype=dtype, device=flag_gems.device)
    shape = (1, 13, 1) if broadcast else inp.shape
    mask = torch.rand(shape, device=inp.device) < 0.3
    expected = inp.cpu().masked_fill(mask.cpu(), 0.5)
    actual = flag_gems.masked_fill_(inp, mask, 0.5)
    assert actual is inp
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(3, 97), (7, 5003), (2, 32771)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_log_softmax_additional_widths(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    actual = flag_gems.log_softmax(inp, -1)
    expected = torch.log_softmax(inp.cpu(), -1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("count", [0, 3, 37])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_nll_loss_empty_weighted_and_ignored(count, reduction):
    inp = torch.randn((count, 13), device=flag_gems.device)
    target = torch.arange(count, device=inp.device) % 13
    if count:
        target[0] = -100
    weight = torch.rand((13,), device=inp.device)
    actual = flag_gems.nll_loss_forward(inp, target, weight, reduction, -100)
    expected = torch.ops.aten.nll_loss_forward(
        inp.cpu(), target.cpu(), weight.cpu(), reduction, -100
    )
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference, equal_nan=True)


@pytest.mark.parametrize("op", ["all", "any"])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("dtype", DTYPES)
def test_boolean_reduction_zero_nan_and_layout(op, dim, dtype):
    inp = torch.ones((3, 17, 9), dtype=dtype, device=flag_gems.device)
    inp[0, 0, 0] = 0
    inp[-1, -1, -1] = float("nan")
    actual = getattr(flag_gems, op + "_dim")(inp, dim, True)
    expected = getattr(torch, op)(inp.cpu(), dim, True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("op", ["all", "any"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_boolean_reduction_reads_late_deciding_values(op, dtype):
    inp = torch.zeros((2, 97, 11), dtype=dtype, device=flag_gems.device)
    inp[:, -1, :] = 1
    actual = getattr(flag_gems, op + "_dim")(inp, 1)
    expected = getattr(torch, op)(inp.cpu(), 1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
