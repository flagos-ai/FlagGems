# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import warnings

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

KEEPDIM = [False, True]


def _unique_input(shape, dim, dtype):
    """Distinct values along ``dim``, so the median index is unambiguous."""
    base = torch.arange(
        torch.Size(shape).numel(), device=flag_gems.device, dtype=torch.int64
    ).reshape(shape)
    order = torch.argsort(torch.rand(shape, device=flag_gems.device), dim=dim)
    return torch.gather(base, dim, order).to(dtype)


def _selected_along_dim(inp, dim, indices, keepdim):
    """Elements that ``indices`` actually points at."""
    dim = dim % inp.ndim
    idx = indices if keepdim else indices.unsqueeze(dim)
    picked = torch.gather(inp.cpu(), dim, idx.cpu())
    return picked if keepdim else picked.squeeze(dim)


def _call_median_dim(inp, dim, keepdim, equal_nan=False, exact_indices=True):
    """Reference against ATen; compare indices only when they are well defined."""
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame: aten::median.dim has no usable GCU kernel; the native "
            "device reference aborts the process (SIGABRT); --ref cpu covers the case"
        )
    # Ascend aclnnMedianDim rejects reduction size 1 for bfloat16 (EZ1001).
    use_cpu_ref = (
        flag_gems.vendor_name == "ascend"
        and inp.dtype == torch.bfloat16
        and inp.ndim > 0
        and inp.shape[dim] == 1
    )
    ref_inp = inp.cpu() if use_cpu_ref else utils.to_reference(inp)
    ref = torch.median(ref_inp, dim=dim, keepdim=keepdim)

    result = flag_gems.median_dim(inp, dim=dim, keepdim=keepdim)

    assert result.values.device == inp.device and result.values.dtype == inp.dtype
    assert result.indices.device == inp.device and result.indices.dtype == torch.int64
    assert result.values.shape == result.indices.shape
    assert result.values.shape == ref.values.shape
    assert result.indices.shape == ref.indices.shape
    utils.gems_assert_equal(result.values, ref.values, equal_nan=equal_nan)
    assert tuple(result.values.shape) == tuple(ref.values.shape)
    assert tuple(result.indices.shape) == tuple(ref.indices.shape)
    # Observe that each index selects its reported value on CPU, after checking
    # the original target metadata above. This also covers backends whose
    # gather implementation does not accept the input dtype.
    utils.gems_assert_equal(
        _selected_along_dim(inp, dim, result.indices, keepdim),
        result.values.cpu(),
        equal_nan=equal_nan,
    )
    if exact_indices:
        utils.gems_assert_equal(result.indices, ref.indices)
    return result


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
)
def test_median_dim(dim, keepdim, dtype):
    inp = _unique_input((9, 7), dim, dtype)
    _call_median_dim(inp, dim, keepdim)


# The shape/dim/value-range sweep. Reduction widths stay inside the limits the
# Triton selection paths implement for every dtype (each shape[dim] is small),
# while the outer ranks cover 1-5 D model-like layouts. Range inputs collide
# heavily on the narrow int dtypes, so indices are validated only against the
# values they select, never against ATen's exact pick.
MEDIAN_DIM_SHAPES = [
    ((1,), 0),
    ((256,), 0),
    ((1024, 1024), 0),
    ((20, 320, 15), 1),
    ((16, 128, 64, 60), 2),
    ((16, 7, 57, 32, 29), -1),
]


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
)
@pytest.mark.parametrize("shape, dim", MEDIAN_DIM_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_median_dim_range_sweep(shape, dim, keepdim, dtype, value_range):
    torch.manual_seed(0)
    inp = utils.make_range_input(shape, dtype, value_range)
    _call_median_dim(inp, dim, keepdim, exact_indices=False)


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
)
def test_median_dim_negative_dim_sweep(keepdim, dtype):
    """Every negative dim index of a 3D tensor must match its ATen result."""
    torch.manual_seed(0)
    inp = utils.make_range_input((20, 320, 15), dtype, (-1, 1))
    for dim in (-1, -2, -3):
        _call_median_dim(inp, dim, keepdim, exact_indices=False)


@pytest.mark.median_dim
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_median_dim_noncontiguous(dtype):
    """A transposed, strided view must reduce the same elements as its copy."""
    torch.manual_seed(0)
    base = torch.rand((32, 64, 3), dtype=dtype, device=flag_gems.device)
    inp = base.permute(2, 0, 1)[::2]
    _call_median_dim(inp, 1, True, exact_indices=False)


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_median_dim_keepdim_shapes(keepdim, dtype):
    inp = _unique_input((9, 7), 1, dtype)
    result = _call_median_dim(inp, 1, keepdim)

    expected = (9, 1) if keepdim else (9,)
    assert tuple(result.values.shape) == expected
    assert tuple(result.indices.shape) == expected


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_dim_ties(keepdim):
    """Integer inputs collide often.  ATen does not pin which of several equal
    elements the index refers to, so only the reported values are compared
    exactly; the index is checked to select the value it claims."""
    inp = torch.randint(0, 6, (5, 9), device=flag_gems.device).to(torch.int32)
    _call_median_dim(inp, 1, keepdim, exact_indices=False)


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_dim_strided_nonlast_reduction(keepdim):
    """Reducing dim 0 of a (384, 7) tensor exercises the strided input path,
    where the reduction axis is not the innermost one."""
    inp = _unique_input((384, 7), 0, torch.float32)
    _call_median_dim(inp, 0, keepdim)


@pytest.mark.median_dim
@pytest.mark.parametrize(
    "values, expected",
    [
        ([1.0, 2.0, 3.0, 4.0], (2.0, 1)),
        ([4.0, 3.0, 2.0, 1.0], (2.0, 2)),
        ([2.0, 2.0, 3.0, 4.0], (2.0, 0)),
        ([1.0, 2.0, 2.0, 2.0], (2.0, 1)),
        ([5.0, 5.0, 5.0, 5.0], (5.0, 0)),
    ],
)
def test_median_dim_even_count_picks_lower_middle(values, expected):
    inp = torch.tensor(values, dtype=torch.float32, device=flag_gems.device)

    result = flag_gems.median_dim(inp, dim=0)

    value, index = expected
    utils.gems_assert_equal(
        result.values, utils.to_reference(torch.full_like(result.values, value))
    )
    utils.gems_assert_equal(
        result.indices, utils.to_reference(torch.full_like(result.indices, index))
    )


@pytest.mark.median_dim
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_median_dim_propagates_nan(dtype):
    inp = torch.tensor([1.0, float("nan"), 3.0], dtype=dtype, device=flag_gems.device)
    _call_median_dim(inp, 0, False, equal_nan=True)


@pytest.mark.median_dim
def test_median_dim_scalar_input():
    inp = torch.tensor(3.0, dtype=torch.float32, device=flag_gems.device)

    result = flag_gems.median_dim(inp, dim=0)

    assert result.values.ndim == 0 and result.indices.ndim == 0
    utils.gems_assert_equal(
        result.values, utils.to_reference(torch.full_like(result.values, 3.0))
    )
    utils.gems_assert_equal(
        result.indices, utils.to_reference(torch.zeros_like(result.indices))
    )


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_dim_empty_reduction_dim_raises(keepdim):
    """ATen rejects a reduction dim of size 0 rather than returning empty."""
    inp = torch.empty((0, 4), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(IndexError):
        flag_gems.median_dim(inp, dim=0, keepdim=keepdim)


@pytest.mark.median_dim
@pytest.mark.parametrize("shape, dim", [((3, 0, 5), 0), ((3, 0, 5), 2), ((0, 4), 1)])
def test_median_dim_empty_but_nonzero_reduction(shape, dim):
    """Zero elements overall, but the reduced axis is not the empty one."""
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)

    result = flag_gems.median_dim(inp, dim=dim)

    ref = torch.median(utils.to_reference(inp), dim=dim)
    utils.gems_assert_equal(result.values, ref.values)
    utils.gems_assert_equal(result.indices, ref.indices)


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_dim_named_dim_preserves_names(keepdim):
    """``dim`` may be given as a name, and the surviving names are kept."""
    if flag_gems.vendor_name == "enflame" and not all(
        hasattr(torch.Tensor, api) for api in ("refine_names", "rename", "names")
    ):
        pytest.skip(
            "enflame: this torch build removes the named-tensor API "
            "(Tensor.names/rename/refine_names), so named cases cannot run"
        )
    inp = torch.randn((32, 7), dtype=torch.float32, device=flag_gems.device)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Named tensors and all their associated APIs are an experimental feature",
            category=UserWarning,
        )
        inp = inp.refine_names("reduce", "feature")

    ref = torch.median(utils.to_reference(inp.rename(None)), dim=0, keepdim=keepdim)
    result = flag_gems.median_dim(inp, dim="reduce", keepdim=keepdim)

    expected_names = ("reduce", "feature") if keepdim else ("feature",)
    assert result.values.names == expected_names
    assert result.indices.names == expected_names
    utils.gems_assert_equal(result.values.rename(None), ref.values)
    utils.gems_assert_equal(result.indices.rename(None), ref.indices)


@pytest.mark.median_dim
def test_median_dim_log(caplog):
    inp = _unique_input((9, 7), 1, torch.float32)
    with caplog.at_level(
        logging.DEBUG, logger=utils.gems_log_logger(flag_gems.median_dim)
    ):
        _call_median_dim(inp, 1, False)
    prefix = utils.gems_log_prefix(flag_gems.median_dim)
    assert (
        f"{prefix} MEDIAN_DIM" in caplog.text or f"{prefix} MEDIAN.DIM" in caplog.text
    )


@pytest.mark.median_dim
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_dim_nan_first_index_and_infinities(dtype, dim, keepdim):
    inp = torch.tensor(
        [
            [1.0, float("nan"), 3.0, float("nan")],
            [float("-inf"), -0.0, 0.0, float("inf")],
            [float("inf"), float("inf"), float("inf"), 1.0],
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    if dim == 0:
        inp = inp.transpose(0, 1).contiguous()
    res = _call_median_dim(inp, dim, keepdim, equal_nan=True, exact_indices=False)
    # Ascend's native sort preserves first-NaN and signed-zero tie-breaking.
    # Other backends may only guarantee the selected value.
    if flag_gems.vendor_name == "ascend":
        assert res.indices.reshape(-1)[0].item() == 1
        zero_val = res.values.reshape(-1)[1]
        assert bool(torch.signbit(zero_val.cpu()).item()) is True


@pytest.mark.median_dim
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("shape", [(2, 3, 1), (2, 5000, 1)])
def test_median_dim_trailing_unit_inner(shape, keepdim):
    inp = _unique_input(shape, 1, torch.float32)
    _call_median_dim(inp, 1, keepdim, exact_indices=False)


@pytest.mark.median_dim
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int32])
def test_median_dim_large_width(dtype):
    torch.manual_seed(0)
    inp = utils.make_range_input((4, 5000), dtype, (-100, 100))
    _call_median_dim(inp, -1, False, exact_indices=False)
