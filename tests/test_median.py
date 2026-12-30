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

import warnings

import pytest
import torch

import flag_gems
from flag_gems import median as gems_median
from flag_gems import median_dim as gems_median_dim
from flag_gems import median_dim_values as gems_median_dim_values
from flag_gems import median_out as gems_median_out

from . import accuracy_utils as utils
from . import conftest as cfg
from .accuracy_utils import _SKIP_FP64

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend BiShengIR does not implement tl.sort used by median forward kernels",
)

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DTYPES = [torch.float32, torch.int32]
    NO_DIM_SHAPES = [(5,), (3, 11)]
    DIM_CASES = [((3, 17), 1), ((3, 0, 5), 0)]
    KEEPDIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DTYPES = FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
    NO_DIM_SHAPES = [(1,), (3,), (10,), (3, 4), (2, 5, 9), (131,), (256,)]
    DIM_CASES = [
        ((9,), 0),
        ((10,), -1),
        ((2, 5), 0),
        ((19, 23), 0),
        ((19, 23), 1),
        ((4, 6, 9), 1),
        ((4, 6, 9), -1),
        ((3, 0, 5), 0),
        ((0, 4), 1),
    ]
    KEEPDIM = [True, False]


def _make_input(shape, dtype):
    if not dtype.is_floating_point:
        numel = 1
        for size in shape:
            numel *= size
        if numel == 0:
            return torch.empty(shape, dtype=dtype, device=flag_gems.device)
        if dtype == torch.uint8:
            # uint8 cannot represent the negative side of the default range.
            vals = torch.arange(numel, device=flag_gems.device, dtype=torch.int64)
            return (vals % numel).reshape(shape).to(dtype)
        vals = torch.arange(numel, device=flag_gems.device, dtype=torch.int64)
        vals = (vals * 37) % numel - numel // 2
        return vals.reshape(shape).to(dtype)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _has_unique_median_indices(inp, dim, values, keepdim):
    if inp.ndim == 0:
        return True

    dim = dim % inp.ndim
    compare_values = values if keepdim else values.unsqueeze(dim)
    if inp.dtype.is_floating_point:
        value_matches = (inp == compare_values) | (
            torch.isnan(inp) & torch.isnan(compare_values)
        )
    else:
        value_matches = inp == compare_values
    return bool(torch.all(torch.count_nonzero(value_matches, dim=dim) == 1).item())


def _assert_indices_select_values(inp, dim, values, indices, *, keepdim, equal_nan):
    if inp.ndim == 0:
        flag_gems.testing.assert_equal(indices, torch.zeros_like(indices))
        return

    dim = dim % inp.ndim
    gather_indices = indices if keepdim else indices.unsqueeze(dim)
    try:
        gathered = torch.gather(inp, dim, gather_indices)
        expected = values if keepdim else values.unsqueeze(dim)
    except RuntimeError:
        # Kunlunxin has no gather kernel for (integer value dtype, int64 index)
        # pairs. This is a test-side reference computation only, so redo it on
        # the host there rather than reporting the operator as failed; other
        # backends must keep seeing the error.
        if flag_gems.vendor_name != "kunlunxin":
            raise
        gathered = torch.gather(inp.cpu(), dim, gather_indices.cpu())
        expected = (values if keepdim else values.unsqueeze(dim)).cpu()
    flag_gems.testing.assert_equal(gathered, expected, equal_nan=equal_nan)


def _assert_median_dim_equal(
    res,
    ref,
    dtype,
    *,
    equal_nan=False,
    exact_indices=None,
    inp=None,
    dim=None,
    keepdim=False,
):
    res_values, res_indices = res
    ref_values, ref_indices = ref
    if exact_indices is None:
        exact_indices = res_indices.device == ref_indices.device
    if exact_indices and inp is not None and dim is not None:
        exact_indices = _has_unique_median_indices(inp, dim, res_values, keepdim)
    utils.gems_assert_equal(res_values, ref_values, equal_nan=equal_nan)
    if inp is not None and dim is not None:
        _assert_indices_select_values(
            inp, dim, res_values, res_indices, keepdim=keepdim, equal_nan=equal_nan
        )
    if exact_indices:
        utils.gems_assert_equal(res_indices, ref_indices)
    assert tuple(res_values.shape) == tuple(ref_values.shape)
    assert tuple(res_indices.shape) == tuple(ref_indices.shape)


@pytest.mark.median
@pytest.mark.parametrize("shape", NO_DIM_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_median_no_dim(shape, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.median
@pytest.mark.parametrize("shape, dim", DIM_CASES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_dim(shape, dim, keepdim, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=dim, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=dim, keepdim=keepdim)

    _assert_median_dim_equal(res_out, ref_out, dtype, inp=inp, dim=dim, keepdim=keepdim)


@pytest.mark.median
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_nan(dtype):
    inp = torch.tensor(
        [
            [float("nan"), -2.0, 5.0, 1.0, 8.0],
            [4.0, 3.0, 2.0, float("nan"), 1.0],
            [float("nan"), float("nan"), 9.0, 7.0, 6.0],
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_no_dim = torch.median(ref_inp)
    res_no_dim = gems_median(inp)
    utils.gems_assert_equal(res_no_dim, ref_no_dim, equal_nan=True)

    ref_dim = torch.median(ref_inp, dim=1)
    res_dim = gems_median_dim(inp, dim=1)
    _assert_median_dim_equal(res_dim, ref_dim, dtype, equal_nan=True, inp=inp, dim=1)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(65,), (129,), (257,), (16, 64)])
def test_median_no_dim_lastdim_sort(dtype, shape):
    numel = 1
    for size in shape:
        numel *= size
    inp = torch.arange(numel, dtype=torch.float32, device=flag_gems.device)
    inp = ((inp * 17) % numel - numel // 2).reshape(shape).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [65, 257, 1024])
def test_median_no_dim_lastdim_sort_nan(dtype, width):
    inp = torch.randn((width,), dtype=dtype, device=flag_gems.device)
    inp[0] = float("nan")
    inp[width // 2] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    assert torch.isnan(res_out).item()


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [64, 256])
def test_median_no_dim_direct_flat_nan(dtype, width):
    inp = torch.randn((width,), dtype=dtype, device=flag_gems.device)
    inp[0] = float("nan")
    inp[width - 1] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    assert torch.isnan(res_out).item()


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_tie_lower_median(dtype, keepdim):
    inp = torch.tensor(
        [[5, 1, 5, 9, 2], [4, 4, 4, 1, 8], [7, 0, 7, 0, 7]],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        exact_indices=False,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_direct_duplicate_indices_select_value(dtype):
    base = torch.tensor(
        [15, *range(15), 15, *range(16, 31)],
        dtype=dtype,
        device=flag_gems.device,
    )
    inp = base[:, None].repeat(1, 4)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0)
    res_out = gems_median_dim(inp, dim=0)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=0
    )


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
@pytest.mark.parametrize("reduction_size", [32, 64, 65, 128, 144, 256, 257])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_reduction_boundary_dim0(dtype, reduction_size):
    inp = _make_input((reduction_size, 33), dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0)
    res_out = gems_median_dim(inp, dim=0)

    _assert_median_dim_equal(res_out, ref_out, dtype, inp=inp, dim=0)


@pytest.mark.median
@pytest.mark.parametrize(
    "shape, keepdim",
    [
        ((144, 8192), False),
        ((32, 384, 128), True),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int16,
        torch.int32,
        torch.int64,
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_direct_public_shapes_dim0(dtype, shape, keepdim):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=0, keepdim=keepdim)

    _assert_median_dim_equal(res_out, ref_out, dtype, inp=inp, dim=0, keepdim=keepdim)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("reduction_size", [32, 144, 256])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_direct_nan_first_index_dim0(dtype, reduction_size, keepdim):
    inp = torch.randn((reduction_size, 4), dtype=dtype, device=flag_gems.device)
    expected_indices = torch.tensor(
        [0, reduction_size // 2, reduction_size - 1, 0], device=flag_gems.device
    )
    inp[0, 0] = float("nan")
    inp[min(7, reduction_size - 1), 0] = float("nan")
    inp[reduction_size // 2, 1] = float("nan")
    inp[reduction_size - 1, 2] = float("nan")
    inp[:, 3] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=0, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
        exact_indices=False,
        inp=inp,
        dim=0,
        keepdim=keepdim,
    )
    flag_gems.testing.assert_equal(res_out.indices.reshape(-1), expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32]
)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_direct_non_contiguous_dim0(dtype, keepdim):
    base = _make_input((5, 33, 144), dtype)
    inp = base.permute(2, 0, 1)
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=0, keepdim=keepdim)

    _assert_median_dim_equal(res_out, ref_out, dtype, inp=inp, dim=0, keepdim=keepdim)


@pytest.mark.skipif(
    not all(hasattr(torch.Tensor, api) for api in ("refine_names", "rename", "names")),
    reason="Not supported",
)
@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_direct_named_dim0_preserves_names(keepdim):
    inp = torch.randn((32, 7), dtype=torch.float32, device=flag_gems.device)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Named tensors and all their associated APIs are an experimental feature",
            category=UserWarning,
        )
        inp = inp.refine_names("reduce", "feature")
    ref_inp = utils.to_reference(inp.rename(None))

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim="reduce", keepdim=keepdim)

    expected_names = ("reduce", "feature") if keepdim else ("feature",)
    assert res_out.values.names == expected_names
    assert res_out.indices.names == expected_names
    _assert_median_dim_equal(
        (res_out.values.rename(None), res_out.indices.rename(None)),
        ref_out,
        torch.float32,
        inp=inp.rename(None),
        dim=0,
        keepdim=keepdim,
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_median_empty_no_dim(dtype):
    inp = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=dtype.is_floating_point)


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float64, marks=_SKIP_FP64), torch.int8, torch.uint8]
)
def test_median_extra_no_dim_dtypes(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.float64:
        pytest.skip("Issue #5253: Not supported")
    if flag_gems.vendor_name == "enflame" and dtype == torch.float64:
        pytest.skip("Not supported float64")
    inp = _make_input((9,), dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out)


def _bool_no_dim_reference(inp):
    """Reference value for a no-dim bool median.

    Other backends keep the eager reference.  Kunlunxin has none for this
    input: the call is redirected to CPU, which has no bool kernel
    (`median_cpu ... Bool`), so the lower median of the flattened tensor is
    computed on the host instead.  A no-dim bool median carries no indices, so
    that closed form is a complete oracle.
    """
    if flag_gems.vendor_name != "kunlunxin":
        return torch.median(inp)
    flat = inp.detach().to("cpu").reshape(-1)
    return torch.sort(flat).values[(flat.numel() - 1) // 2]


@pytest.mark.median
def test_median_bool_no_dim():
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("bool median no-dim is CUDA-specific in native PyTorch")

    inp = torch.tensor([True, False, True], device=flag_gems.device)
    ref_out = _bool_no_dim_reference(inp)
    res_out = gems_median(inp)

    assert res_out.dtype == ref_out.dtype
    assert res_out.device == inp.device
    assert res_out.item() == ref_out.item()


@pytest.mark.median
def test_median_bool_no_dim_full_registration():
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("bool median no-dim is CUDA-specific in native PyTorch")

    inp = torch.tensor([True, False, True, False, True], device=flag_gems.device)
    ref_out = _bool_no_dim_reference(inp)
    res_out = gems_median(inp)

    assert res_out.dtype == ref_out.dtype
    assert res_out.device == inp.device
    assert res_out.item() == ref_out.item()


@pytest.mark.median
@pytest.mark.parametrize("width", [257, 1025, 8193])
def test_median_bool_no_dim_large(width):
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("bool median no-dim is CUDA-specific in native PyTorch")

    vals = torch.arange(width, device=flag_gems.device)
    inp = (vals * 37) % 5 < 3
    ref_out = _bool_no_dim_reference(inp)
    res_out = gems_median(inp)

    assert res_out.dtype == ref_out.dtype
    assert res_out.device == inp.device
    assert res_out.item() == ref_out.item()


@pytest.mark.median
def test_median_bool_no_dim_beyond_old_flat_limit():
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("bool median no-dim is CUDA-specific in native PyTorch")

    width = 1024 * 1024 + 1
    vals = torch.arange(width, device=flag_gems.device)
    inp = vals % 5 < 3
    ref_out = _bool_no_dim_reference(inp)
    res_out = gems_median(inp)

    assert res_out.dtype == ref_out.dtype
    assert res_out.device == inp.device
    assert res_out.item() == ref_out.item()


@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", [0, 1])
def test_median_bool_dim_count_selects_first_index(dim, keepdim):
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("bool median dim is CUDA-specific in native PyTorch")

    width = 2049
    row_false = torch.ones(width, dtype=torch.bool, device=flag_gems.device)
    row_false[3 : 3 + width // 2 + 1] = False
    row_true = torch.zeros(width, dtype=torch.bool, device=flag_gems.device)
    row_true[7 : 7 + width // 2 + 1] = True
    row_all_true = torch.ones(width, dtype=torch.bool, device=flag_gems.device)
    rows = torch.stack((row_false, row_true, row_all_true))
    inp = rows if dim == 1 else rows.T.contiguous()

    expected_values = torch.tensor(
        [False, True, True], dtype=torch.bool, device=flag_gems.device
    )
    expected_indices = torch.tensor(
        [3, 7, 0], dtype=torch.int64, device=flag_gems.device
    )
    if keepdim:
        expected_values = expected_values.unsqueeze(dim)
        expected_indices = expected_indices.unsqueeze(dim)

    res_out = gems_median_dim(inp, dim=dim, keepdim=keepdim)

    flag_gems.testing.assert_equal(res_out.values, expected_values)
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)


@pytest.mark.median
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_full_registration_nan_semantics():
    inp = torch.tensor(
        [[3.0, 1.0, 2.0], [float("nan"), 4.0, 5.0]],
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_no_dim = torch.median(ref_inp)
    res_no_dim = gems_median(inp)
    utils.gems_assert_equal(res_no_dim, ref_no_dim, equal_nan=True)

    ref_dim = torch.median(ref_inp, dim=1)
    res_dim = gems_median_dim(inp, dim=1)
    _assert_median_dim_equal(
        res_dim, ref_dim, torch.float32, equal_nan=True, inp=inp, dim=1
    )


@pytest.mark.median
def test_median_empty_complex_no_dim():
    inp = torch.empty((0,), dtype=torch.complex64, device=flag_gems.device)
    res_out = gems_median(inp)

    assert res_out.dtype == torch.complex64
    assert torch.isnan(res_out.real)
    assert res_out.imag == 0


@pytest.mark.median
def test_median_complex_nonempty_errors():
    inp = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64, device=flag_gems.device)

    with pytest.raises((RuntimeError, NotImplementedError)):
        gems_median(inp)

    with pytest.raises(NotImplementedError):
        gems_median_dim(inp, dim=0)


@pytest.mark.median
@pytest.mark.parametrize("shape, dim", [((3, 0, 5), 1), ((0, 4), 0)])
def test_median_empty_reduced_dim_raises(shape, dim):
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(IndexError):
        gems_median_dim(inp, dim=dim)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.bool, torch.complex64])
@pytest.mark.parametrize("shape, dim", [((3, 0, 5), 0), ((3, 0, 5), 2)])
def test_median_empty_output_unsupported_dtype(shape, dim, dtype):
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("empty-output bool/complex median semantics differ on CPU")

    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin has no eager reference for these inputs: the call is
        # redirected to CPU, which has no bool/complex median kernel.  An empty
        # output reduces nothing, so assert the contract directly: values keep
        # the input dtype, indices are int64, both keep the input device and the
        # input shape minus `dim`.
        res_out = gems_median_dim(inp, dim=dim)
        expected_shape = tuple(size for index, size in enumerate(shape) if index != dim)
        assert tuple(res_out.values.shape) == expected_shape
        assert tuple(res_out.indices.shape) == expected_shape
        assert res_out.values.dtype == dtype
        assert res_out.indices.dtype == torch.int64
        assert res_out.values.device == inp.device
        assert res_out.indices.device == inp.device
        return

    ref_out = torch.median(inp, dim=dim)
    res_out = gems_median_dim(inp, dim=dim)
    assert tuple(res_out.values.shape) == tuple(ref_out.values.shape)
    assert tuple(res_out.indices.shape) == tuple(ref_out.indices.shape)
    assert res_out.values.dtype == ref_out.values.dtype
    assert res_out.indices.dtype == ref_out.indices.dtype
    assert res_out.values.device == ref_out.values.device
    assert res_out.indices.device == ref_out.indices.device


@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_scalar_dim(keepdim):
    inp = torch.tensor(5.0, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=0, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out, ref_out, torch.float32, inp=inp, dim=0, keepdim=keepdim
    )


@pytest.mark.median
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_non_contiguous():
    base = torch.randn((5, 4, 6), dtype=torch.float32, device=flag_gems.device)
    inp = base.transpose(0, 2)
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp)

    ref_no_dim = torch.median(ref_inp)
    res_no_dim = gems_median(inp)
    utils.gems_assert_equal(res_no_dim, ref_no_dim)

    ref_dim = torch.median(ref_inp, dim=0)
    res_dim = gems_median_dim(inp, dim=0)
    _assert_median_dim_equal(res_dim, ref_dim, torch.float32, inp=inp, dim=0)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize(
    "shape, dim, keepdim",
    [
        ((2, 3, 4, 5), 2, False),
        ((2, 3, 4, 5, 6), -2, True),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_high_dim_semantics(dtype, shape, dim, keepdim):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=dim, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=dim, keepdim=keepdim)

    _assert_median_dim_equal(res_out, ref_out, dtype, inp=inp, dim=dim, keepdim=keepdim)


@pytest.mark.median
@pytest.mark.parametrize("width", [257, 5001])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_large_width(width):
    inp = torch.randn((2, width), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(res_out, ref_out, torch.float32, inp=inp, dim=1)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.skipif(flag_gems.vendor_name == "enflame", reason="Not supported float64")
@pytest.mark.median
@pytest.mark.parametrize("width", [257, 1024, 4096])
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_float64_key_select(width, keepdim):
    vals = torch.arange(3 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 7919) % (3 * width)) - width
    inp = vals.reshape(3, width).to(torch.float64) / 3.0
    inp[0, 0] = float("-inf")
    inp[0, width - 1] = float("inf")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        torch.float64,
        exact_indices=False,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.skipif(flag_gems.vendor_name == "enflame", reason="Not supported float64")
@pytest.mark.median
@pytest.mark.parametrize("width", [640, 4096])
@_SKIP_FP64
def test_median_float64_key_select_nan_first_index(width):
    inp = torch.randn((3, width), dtype=torch.float64, device=flag_gems.device)
    expected_indices = torch.tensor([0, width // 2, width - 1], device=flag_gems.device)
    inp[0, 0] = float("nan")
    inp[0, min(width - 1, 17)] = float("nan")
    inp[1, width // 2] = float("nan")
    inp[2, width - 1] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        torch.float64,
        equal_nan=True,
        exact_indices=False,
        inp=inp,
        dim=1,
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32]
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_extended_lastdim_width(dtype):
    width = 8193
    vals = torch.arange(2 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 9973) % (3 * width)) - width
    inp = vals.reshape(2, width).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype,width",
    [
        (torch.float16, 65),
        (torch.float16, 129),
        (torch.bfloat16, 65),
        (torch.bfloat16, 129),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_lastdim_sort_unique_exact_index(dtype, width):
    rank = (width - 1) // 2
    first = torch.arange(width, dtype=dtype, device=flag_gems.device)
    # Kunlunxin has no `roll` kernel for every integer dtype, so the rolled row
    # is built on the host there; this is test input construction, and other
    # backends keep the device-side call.
    if flag_gems.vendor_name == "kunlunxin":
        second = torch.arange(width, dtype=dtype).roll(7).to(flag_gems.device)
    else:
        second = torch.arange(width, dtype=dtype, device=flag_gems.device).roll(7)
    inp = torch.stack((first, second))
    expected_indices = torch.tensor([rank, (rank + 7) % width], device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=True, inp=inp, dim=1
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_lastdim_sort_1536_unique_exact_index(dtype, keepdim):
    width = 1536
    rank = (width - 1) // 2
    first = torch.arange(width, dtype=dtype, device=flag_gems.device)
    second = torch.arange(width, dtype=dtype, device=flag_gems.device).roll(13)
    inp = torch.stack((first, second))
    expected_indices = torch.tensor(
        [rank, (rank + 13) % width], device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        exact_indices=True,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )
    flag_gems.testing.assert_equal(res_out.indices.reshape(-1), expected_indices)


@pytest.mark.median
@pytest.mark.parametrize("width", [257, 258, 640, 1023, 1024, 1025, 1536, 2048, 2049])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp32_key_select_boundaries(width):
    vals = torch.arange(4 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 7919) % (3 * width)) - width
    inp = vals.reshape(4, width).to(torch.float32)
    inp[0, 0] = float("-inf")
    inp[0, width - 1] = float("inf")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, torch.float32, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("width", [257, 258, 640, 1023, 1024, 1536, 2048])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp32_key_select_unique_exact_index(width, keepdim):
    rank = (width - 1) // 2
    first = torch.arange(width, dtype=torch.float32, device=flag_gems.device)
    second = torch.arange(width, dtype=torch.float32, device=flag_gems.device).roll(23)
    inp = torch.stack((first, second))
    expected_indices = torch.tensor(
        [rank, (rank + 23) % width], device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        torch.float32,
        exact_indices=True,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )
    flag_gems.testing.assert_equal(res_out.indices.reshape(-1), expected_indices)


@pytest.mark.median
@pytest.mark.parametrize("width", [640, 1536])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp32_key_select_nan_first_index(width):
    inp = torch.randn((4, width), dtype=torch.float32, device=flag_gems.device)
    expected_indices = torch.tensor(
        [0, 511, min(512, width - 1), width - 1], device=flag_gems.device
    )
    inp[0, 0] = float("nan")
    inp[0, min(width - 1, 17)] = float("nan")
    inp[1, 511] = float("nan")
    inp[2, min(512, width - 1)] = float("nan")
    inp[3, width - 1] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        torch.float32,
        equal_nan=True,
        exact_indices=False,
        inp=inp,
        dim=1,
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp32_key_select_duplicates_infinities_and_zeros():
    width = 640
    rows = []

    duplicate = torch.arange(width, dtype=torch.float32, device=flag_gems.device)
    duplicate[0] = 319
    duplicate[511] = 319
    rows.append(duplicate)

    infinities = torch.linspace(
        -10, 10, width, dtype=torch.float32, device=flag_gems.device
    )
    infinities[:40] = float("-inf")
    infinities[-40:] = float("inf")
    rows.append(infinities.roll(71))

    zeros = torch.arange(width, dtype=torch.float32, device=flag_gems.device) - 320
    zeros[0] = -0.0
    zeros[1] = 0.0
    rows.append(zeros.roll(9))

    inp = torch.stack(rows)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, torch.float32, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("width", [640, 1536])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp32_key_select_signed_zero_bits(width):
    neg_balanced = torch.full(
        (width,), -0.0, dtype=torch.float32, device=flag_gems.device
    )
    neg_balanced[width // 2 :] = 0.0
    pos_biased = torch.full((width,), 0.0, dtype=torch.float32, device=flag_gems.device)
    pos_biased[: width // 2 - 1] = -0.0
    inp = torch.stack((neg_balanced.roll(37), pos_biased.roll(53)))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, torch.float32, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [512, 513, 640, 1024, 1025, 1536, 2048, 2049])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_boundaries(dtype, width):
    vals = torch.arange(4 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 6151) % (3 * width)) - width
    inp = vals.reshape(4, width).to(dtype)
    inp[0, 0] = float("-inf")
    inp[0, width - 1] = float("inf")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("width", [640, 1025, 1536, 2048])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_fp16_key_select_unique_exact_index(width, keepdim):
    rank = (width - 1) // 2
    first = torch.arange(width, dtype=torch.float16, device=flag_gems.device)
    second = torch.arange(width, dtype=torch.float16, device=flag_gems.device).roll(29)
    inp = torch.stack((first, second))
    expected_indices = torch.tensor(
        [rank, (rank + 29) % width], device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        torch.float16,
        exact_indices=True,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )
    flag_gems.testing.assert_equal(res_out.indices.reshape(-1), expected_indices)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [640, 1025, 1536, 2048])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_nan_first_index(dtype, width):
    inp = torch.randn((5, width), dtype=dtype, device=flag_gems.device)
    expected_indices = torch.tensor(
        [0, 511, min(1024, width - 1), width - 1, 0], device=flag_gems.device
    )
    inp[0, 0] = float("nan")
    inp[0, min(width - 1, 17)] = float("nan")
    inp[1, 511] = float("nan")
    inp[2, min(1024, width - 1)] = float("nan")
    inp[3, width - 1] = float("nan")
    inp[4].fill_(float("nan"))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
        exact_indices=False,
        inp=inp,
        dim=1,
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_width640_keepdim(dtype, keepdim):
    width = 640
    vals = torch.arange(5 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 3203) % (4 * width)) - 2 * width
    inp = vals.reshape(5, width).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=-1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=-1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        exact_indices=False,
        inp=inp,
        dim=-1,
        keepdim=keepdim,
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_duplicates_infinities_and_zeros(dtype):
    width = 1536
    rows = []

    duplicate = torch.arange(width, dtype=torch.float32, device=flag_gems.device)
    duplicate[0] = 767
    duplicate[1111] = 767
    rows.append(duplicate.to(dtype))

    infinities = torch.linspace(
        -10, 10, width, dtype=torch.float32, device=flag_gems.device
    )
    infinities[:96] = float("-inf")
    infinities[-96:] = float("inf")
    rows.append(infinities.roll(97).to(dtype))

    zeros = torch.arange(width, dtype=torch.float32, device=flag_gems.device) - 768
    zeros[0] = -0.0
    zeros[1] = 0.0
    rows.append(zeros.roll(31).to(dtype))

    inp = torch.stack(rows)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [640, 1536])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_signed_zero_index_bits(dtype, width):
    neg_balanced = torch.full((width,), -0.0, dtype=dtype, device=flag_gems.device)
    neg_balanced[width // 2 :] = 0.0
    pos_biased = torch.full((width,), 0.0, dtype=dtype, device=flag_gems.device)
    pos_biased[: width // 2 - 1] = -0.0
    inp = torch.stack((neg_balanced.roll(37), pos_biased.roll(53)))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )
    try:
        gathered = torch.gather(inp, 1, res_out.indices.unsqueeze(1)).reshape(-1)
    except RuntimeError:
        # Kunlunxin's gather has no (integer dtype, int64 index) kernel; this is
        # a test-side reference computation, so redo it on the host there.
        if flag_gems.vendor_name != "kunlunxin":
            raise
        gathered = (
            torch.gather(inp.cpu(), 1, res_out.indices.cpu().unsqueeze(1))
            .reshape(-1)
            .to(inp.device)
        )
    flag_gems.testing.assert_equal(
        torch.signbit(gathered), torch.signbit(res_out.values)
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_f16_key_select_width640_nonlast_and_no_dim(dtype):
    width = 640
    inp_dim0 = torch.randn((width, 3), dtype=dtype, device=flag_gems.device)
    ref_dim0 = torch.median(utils.to_reference(inp_dim0), dim=0)
    res_dim0 = gems_median_dim(inp_dim0, dim=0)
    _assert_median_dim_equal(
        res_dim0, ref_dim0, dtype, exact_indices=False, inp=inp_dim0, dim=0
    )

    inp_flat = torch.randn((width,), dtype=dtype, device=flag_gems.device)
    ref_flat = torch.median(utils.to_reference(inp_flat))
    res_flat = gems_median(inp_flat)
    utils.gems_assert_equal(res_flat, ref_flat)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [65, 257, 1536, 5001])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_large_width_nan_first_index(dtype, width):
    inp = torch.randn((3, width), dtype=dtype, device=flag_gems.device)
    expected_indices = torch.tensor([0, width // 2, width - 1], device=flag_gems.device)
    inp[0, 0] = float("nan")
    inp[0, min(width - 1, 17)] = float("nan")
    inp[1, width // 2] = float("nan")
    inp[2, width - 1] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, equal_nan=True, exact_indices=False, inp=inp, dim=1
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype,width",
    [
        (torch.float32, 257),
        (torch.float32, 4096),
        (torch.float16, 1025),
        (torch.float16, 4096),
        (torch.bfloat16, 1025),
        (torch.bfloat16, 4096),
    ],
)
def test_median_no_dim_fallback_nan(dtype, width):
    inp = torch.randn((width,), dtype=dtype, device=flag_gems.device)
    inp[0] = float("nan")
    inp[width // 2] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp)
    res_out = gems_median(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    assert torch.isnan(res_out).item()


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_non_lastdim_fallback_nan_first_index(dtype, keepdim):
    width = 257
    inp = torch.randn((width, 3), dtype=dtype, device=flag_gems.device)
    expected_indices = torch.tensor([0, width // 2, width - 1], device=flag_gems.device)
    inp[0, 0] = float("nan")
    inp[17, 0] = float("nan")
    inp[width // 2, 1] = float("nan")
    inp[width - 1, 2] = float("nan")
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=0, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=0, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
        exact_indices=False,
        inp=inp,
        dim=0,
        keepdim=keepdim,
    )
    observed_indices = res_out.indices.reshape(-1)
    flag_gems.testing.assert_equal(observed_indices, expected_indices)
    assert torch.all(torch.isnan(res_out.values)).item()


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_strided_nonlast_large_reduction_semantics(dtype, keepdim):
    width = 384
    rank = (width - 1) // 2
    vals = torch.arange(3 * width * 5, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 37) % (5 * width)) - 2 * width
    inp = vals.reshape(3, width, 5).to(dtype)

    if dtype.is_floating_point:
        inp[0, 0, 0] = float("nan")
        inp[0, 17, 0] = float("nan")
        inp[2, width - 1, 1] = float("nan")
        zero_row = torch.empty((width,), dtype=dtype, device=flag_gems.device)
        zero_row[:rank] = -1.0
        zero_row[rank] = -0.0
        zero_row[rank + 1] = 0.0
        zero_row[rank + 2 :] = 1.0
        inp[1, :, 3] = zero_row
    else:
        info = torch.iinfo(dtype)
        inp[0, 0, 0] = info.min
        inp[0, width - 1, 0] = info.max
        inp[1, rank + 1, 3] = inp[1, rank, 3]

    ref_inp = utils.to_reference(inp)
    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim=1, keepdim=keepdim)

    _assert_median_dim_equal(
        res_out,
        ref_out,
        dtype,
        equal_nan=dtype.is_floating_point,
        exact_indices=False,
        inp=inp,
        dim=1,
        keepdim=keepdim,
    )

    if dtype.is_floating_point:
        observed_indices = res_out.indices.squeeze(1) if keepdim else res_out.indices
        observed_values = res_out.values.squeeze(1) if keepdim else res_out.values
        assert observed_indices[0, 0].item() == 0
        assert observed_indices[2, 1].item() == width - 1
        assert torch.isnan(observed_values[0, 0]).item()
        assert torch.isnan(observed_values[2, 1]).item()
        assert torch.signbit(observed_values[1, 3]).item()


@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_strided_nonlast_large_reduction_out(keepdim):
    inp = torch.randn((384, 7), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_shape = (1, 7) if keepdim else (7,)
    ref_values = torch.empty(ref_shape, dtype=torch.float32, device=ref_inp.device)
    ref_indices = torch.empty(ref_shape, dtype=torch.int64, device=ref_inp.device)
    values = torch.empty(ref_shape, dtype=torch.float32, device=inp.device)
    indices = torch.empty(ref_shape, dtype=torch.int64, device=inp.device)

    ref_out = torch.median(
        ref_inp, dim=0, keepdim=keepdim, out=(ref_values, ref_indices)
    )
    res_out = gems_median_dim_values(
        inp, dim=0, keepdim=keepdim, values=values, indices=indices
    )

    assert res_out.values.data_ptr() == values.data_ptr()
    assert res_out.indices.data_ptr() == indices.data_ptr()
    _assert_median_dim_equal(
        res_out, ref_out, torch.float32, inp=inp, dim=0, keepdim=keepdim
    )


@pytest.mark.skipif(
    not all(hasattr(torch.Tensor, api) for api in ("refine_names", "rename", "names")),
    reason="Not supported",
)
@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_strided_nonlast_named_dim_preserves_names(keepdim):
    inp = torch.randn((2, 384, 5), dtype=torch.float32, device=flag_gems.device)
    inp = inp.refine_names("batch", "reduce", "feature")
    ref_inp = utils.to_reference(inp.rename(None))

    ref_out = torch.median(ref_inp, dim=1, keepdim=keepdim)
    res_out = gems_median_dim(inp, dim="reduce", keepdim=keepdim)

    expected_names = ("batch", "reduce", "feature") if keepdim else ("batch", "feature")
    assert res_out.values.names == expected_names
    assert res_out.indices.names == expected_names
    _assert_median_dim_equal(
        (res_out.values.rename(None), res_out.indices.rename(None)),
        ref_out,
        torch.float32,
        inp=inp.rename(None),
        dim=1,
        keepdim=keepdim,
    )


@pytest.mark.median
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_large_width_duplicate_indices_select_value(dtype):
    width = 257
    midpoint = width // 2
    row = torch.arange(width, dtype=torch.int64, device=flag_gems.device)
    row[midpoint + 1] = midpoint
    if flag_gems.vendor_name == "enflame":
        # flip runs on the host: the device-side aten::flip rejects int64 on
        # this backend (topsop op_aten_flip.cc: "data type not support!"),
        # which aborts the process before the operator under test is called.
        flipped_row = row.cpu().flip(0).to(row.device)
    else:
        flipped_row = row.flip(0)
    inp = torch.stack((row, flipped_row)).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
@pytest.mark.parametrize("width", [65, 640, 1536, 2048, 2049])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_int_lastdim_select_boundaries(dtype, width):
    vals = torch.arange(4 * width, dtype=torch.int64, device=flag_gems.device)
    vals = ((vals * 9973) % (3 * width)) - width
    inp = vals.reshape(4, width).to(dtype)
    info = torch.iinfo(dtype)
    inp[0, 0] = info.min
    inp[0, width - 1] = info.max
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
@pytest.mark.parametrize("width", [65, 1536])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_int_lastdim_select_unique_exact_index(dtype, width):
    rank = (width - 1) // 2
    first = torch.arange(width, dtype=dtype, device=flag_gems.device)
    # Kunlunxin has no `roll` kernel for every integer dtype, so the rolled row
    # is built on the host there; this is test input construction, and other
    # backends keep the device-side call.
    if flag_gems.vendor_name == "kunlunxin":
        second = torch.arange(width, dtype=dtype).roll(7).to(flag_gems.device)
    else:
        second = torch.arange(width, dtype=dtype, device=flag_gems.device).roll(7)
    inp = torch.stack((first, second))
    expected_indices = torch.tensor([rank, (rank + 7) % width], device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=True, inp=inp, dim=1
    )
    flag_gems.testing.assert_equal(res_out.indices, expected_indices)


@pytest.mark.median
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
@pytest.mark.parametrize("width", [65, 2048])
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_int_lastdim_select_all_equal(dtype, width):
    inp = torch.full((3, width), 17, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.median(ref_inp, dim=1)
    res_out = gems_median_dim(inp, dim=1)

    _assert_median_dim_equal(
        res_out, ref_out, dtype, exact_indices=False, inp=inp, dim=1
    )


@pytest.mark.median
def test_median_out():
    inp = torch.randn((7, 5), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_buf = torch.empty((1,), dtype=inp.dtype, device=ref_inp.device)
    out = torch.empty((1,), dtype=inp.dtype, device=flag_gems.device)
    ref_result = torch.ops.aten.median.out(ref_inp, out=ref_buf)
    res_result = gems_median_out(inp, out=out)

    utils.gems_assert_equal(res_result, ref_result)
    utils.gems_assert_equal(out, ref_buf)


@pytest.mark.median
def test_median_out_error_paths():
    inp = torch.randn((7,), dtype=torch.float32, device=flag_gems.device)
    bad_dtype = torch.empty((), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        gems_median_out(inp, out=bad_dtype)

    if torch.device(flag_gems.device).type == "cuda":
        cpu_out = torch.empty((), dtype=inp.dtype, device="cpu")
        with pytest.raises(RuntimeError):
            gems_median_out(inp, out=cpu_out)


@pytest.mark.median
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_dim_values_out(keepdim):
    inp = torch.randn((7, 5), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_values = torch.empty((1,), dtype=inp.dtype, device=ref_inp.device)
    ref_indices = torch.empty((1,), dtype=torch.int64, device=ref_inp.device)
    values = torch.empty((1,), dtype=inp.dtype, device=flag_gems.device)
    indices = torch.empty((1,), dtype=torch.int64, device=flag_gems.device)

    ref_result = torch.ops.aten.median.dim_values(
        ref_inp, 1, keepdim, values=ref_values, indices=ref_indices
    )
    res_result = gems_median_dim_values(inp, 1, keepdim, values=values, indices=indices)

    _assert_median_dim_equal(
        res_result, ref_result, torch.float32, inp=inp, dim=1, keepdim=keepdim
    )
    utils.gems_assert_equal(values, ref_values)
    utils.gems_assert_equal(indices, ref_indices)


@pytest.mark.median
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_dim_values_out_python_api():
    inp = torch.randn((7, 5), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_values = torch.empty((1,), dtype=inp.dtype, device=ref_inp.device)
    ref_indices = torch.empty((1,), dtype=torch.int64, device=ref_inp.device)
    values = torch.empty((1,), dtype=inp.dtype, device=flag_gems.device)
    indices = torch.empty((1,), dtype=torch.int64, device=flag_gems.device)

    ref_result = torch.median(ref_inp, dim=1, out=(ref_values, ref_indices))
    res_result = gems_median_dim_values(inp, dim=1, values=values, indices=indices)

    _assert_median_dim_equal(res_result, ref_result, torch.float32, inp=inp, dim=1)
    utils.gems_assert_equal(values, ref_values)
    utils.gems_assert_equal(indices, ref_indices)


@pytest.mark.median
def test_median_dim_values_out_wrong_device():
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("device mismatch path requires a CUDA input and CPU out tensor")

    inp = torch.randn((7, 5), dtype=torch.float32, device=flag_gems.device)
    values = torch.empty((7,), dtype=inp.dtype, device="cpu")
    indices = torch.empty((7,), dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        gems_median_dim_values(inp, dim=1, values=values, indices=indices)


@pytest.mark.median
def test_median_error_paths():
    inp = torch.randn((2, 3), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError):
        gems_median_dim(inp, dim=3)


# ---------------------------------------------------------------------------
# backward (`median_backward`)
# ---------------------------------------------------------------------------

BACKWARD_NO_DIM_SHAPES = NO_DIM_SHAPES + [(257,), (1024,), (4096,), (4, 8, 16, 8)]


def _backward_input(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp.requires_grad_(True)
    ref_inp = utils.to_reference(inp.detach().clone(), True).requires_grad_(True)
    return inp, ref_inp


def _assert_backward_close(res_grad, ref_grad, dtype, *, equal_nan=False):
    assert res_grad.dtype == dtype
    assert tuple(res_grad.shape) == tuple(ref_grad.shape)
    utils.gems_assert_close(res_grad, ref_grad, dtype, equal_nan=equal_nan)


@pytest.mark.median_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin median autograd empty-input regression",
)
def test_median_backward_empty_no_dim():
    inp, ref_inp = _backward_input((0,), torch.float32)
    out_grad = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    res_out = gems_median(inp)
    ref_out = torch.median(ref_inp)
    assert torch.isnan(res_out).item()
    assert torch.isnan(ref_out).item()

    (res_in_grad,) = torch.autograd.grad(res_out, (inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(ref_out, (ref_inp,), ref_out_grad)

    _assert_backward_close(res_in_grad, ref_in_grad, torch.float32)


@pytest.mark.median_backward
@pytest.mark.parametrize("shape", BACKWARD_NO_DIM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_no_dim(shape, dtype):
    inp, ref_inp = _backward_input(shape, dtype)
    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    res_out = gems_median(inp)
    ref_out = torch.median(ref_inp)

    (res_in_grad,) = torch.autograd.grad(res_out, (inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(ref_out, (ref_inp,), ref_out_grad)

    _assert_backward_close(res_in_grad, ref_in_grad, dtype)
    # the global median distributes the scalar gradient over the median
    # element(s) only, so the total mass is preserved
    utils.gems_assert_close(res_in_grad.sum(), ref_in_grad.sum(), dtype, atol=1e-4)


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "values",
    [
        # even length: the lower median, not the average of the two middle ones
        [9.0, 1.0, 5.0, 3.0, 7.0, 0.0, 2.0, 4.0],
        # the median value appears six times out of twelve elements
        [2.0, 2.0, 2.0, 5.0, 7.0, 9.0, 2.0, 2.0, 2.0, 5.0, 7.0, 9.0],
        # every element is the median
        [3.5] * 16,
        # single element
        [-1.25],
        # +-inf must not disturb the finite median
        [float("inf"), -float("inf"), 1.0, 2.0, 3.0, -3.0, -1.0],
    ],
)
def test_median_backward_ties_and_special_values(dtype, values):
    res_inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    res_inp.requires_grad_(True)
    ref_inp = utils.to_reference(res_inp.detach().clone(), True).requires_grad_(True)

    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    (res_in_grad,) = torch.autograd.grad(gems_median(res_inp), (res_inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(
        torch.median(ref_inp), (ref_inp,), ref_out_grad
    )

    _assert_backward_close(res_in_grad, ref_in_grad, dtype)
    median_value = torch.median(res_inp.detach())
    matches = res_inp.detach() == median_value
    expected = torch.zeros_like(res_in_grad)
    expected[matches] = out_grad / matches.sum()
    torch.testing.assert_close(res_in_grad, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_nan(dtype):
    values = [
        float("nan"),
        -2.0,
        5.0,
        1.0,
        8.0,
        4.0,
        float("nan"),
        2.0,
        float("nan"),
        1.0,
        0.0,
        3.0,
        -1.0,
        6.0,
        7.0,
    ]
    res_inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    res_inp.requires_grad_(True)
    ref_inp = utils.to_reference(res_inp.detach().clone(), True).requires_grad_(True)

    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    res_out = gems_median(res_inp)
    assert torch.isnan(res_out).item()
    (res_in_grad,) = torch.autograd.grad(res_out, (res_inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(
        torch.median(ref_inp), (ref_inp,), ref_out_grad
    )

    _assert_backward_close(res_in_grad, ref_in_grad, dtype)
    # every NaN element matches a NaN median, everything else gets nothing
    nan_mask = torch.isnan(res_inp.detach())
    expected = torch.zeros_like(res_in_grad)
    expected[nan_mask] = out_grad / nan_mask.sum()
    torch.testing.assert_close(res_in_grad, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_no_dim_non_contiguous(dtype):
    base = torch.randn((33, 5), dtype=dtype, device=flag_gems.device)
    res_inp = base.detach().t()
    assert not res_inp.is_contiguous()
    res_inp.requires_grad_(True)
    ref_inp = utils.to_reference(res_inp.detach().clone(), True).requires_grad_(True)

    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    (res_in_grad,) = torch.autograd.grad(gems_median(res_inp), (res_inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(
        torch.median(ref_inp), (ref_inp,), ref_out_grad
    )

    assert res_in_grad.shape == res_inp.shape
    _assert_backward_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.median_backward
@pytest.mark.parametrize("shape", NO_DIM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_is_a_graph_node(shape, dtype):
    """`gems_median` must build a real autograd node and use the saved median."""
    res_inp, _ = _backward_input(shape, dtype)
    res_out = gems_median(res_inp)
    assert res_out.requires_grad
    assert res_out.grad_fn is not None

    zeros_grad = torch.zeros((), dtype=dtype, device=flag_gems.device)
    (grad_from_zero,) = torch.autograd.grad(
        res_out, (res_inp,), zeros_grad, retain_graph=True
    )
    assert torch.count_nonzero(grad_from_zero).item() == 0

    # a different upstream gradient always scales the same mask: the backward
    # must not cache or ignore the incoming gradient
    ones_grad = torch.ones((), dtype=dtype, device=flag_gems.device)
    (grad_from_ones,) = torch.autograd.grad(res_out, (res_inp,), ones_grad)
    matches = res_inp.detach() == torch.median(res_inp.detach())
    assert torch.count_nonzero(grad_from_ones).item() == matches.sum().item()


@pytest.mark.median_backward
@pytest.mark.parametrize("shape, dim", DIM_CASES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "aten::median.dim has no usable GCU kernel; the native device "
        "reference aborts the process (SIGABRT); --ref cpu covers the case"
    ),
)
def test_median_backward_dim(shape, dim, keepdim, dtype):
    if any(size == 0 for size in shape):
        pytest.skip("empty reduction has no median index to scatter to")
    res_inp, ref_inp = _backward_input(shape, dtype)

    res_values, res_indices = gems_median_dim(res_inp, dim=dim, keepdim=keepdim)
    ref_values, ref_indices = torch.median(ref_inp, dim=dim, keepdim=keepdim)
    assert res_indices.dtype == torch.int64
    assert not res_indices.requires_grad

    out_grad = torch.randn_like(res_values)
    ref_out_grad = utils.to_reference(out_grad.detach().clone(), True)
    (res_in_grad,) = torch.autograd.grad(res_values, (res_inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(ref_values, (ref_inp,), ref_out_grad)

    # The backward contract is "scatter the values gradient at the index this
    # forward selected", so validate it against the indices returned by the
    # same forward call. Comparing elementwise against the native reference is
    # only meaningful when both forwards selected the same element: for tied
    # medians the chosen index is not part of the contract.
    gather_indices = res_indices if keepdim else res_indices.unsqueeze(dim)
    grad_shape = out_grad if keepdim else out_grad.unsqueeze(dim)
    expected = torch.zeros_like(res_in_grad).scatter(dim, gather_indices, grad_shape)
    torch.testing.assert_close(res_in_grad, expected)
    # gradient mass is conserved and at most the selected index of each slice
    # receives it
    assert torch.all(res_in_grad.count_nonzero(dim=dim) <= 1).item()
    if torch.equal(res_indices.cpu(), ref_indices.cpu()):
        _assert_backward_close(res_in_grad, ref_in_grad, dtype)
    else:
        picked = torch.gather(res_inp.detach(), dim, gather_indices)
        torch.testing.assert_close(
            picked, res_values if keepdim else res_values.unsqueeze(dim)
        )
        assert torch.allclose(
            res_in_grad.float().sum(dim=dim).cpu(),
            ref_in_grad.float().sum(dim=dim).cpu(),
            atol=1e-3,
            rtol=1e-3,
        )


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_backward_dim_ties_follow_saved_index(dtype, keepdim):
    values = [[5, 1, 5, 9, 2], [4, 4, 4, 1, 8], [7, 0, 7, 0, 7]]
    res_inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    res_inp.requires_grad_(True)

    res_values, res_indices = gems_median_dim(res_inp, dim=1, keepdim=keepdim)
    out_grad = torch.randn_like(res_values)
    (res_in_grad,) = torch.autograd.grad(res_values, (res_inp,), out_grad)

    gather_indices = res_indices if keepdim else res_indices.unsqueeze(1)
    grad_shape = out_grad if keepdim else out_grad.unsqueeze(1)
    expected = torch.zeros_like(res_in_grad).scatter(1, gather_indices, grad_shape)
    torch.testing.assert_close(res_in_grad, expected)

    # the index comes from the same forward call, so it really selects the
    # returned median value even when the row has repeated medians
    picked = torch.gather(res_inp.detach(), 1, gather_indices)
    expected_values = res_values if keepdim else res_values.unsqueeze(1)
    torch.testing.assert_close(picked, expected_values)


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_median_backward_dim_nan_follows_saved_index(dtype, keepdim):
    values = [
        [float("nan"), -2.0, 5.0, 1.0, 8.0],
        [4.0, 3.0, 2.0, float("nan"), 1.0],
    ]
    res_inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    res_inp.requires_grad_(True)

    res_values, res_indices = gems_median_dim(res_inp, dim=1, keepdim=keepdim)
    out_grad = torch.randn_like(res_values)
    (res_in_grad,) = torch.autograd.grad(res_values, (res_inp,), out_grad)

    gather_indices = res_indices if keepdim else res_indices.unsqueeze(1)
    grad_shape = out_grad if keepdim else out_grad.unsqueeze(1)
    expected = torch.zeros_like(res_in_grad).scatter(1, gather_indices, grad_shape)
    torch.testing.assert_close(res_in_grad, expected)
    assert torch.all(res_in_grad.count_nonzero(dim=1) <= 1).item()


@pytest.mark.median_backward
@pytest.mark.parametrize("shape", [(2, 3), (17, 5, 9)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_requires_grad_inputs(shape, dtype):
    """Only the differentiable input may receive a gradient."""
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp.requires_grad_(True)
    res_values, res_indices = gems_median_dim(res_inp, dim=1)
    out_grad = torch.randn_like(res_values)
    grads = torch.autograd.grad(res_values, (res_inp,), out_grad, allow_unused=True)
    assert len(grads) == 1 and grads[0] is not None
    assert grads[0].shape == res_inp.shape


@pytest.mark.median_backward
@pytest.mark.parametrize("shape", [(8192,), (128, 128)])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_median_backward_no_dim_large(shape, dtype):
    """Exercise the multi-program counting path (> one Triton block).

    The FlagGems median forward supports at most 16384 elements, so 8192 and
    16384 are the largest reachable reductions through the real entry.
    """
    inp, ref_inp = _backward_input(shape, dtype)
    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    (res_in_grad,) = torch.autograd.grad(gems_median(inp), (inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(
        torch.median(ref_inp), (ref_inp,), ref_out_grad
    )

    _assert_backward_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.median_backward
@pytest.mark.parametrize("dtype", [torch.float32])
def test_median_backward_no_dim_large_duplicate_median(dtype):
    """Cross-program counting must see every duplicate of the median."""
    numel = 8192
    res_inp = torch.randn(numel, dtype=dtype, device=flag_gems.device)
    median_value = torch.median(res_inp)
    res_inp[:1000] = median_value
    res_inp.requires_grad_(True)
    ref_inp = utils.to_reference(res_inp.detach().clone(), True).requires_grad_(True)

    out_grad = torch.randn((), dtype=dtype, device=flag_gems.device)
    ref_out_grad = utils.to_reference(out_grad.clone(), True)

    (res_in_grad,) = torch.autograd.grad(gems_median(res_inp), (res_inp,), out_grad)
    (ref_in_grad,) = torch.autograd.grad(
        torch.median(ref_inp), (ref_inp,), ref_out_grad
    )

    _assert_backward_close(res_in_grad, ref_in_grad, dtype)
    matches = res_inp.detach() == median_value
    assert matches.sum().item() >= 1000
    expected = torch.zeros_like(res_in_grad)
    expected[matches] = out_grad / matches.sum()
    torch.testing.assert_close(res_in_grad, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.median_backward
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_median_backward_dim_non_contiguous(dtype, keepdim):
    base = torch.randn((5, 33, 144), dtype=dtype, device=flag_gems.device)
    res_inp = base.detach().permute(2, 0, 1)
    assert not res_inp.is_contiguous()
    res_inp.requires_grad_(True)

    res_values, res_indices = gems_median_dim(res_inp, dim=0, keepdim=keepdim)
    out_grad = torch.randn_like(res_values)
    (res_in_grad,) = torch.autograd.grad(res_values, (res_inp,), out_grad)

    gather_indices = res_indices if keepdim else res_indices.unsqueeze(0)
    grad_shape = out_grad if keepdim else out_grad.unsqueeze(0)
    expected = torch.zeros_like(res_in_grad).scatter(0, gather_indices, grad_shape)
    torch.testing.assert_close(res_in_grad, expected)
    assert res_in_grad.shape == res_inp.shape


@pytest.mark.median_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="KLX multi-program backward"
)
@pytest.mark.parametrize(
    "shape,dim", [((8192,), None), ((4, 2048), None), ((2048, 8), 1), ((2, 4, 512), 1)]
)
def test_klx_median_large_backward(shape, dim):
    src = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    if dim is None:
        src = src % 7
        if len(shape) == 2:
            src[0, ::2] = float("nan")

    def run(dev, gems, higher):
        x = src.to(dev).requires_grad_()
        if dim is None:
            y = gems_median(x) if gems else x.median()
        else:
            y = (
                gems_median_dim(x, dim=dim, keepdim=False)
                if gems
                else x.median(dim=dim)
            )[0]
        g = (
            torch.arange(y.numel() * 2, dtype=x.dtype)
            .reshape((*y.shape, 2))
            .to(dev)[..., 1]
            .requires_grad_()
        )
        dx = torch.autograd.grad(y, x, g, create_graph=higher)[0]
        if not higher:
            return (dx,)
        return dx, torch.autograd.grad(dx, g, torch.ones_like(dx))[0]

    for higher in (False, True):
        for a, b in zip(run(flag_gems.device, True, higher), run("cpu", False, higher)):
            utils.gems_assert_close(a, b, src.dtype)
