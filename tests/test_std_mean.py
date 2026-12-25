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

import math
import warnings

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

_COMPLEX32_UNSUPPORTED_VENDORS = {"tsingmicro"}
_NAMED_TENSOR_API = all(
    hasattr(torch.Tensor, attr) for attr in ("names", "rename", "refine_names")
)
_ENFLAME_NAMED_API_MISSING = (
    flag_gems.vendor_name == "enflame" and not _NAMED_TENSOR_API
)
_requires_named_tensors = pytest.mark.skipif(
    not _NAMED_TENSOR_API and not _ENFLAME_NAMED_API_MISSING,
    reason="this torch build does not expose named tensor APIs",
)


def _has_std_mean_overload(overload):
    """Query the installed vendor torch; its ATen surface may differ by release."""
    try:
        getattr(torch.ops.aten.std_mean, overload)
    except (AttributeError, RuntimeError):
        return False
    return True


def _missing_schema_reason(overload):
    return f"aten::std_mean.{overload} is unavailable in torch {torch.__version__}"


def _dtype_parameters():
    if cfg.QUICK_MODE:
        return [torch.float32, torch.complex64]

    parameters = [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not utils.bf16_is_supported,
                reason="the backend does not support bfloat16",
            ),
        ),
        torch.float32,
        pytest.param(
            torch.float64,
            marks=pytest.mark.skipif(
                not utils.fp64_is_supported and flag_gems.vendor_name != "mthreads",
                reason="the backend does not support float64",
            ),
        ),
        torch.complex64,
        pytest.param(
            torch.complex128,
            marks=pytest.mark.skipif(
                not utils.fp64_is_supported and flag_gems.vendor_name != "mthreads",
                reason="the backend does not support complex128",
            ),
        ),
    ]
    complex32 = getattr(torch, "complex32", None)
    if complex32 is not None:
        parameters.insert(
            4,
            pytest.param(
                complex32,
                marks=pytest.mark.skipif(
                    flag_gems.vendor_name in _COMPLEX32_UNSUPPORTED_VENDORS,
                    reason="the backend does not support complex32 tensors",
                ),
            ),
        )
    return parameters


STD_MEAN_DTYPES = _dtype_parameters()
SPECIAL_DTYPES = [torch.float32, torch.complex64]
ROW_DTYPES = (
    [torch.float32]
    if cfg.QUICK_MODE
    else [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not utils.bf16_is_supported,
                reason="the backend does not support bfloat16",
            ),
        ),
        torch.float32,
    ]
)
ROW_SHAPES = (
    [(37, 129)]
    if cfg.QUICK_MODE
    else [(64, 64), (4096, 4096), (64, 512, 512), (37, 129)]
)
ROW_CORRECTIONS = [0.5] if cfg.QUICK_MODE else [0.5, -0.5, 1.0]

if cfg.QUICK_MODE:
    DIM_CASES = [((7, 11), -1, False, True)]
    CORRECTION_CASES = [((5, 7, 11), [], 0.5, False, False)]
    OUT_CASES = [((5, 7), [1], 0.5, False, False)]
else:
    DIM_CASES = [
        ((7, 11), 1, True, False),
        ((7, 11), -1, False, True),
        ((3, 5, 7), (0, 2), True, False),
        ((3, 5, 7), [2, 0], False, True),
    ]
    CORRECTION_CASES = [
        ((4097,), None, None, False, False),
        ((5, 7, 11), [], 0.5, False, False),
        ((5, 7, 11), [-1], 0.25, True, False),
        ((5, 7, 11), [0, 2], -2.5, False, False),
        ((5, 7, 11), [0, -1], 1.5, True, True),
    ]
    OUT_CASES = [
        ((257,), None, 1.0, False, False),
        ((5, 7, 11), [], -0.5, False, False),
        ((5, 7, 11), [0, 2], 0.5, True, True),
    ]


def _make_input(shape, dtype, noncontiguous=False):
    input_shape = shape
    if noncontiguous:
        assert len(shape) >= 2
        input_shape = (shape[1], shape[0], *shape[2:])

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="ComplexHalf support is experimental.*",
            category=UserWarning,
        )
        if dtype.is_complex:
            real_dtype = _std_dtype(dtype)
            real = torch.randn(input_shape, dtype=real_dtype, device=flag_gems.device)
            imag = torch.randn(input_shape, dtype=real_dtype, device=flag_gems.device)
            inp = torch.complex(real, imag)
        else:
            inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)

    if noncontiguous:
        inp = inp.transpose(0, 1)
        assert inp.shape == shape
        assert not inp.is_contiguous()
    return inp


def _reference_input(inp, *, correction=None):
    inp = _without_names(inp)
    if flag_gems.vendor_name in ("ascend", "enflame") and inp.is_complex():
        # Ascend's native std_mean rejects complex tensors. Enflame's native
        # copy cannot promote complex32, and its public complex std_mean bridge
        # invokes Gems itself. Independently compute the CPU FP64 reference from
        # the actual represented real/imaginary components, including strided views.
        components = torch.view_as_real(inp).cpu().to(torch.float64).contiguous()
        return torch.view_as_complex(components)
    if (
        flag_gems.vendor_name == "ascend"
        and correction is not None
        and not float(correction).is_integer()
    ):
        # Native Ascend std_mean can truncate fractional correction. Preserve
        # the actual represented input values and evaluate ATen on CPU FP64.
        return inp.cpu().to(torch.float64)
    return utils.to_reference(inp, upcast=True)


def _std_dtype(dtype):
    if dtype == getattr(torch, "complex32", None):
        return torch.float16
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _without_names(tensor):
    if any(name is not None for name in getattr(tensor, "names", ())):
        return tensor.rename(None)
    return tensor


def _assert_std_mean(result, reference, dtype, *, equal_nan=False, atol=1e-4):
    result_std, result_mean = result
    reference_std, reference_mean = reference
    std_dtype = _std_dtype(dtype)
    if flag_gems.vendor_name in ("ascend", "enflame") and dtype.is_complex:
        expected_device = "npu" if flag_gems.vendor_name == "ascend" else "gcu"
        assert result_std.device.type == result_mean.device.type == expected_device
        result_std, reference_std = result_std.cpu(), reference_std.cpu()
        result_mean = torch.view_as_complex(
            torch.view_as_real(_without_names(result_mean)).cpu().contiguous()
        )
        reference_mean = reference_mean.cpu()
    elif flag_gems.vendor_name == "ascend" and reference_std.device.type == "cpu":
        assert result_std.device.type == result_mean.device.type == "npu"
        result_std, result_mean = (
            _without_names(result_std).cpu(),
            _without_names(result_mean).cpu(),
        )
    elif IS_KUNLUNXIN and dtype.is_complex:
        result_std, reference_std = result_std.cpu(), reference_std.cpu()
        result_mean, reference_mean = result_mean.cpu(), reference_mean.cpu()

    assert result_std.dtype == std_dtype
    assert result_mean.dtype == dtype
    utils.gems_assert_close(
        _without_names(result_std),
        _without_names(reference_std),
        std_dtype,
        equal_nan=equal_nan,
        atol=atol,
    )
    utils.gems_assert_close(
        _without_names(result_mean),
        _without_names(reference_mean),
        dtype,
        equal_nan=equal_nan,
        atol=atol,
    )


def _output_shape(shape, dim, keepdim):
    ndim = len(shape)
    if dim is None or dim == [] or dim == ():
        dims = set(range(ndim))
    else:
        dim_list = [dim] if isinstance(dim, int) else list(dim)
        dims = {value % ndim for value in dim_list}

    if keepdim:
        return tuple(1 if index in dims else size for index, size in enumerate(shape))
    return tuple(size for index, size in enumerate(shape) if index not in dims)


@pytest.mark.std_mean
@pytest.mark.skipif(
    not _has_std_mean_overload("default"),
    reason=_missing_schema_reason("default"),
)
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean(unbiased, dtype):
    inp = _make_input((257, 33), dtype)
    ref_inp = _reference_input(inp)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    reference = torch.std_mean(ref_inp, unbiased=unbiased)
    result = flag_gems.std_mean(inp, unbiased=unbiased)

    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_dim
@pytest.mark.skipif(
    not _has_std_mean_overload("dim"),
    reason=_missing_schema_reason("dim"),
)
@pytest.mark.parametrize("shape,dim,unbiased,keepdim", DIM_CASES)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean_dim(shape, dim, unbiased, keepdim, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = _reference_input(inp)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    reference = torch.std_mean(ref_inp, dim=dim, unbiased=unbiased, keepdim=keepdim)
    result = flag_gems.std_mean_dim(inp, dim=dim, unbiased=unbiased, keepdim=keepdim)

    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("shape,dim,correction,keepdim,noncontiguous", CORRECTION_CASES)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean_correction(shape, dim, correction, keepdim, noncontiguous, dtype):
    inp = _make_input(shape, dtype, noncontiguous)
    ref_inp = _reference_input(inp, correction=correction)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    reference = torch.std_mean(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    result = flag_gems.std_mean_correction(
        inp, dim=dim, correction=correction, keepdim=keepdim
    )

    _assert_std_mean(result, reference, dtype)

    if (
        flag_gems.vendor_name == "ascend"
        and not dtype.is_complex
        and correction is not None
        and not float(correction).is_integer()
        and not cfg.TO_CPU
    ):
        # Record paired on-device native and Gems errors against the same
        # independent FP64 gold, using actual represented values. A vendor
        # reference discrepancy cannot relax the strict Gems check above.
        native = torch.std_mean(
            utils.to_reference(inp, upcast=True),
            dim=dim,
            correction=correction,
            keepdim=keepdim,
        )
        assert native[0].device == native[1].device == inp.device
        assert tuple(t.shape for t in native) == tuple(t.shape for t in reference)
        native_cpu = tuple(t.detach().cpu().to(dtype) for t in native)
        result_cpu = tuple(t.detach().cpu() for t in result)
        try:
            for actual, expected in zip(native_cpu, reference):
                utils.gems_assert_close(actual, expected, dtype)
        except AssertionError:
            native_error = tuple(
                (actual.double() - expected).abs().max().item()
                for actual, expected in zip(native_cpu, reference)
            )
            gems_error = tuple(
                (actual.double() - expected).abs().max().item()
                for actual, expected in zip(result_cpu, reference)
            )
            warnings.warn(
                f"Ascend native std_mean fractional-correction reference "
                f"disagreement: shape={shape}, dim={dim}, correction={correction}, "
                f"max_abs(std, mean) native={native_error}, Gems={gems_error}",
                RuntimeWarning,
            )


@pytest.mark.std_mean_names_dim
@_requires_named_tensors
@pytest.mark.skipif(
    not _has_std_mean_overload("names_dim") and not _ENFLAME_NAMED_API_MISSING,
    reason=_missing_schema_reason("names_dim"),
)
@pytest.mark.parametrize(
    "named_dim,numeric_dim,unbiased,keepdim",
    [
        ("reduce", 1, False, False),
        (("batch", "feature"), (0, 2), True, True),
    ],
)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean_names_dim(named_dim, numeric_dim, unbiased, keepdim, dtype):
    if _ENFLAME_NAMED_API_MISSING:
        pytest.skip(
            "enflame: this torch build removes the named-tensor API "
            "(Tensor.names/rename/refine_names), so named cases cannot run"
        )
    inp = _make_input((5, 7, 11), dtype)
    if _ENFLAME_NAMED_API_MISSING:
        # No Dimname API on this build: pass the dimension positionally as an int.
        reference = torch.std_mean(
            _reference_input(inp), dim=numeric_dim, unbiased=unbiased, keepdim=keepdim
        )
        result = flag_gems.std_mean_names_dim(
            inp, dim=numeric_dim, unbiased=unbiased, keepdim=keepdim
        )
        _assert_std_mean(result, reference, dtype)
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Named tensors and all their associated APIs are an experimental feature.*",
            category=UserWarning,
        )
        inp = inp.refine_names("batch", "reduce", "feature")

    ref_inp = _reference_input(inp)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()
    reference = torch.std_mean(
        ref_inp, dim=numeric_dim, unbiased=unbiased, keepdim=keepdim
    )
    # Named tensors cannot cross a Python torch.library backend kernel on the
    # supported torch releases. Exercise the named overload implementation
    # directly, as the existing named-dimension reduction tests do.
    result = flag_gems.std_mean_names_dim(
        inp, dim=named_dim, unbiased=unbiased, keepdim=keepdim
    )

    reduced_dims = {numeric_dim} if isinstance(numeric_dim, int) else set(numeric_dim)
    expected_names = tuple(
        name
        for index, name in enumerate(inp.names)
        if keepdim or index not in reduced_dims
    )
    assert result[0].names == expected_names
    assert result[1].names == expected_names
    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction_names
@_requires_named_tensors
@pytest.mark.skipif(
    not _has_std_mean_overload("correction_names") and not _ENFLAME_NAMED_API_MISSING,
    reason=_missing_schema_reason("correction_names"),
)
@pytest.mark.parametrize(
    "named_dim,numeric_dim,correction,keepdim",
    [
        ("feature", 2, 0.5, True),
        (("batch", "feature"), (0, 2), -1.5, False),
    ],
)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean_correction_names(dtype, named_dim, numeric_dim, correction, keepdim):
    if _ENFLAME_NAMED_API_MISSING:
        pytest.skip(
            "enflame: this torch build removes the named-tensor API "
            "(Tensor.names/rename/refine_names), so named cases cannot run"
        )
    inp = _make_input((5, 7, 11), dtype)
    if _ENFLAME_NAMED_API_MISSING:
        # Same degraded mode: the dimension is passed positionally as an int.
        reference = torch.std_mean(
            _reference_input(inp, correction=correction),
            dim=numeric_dim,
            correction=correction,
            keepdim=keepdim,
        )
        result = flag_gems.std_mean_correction_names(
            inp, dim=numeric_dim, correction=correction, keepdim=keepdim
        )
        _assert_std_mean(result, reference, dtype)
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Named tensors and all their associated APIs are an experimental feature.*",
            category=UserWarning,
        )
        inp = inp.refine_names("batch", "reduce", "feature")

    ref_inp = _reference_input(inp, correction=correction)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()
    reference = torch.std_mean(
        ref_inp, dim=numeric_dim, correction=correction, keepdim=keepdim
    )
    result = flag_gems.std_mean_correction_names(
        inp, dim=named_dim, correction=correction, keepdim=keepdim
    )

    reduced_dims = {numeric_dim} if isinstance(numeric_dim, int) else set(numeric_dim)
    expected_names = tuple(
        name
        for index, name in enumerate(inp.names)
        if keepdim or index not in reduced_dims
    )
    assert result[0].names == expected_names
    assert result[1].names == expected_names
    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction_out
@pytest.mark.skipif(
    not _has_std_mean_overload("correction_out"),
    reason=_missing_schema_reason("correction_out"),
)
@pytest.mark.parametrize("shape,dim,correction,keepdim,noncontiguous", OUT_CASES)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
def test_std_mean_correction_out(shape, dim, correction, keepdim, noncontiguous, dtype):
    inp = _make_input(shape, dtype, noncontiguous)
    ref_inp = _reference_input(inp, correction=correction)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()
    output_shape = _output_shape(shape, dim, keepdim)
    std_out = torch.empty(
        output_shape, dtype=_std_dtype(dtype), device=flag_gems.device
    )
    mean_out = torch.empty(output_shape, dtype=dtype, device=flag_gems.device)

    reference = torch.std_mean(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    result = flag_gems.std_mean_correction_out(
        inp,
        dim,
        correction=correction,
        keepdim=keepdim,
        out0=std_out,
        out1=mean_out,
    )

    assert result[0] is std_out
    assert result[1] is mean_out
    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", SPECIAL_DTYPES)
@pytest.mark.parametrize("shape,dim", [((2, 0, 3), [1]), ((0, 3), [])])
def test_std_mean_empty_reduction(shape, dim, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = _reference_input(inp)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reference = torch.std_mean(ref_inp, dim=dim, correction=0)
    with pytest.warns(UserWarning, match="degrees of freedom is <= 0"):
        result = flag_gems.std_mean_correction(inp, dim=dim, correction=0)

    _assert_std_mean(result, reference, dtype, equal_nan=True)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
def test_std_mean_empty_negative_correction_does_not_warn():
    inp = _make_input((2, 0, 3), torch.float32)
    ref_inp = _reference_input(inp, correction=-0.5)
    reference = torch.std_mean(ref_inp, dim=1, correction=-0.5)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = flag_gems.std_mean_correction(inp, dim=1, correction=-0.5)

    assert not any("degrees of freedom is <= 0" in str(item.message) for item in caught)
    _assert_std_mean(result, reference, torch.float32, equal_nan=True)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", SPECIAL_DTYPES)
@pytest.mark.parametrize("correction", [-0.5, 0.0, 1.0])
def test_std_mean_empty_output_warning(dtype, correction):
    inp = _make_input((0, 3), dtype)
    ref_inp = _reference_input(inp, correction=correction)
    # Native Ascend omits the ATen degrees-of-freedom warning when the
    # output has no elements. Use the CPU warning contract for this test.
    if flag_gems.vendor_name == "ascend" or (IS_KUNLUNXIN and dtype.is_complex):
        ref_inp = ref_inp.cpu()
    with warnings.catch_warnings(record=True) as reference_warnings:
        warnings.simplefilter("always")
        reference = torch.std_mean(ref_inp, dim=1, correction=correction)
    with warnings.catch_warnings(record=True) as gems_warnings:
        warnings.simplefilter("always")
        result = flag_gems.std_mean_correction(inp, dim=1, correction=correction)

    message = "degrees of freedom is <= 0"
    reference_dof = any(message in str(item.message) for item in reference_warnings)
    gems_dof = any(message in str(item.message) for item in gems_warnings)
    assert reference_dof == gems_dof
    assert result[0].dtype == _std_dtype(dtype)
    assert result[1].dtype == dtype
    for actual, expected in zip(result, reference):
        assert actual.device == inp.device
        assert actual.shape == expected.shape == (0,)
        assert actual.numel() == 0


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", SPECIAL_DTYPES)
@pytest.mark.parametrize(
    "shape,dim,correction",
    [((1,), None, 1.0), ((2,), None, 2.0), ((2, 3), [1], 3.5)],
)
def test_std_mean_warns_for_nonpositive_dof(shape, dim, correction, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = _reference_input(inp, correction=correction)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reference = torch.std_mean(ref_inp, dim=dim, correction=correction)
    with pytest.warns(UserWarning, match="degrees of freedom is <= 0"):
        result = flag_gems.std_mean_correction(inp, dim=dim, correction=correction)

    _assert_std_mean(result, reference, dtype, equal_nan=True)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
def test_std_mean_complex_nonpositive_dof_is_componentwise():
    inp = torch.tensor(
        [1.0 + 0.0j, 3.0 + 0.0j],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    ref_inp = _reference_input(inp)
    if IS_KUNLUNXIN and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reference = torch.std_mean(ref_inp, correction=2.0)
    with pytest.warns(UserWarning, match="degrees of freedom is <= 0"):
        result = flag_gems.std_mean_correction(inp, correction=2.0)

    _assert_std_mean(
        result,
        reference,
        torch.complex64,
        equal_nan=True,
    )


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize(
    "dim,error_type",
    [([1, -2], RuntimeError), ([3], IndexError), ([-4], IndexError)],
)
def test_std_mean_dim_errors(dim, error_type):
    inp = _make_input((3, 5, 7), torch.float32)

    with pytest.raises(error_type):
        flag_gems.std_mean_correction(inp, dim=dim, correction=0.5)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", SPECIAL_DTYPES)
def test_std_mean_numerical_stability(dtype):
    index = torch.arange(8192, dtype=torch.float32, device=flag_gems.device)
    real = index.remainder(7).sub(3).add(10000)
    if dtype == torch.complex64:
        imag = index.remainder(5).sub(2).sub(12000)
        inp = torch.complex(real, imag)
    else:
        inp = real
    ref_inp = _reference_input(inp, correction=0.5)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    reference = torch.std_mean(ref_inp, correction=0.5)
    result = flag_gems.std_mean_correction(inp, correction=0.5)

    _assert_std_mean(result, reference, dtype, atol=2e-3)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", SPECIAL_DTYPES)
def test_std_mean_numerical_stability_with_first_outlier(dtype):
    real = torch.zeros(65536, dtype=torch.float32, device=flag_gems.device)
    real[0] = 1.0e8
    if dtype == torch.complex64:
        imag = torch.ones_like(real)
        imag[0] = -1.0e8
        inp = torch.complex(real, imag)
    else:
        inp = real
    ref_inp = _reference_input(inp, correction=-0.5)
    if IS_KUNLUNXIN and dtype.is_complex and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()

    reference = torch.std_mean(ref_inp, correction=-0.5)
    result = flag_gems.std_mean_correction(inp, correction=-0.5)

    _assert_std_mean(result, reference, dtype, atol=2e-3)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
def test_std_mean_large_global_reduction():
    size = 512 * 1024 + 1
    index = torch.arange(size, dtype=torch.float32, device=flag_gems.device)
    inp = index.remainder(17).sub(8).add(10000)
    ref_inp = _reference_input(inp, correction=-0.25)

    reference = torch.std_mean(ref_inp, correction=-0.25)
    result = flag_gems.std_mean_correction(inp, correction=-0.25)

    _assert_std_mean(result, reference, torch.float32, atol=2e-3)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not utils.bf16_is_supported,
                reason="the backend does not support bfloat16",
            ),
        ),
    ],
)
def test_std_mean_low_precision_accumulates_in_float32(dtype):
    inp = _make_input((8192,), dtype).mul_(2).add_(100)
    ref_inp = _reference_input(inp, correction=-0.25)

    reference = torch.std_mean(ref_inp, correction=-0.25)
    result = flag_gems.std_mean_correction(inp, correction=-0.25)

    assert torch.isfinite(result[0]).item()
    assert torch.isfinite(result[1]).item()
    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", ROW_DTYPES)
@pytest.mark.parametrize("shape", ROW_SHAPES)
@pytest.mark.parametrize("correction", ROW_CORRECTIONS)
def test_std_mean_rows_core_and_tail(dtype, shape, correction):
    inp = _make_input(shape, dtype)
    reference = torch.std_mean(
        _reference_input(inp, correction=correction), dim=-1, correction=correction
    )
    result = flag_gems.std_mean_correction(inp, [-1], correction=correction)

    _assert_std_mean(result, reference, dtype, atol=2e-3)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", STD_MEAN_DTYPES)
@pytest.mark.parametrize("shape", [(64, 64), (37, 129)])
def test_std_mean_row_dtypes(dtype, shape):
    inp = _make_input(shape, dtype)
    reference = torch.std_mean(
        _reference_input(inp, correction=0.5), dim=-1, correction=0.5
    )
    result = flag_gems.std_mean_correction(inp, [-1], correction=0.5)

    _assert_std_mean(result, reference, dtype)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", ROW_DTYPES)
@pytest.mark.parametrize("case", ["offset", "outlier"])
def test_std_mean_rows_stability(dtype, case):
    if case == "offset":
        index = torch.arange(4096, dtype=torch.float32, device=flag_gems.device)
        offset = 1.0e6 if dtype == torch.float32 else 1000.0
        inp = index.remainder(7).sub(3).add(offset).repeat(37, 1).to(dtype)
    else:
        inp = torch.zeros((37, 4096), dtype=dtype, device=flag_gems.device)
        inp[:, 0] = 60000
    reference = torch.std_mean(
        _reference_input(inp, correction=0.5), dim=-1, correction=0.5
    )
    result = flag_gems.std_mean_correction(inp, [-1], correction=0.5)

    _assert_std_mean(result, reference, dtype, atol=2e-3)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not _has_std_mean_overload("correction"),
    reason=_missing_schema_reason("correction"),
)
@pytest.mark.parametrize("dtype", ROW_DTYPES)
@pytest.mark.parametrize("case", ["nan", "inf", "negative_inf", "mixed_inf"])
def test_std_mean_rows_nonfinite(dtype, case):
    original = torch.ones((37, 129), dtype=dtype)
    original[:, 0] = float("nan") if case == "nan" else float("inf")
    if case == "negative_inf":
        original[:, 0] = -float("inf")
    elif case == "mixed_inf":
        original[:, 1] = -float("inf")
    inp = original.to(flag_gems.device)
    std, mean = flag_gems.std_mean_correction(inp, [-1], correction=0.5)

    assert std.dtype == dtype
    assert mean.dtype == dtype
    assert torch.isnan(std.cpu()).all()
    mean = mean.cpu()
    if case in ("nan", "mixed_inf"):
        assert torch.isnan(mean).all()
    else:
        # Native Welford's mean for one-signed infinity can be Inf or NaN,
        # depending on reduction order; it must never become a finite value.
        signed_inf = (
            torch.isneginf(mean) if case == "negative_inf" else torch.isposinf(mean)
        )
        assert (torch.isnan(mean) | signed_inf).all()


@pytest.mark.std_mean
@pytest.mark.parametrize("dim", [None, 0, -1, [0], [-1], []])
@pytest.mark.parametrize("correction", [0, 1, None, 2, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_std_mean_backward_scalar_virtual_axis(dim, correction, keepdim, dtype):
    # CPU native is the scalar forward/backward contract. A 0/-1 is a
    # virtual axis; an empty dim list must not introduce a physical axis.
    source = torch.tensor(3.25, dtype=dtype)
    reference = source.clone().requires_grad_()
    expected = torch.std_mean(
        reference, dim=dim, correction=correction, keepdim=keepdim
    )
    (want,) = torch.autograd.grad(
        expected, reference, tuple(torch.ones_like(t) for t in expected)
    )
    x = source.to(flag_gems.device).requires_grad_()
    actual = flag_gems.std_mean_correction(
        x, dim=dim, correction=correction, keepdim=keepdim
    )
    (grad,) = torch.autograd.grad(actual, x, tuple(torch.ones_like(t) for t in actual))
    assert all(t.shape == torch.Size([]) and t.dtype == dtype for t in actual)
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got.cpu(), ref, equal_nan=True)
    utils.gems_assert_equal(grad.cpu(), want, equal_nan=True)


@pytest.mark.std_mean_correction
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="Kunlun vendor StdMean backward registration"
)
@pytest.mark.parametrize("shape,dim", [((), None), ((), [-1]), ((32769,), None)])
def test_kunlun_std_mean_registered_backward(shape, dim, dispatch_through_gems):
    if shape:
        source = (torch.arange(shape[0], dtype=torch.float32) % 7 - 3) / 8
    else:
        source = torch.tensor(3.25, dtype=torch.float32)
    reference = source.double().requires_grad_()
    expected = torch.std_mean(reference, dim=dim, correction=0)
    (want,) = torch.autograd.grad(
        expected, reference, tuple(torch.ones_like(t) for t in expected)
    )

    x = source.to(flag_gems.device).requires_grad_()
    with dispatch_through_gems("std_mean_correction", "std_mean.correction"):
        actual = torch.ops.aten.std_mean.correction(x, dim=dim, correction=0)
        assert type(actual[0].grad_fn).__name__ == "_StdMeanBackward"
        assert actual[0].grad_fn is actual[1].grad_fn
        (grad,) = torch.autograd.grad(
            actual, x, tuple(torch.ones_like(t) for t in actual)
        )
    for got, ref in zip((*actual, grad), (*expected, want)):
        assert got.shape == ref.shape and got.dtype == source.dtype
        utils.gems_assert_close(got.cpu(), ref, source.dtype)


@pytest.mark.std_mean_backward
@pytest.mark.std_mean_correction
@pytest.mark.std_mean
@pytest.mark.parametrize("dim,count", [(0, 2), (-1, 4), ((0, 2), 8), (None, 32)])
@pytest.mark.parametrize("extra_correction", [0, 1])
def test_std_mean_backward_real_degenerate_dof(dim, count, extra_correction):
    # Dyadic pairs and a two-row shift keep each expected mean exact,
    # while every selected reduction has nonzero variance.
    source = torch.tensor([1.0, -1.0]).repeat(16).reshape(2, 4, 4)
    source = source + torch.arange(2).reshape(2, 1, 1)
    reference = source.clone().requires_grad_()
    x = source.to(flag_gems.device).requires_grad_()
    correction = count + extra_correction
    expected = torch.std_mean(reference, dim=dim, correction=correction)
    actual = flag_gems.std_mean_correction(x, dim=dim, correction=correction)
    assert all(t.dtype == source.dtype for t in actual)
    for index in (0, 1):
        utils.gems_assert_equal(actual[index].cpu(), expected[index], equal_nan=True)
    # For nonpositive degrees of freedom, mean-only remains a valid gradient.
    # Infinite or NaN upstream values must follow ATen, not force a finite zero.
    for indices, value in (
        ((0,), 1.0),
        ((0,), float("inf")),
        ((1,), 1.0),
        ((0, 1), 1.0),
    ):
        got = tuple(actual[i] for i in indices)
        ref = tuple(expected[i] for i in indices)
        (grad,) = torch.autograd.grad(
            got, x, tuple(torch.full_like(t, value) for t in got), retain_graph=True
        )
        (want,) = torch.autograd.grad(
            ref,
            reference,
            tuple(torch.full_like(t, value) for t in ref),
            retain_graph=True,
        )
        utils.gems_assert_equal(grad.cpu(), want, equal_nan=True)


@pytest.mark.std_mean_backward
@pytest.mark.std_mean_correction
@pytest.mark.std_mean
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_std_mean_backward_empty_dim_nonfinite_delta(value):
    source = torch.arange(8, dtype=torch.float32)
    source[0] = value
    reference = source.clone().requires_grad_()
    x = source.to(flag_gems.device).requires_grad_()
    expected = torch.std_mean(reference, dim=[], correction=1)
    actual = flag_gems.std_mean_correction(x, dim=[], correction=1)
    (want,) = torch.autograd.grad(expected[0], reference)
    (grad,) = torch.autograd.grad(actual[0], x)
    utils.gems_assert_equal(grad.cpu(), want, equal_nan=True)


_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_std_mean_backward(shape, dtype, unbiased):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, unbiased=unbiased)
    res_std, res_mean = flag_gems.std_mean(inp, unbiased=unbiased)
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("dim", [0, 1])
def test_std_mean_backward_dim(dim, dtype):
    shape = (4, 5)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, dim=dim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res_std, res_mean = torch.std_mean(inp, dim=dim)
        assert type(res_std.grad_fn).__name__ == "_StdMeanBackward"
    finally:
        lib._destroy()
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("dim", [None, [], 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("correction", [0, 1, 4])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("output", ["std", "mean", "both"])
def test_std_mean_backward_dispatch(dim, keepdim, correction, constant, output):
    shape = (2, 3, 4)
    inp = torch.randn(shape, device=flag_gems.device).transpose(0, 2)
    if constant:
        inp.fill_(1)
    inp.requires_grad_()
    axes = (
        tuple(range(inp.ndim))
        if dim is None or dim == []
        else (dim,) if isinstance(dim, int) else tuple(dim)
    )
    reduction_count = math.prod(inp.shape[axis] for axis in axes)
    # The nonpositive-DoF result is determined by ATen's IEEE NaN/Inf
    # contract. On Ascend validate it against an independent same-input CPU
    # reference; a device-native numerical disagreement is not the oracle.
    cpu_reference = flag_gems.vendor_name == "ascend" and correction >= reduction_count
    if cpu_reference:
        ref_inp = inp.detach().cpu().double().requires_grad_()
    else:
        ref_inp = utils.to_reference(inp, True)
    ref = torch.std_mean(ref_inp, dim=dim, keepdim=keepdim, correction=correction)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, keepdim=keepdim, correction=correction)
    finally:
        lib._destroy()
    assert type(res[0].grad_fn).__name__ == "_StdMeanBackward"

    def check_result(got, want, name):
        assert got.shape == want.shape and got.dtype == inp.dtype
        assert got.device == inp.device
        got_cpu = got.detach().cpu()
        want_cpu = want.detach().to(dtype=got.dtype).cpu()
        if cpu_reference:
            for predicate, label in (
                (torch.isnan, "NaN"),
                (torch.isposinf, "+Inf"),
                (torch.isneginf, "-Inf"),
            ):
                actual_mask = predicate(got_cpu)
                expected_mask = predicate(want_cpu)
                try:
                    utils.gems_assert_equal(actual_mask, expected_mask)
                except AssertionError:
                    pytest.fail(
                        f"{name} {label}: actual {actual_mask.sum().item()} / "
                        f"{actual_mask.numel()}, CPU reference "
                        f"{expected_mask.sum().item()} / {expected_mask.numel()}",
                        pytrace=False,
                    )
        utils.gems_assert_close(
            got_cpu, want_cpu, got.dtype, rtol=2e-4, atol=2e-5, equal_nan=True
        )

    if cpu_reference:
        for name, got, want in zip(("std", "mean"), res, ref):
            check_result(got, want, name)
    indices = {"std": (0,), "mean": (1,), "both": (0, 1)}[output]
    outputs = tuple(res[i] for i in indices)
    refs = tuple(ref[i] for i in indices)
    grads = tuple(torch.randn_like(value) for value in outputs)
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    ref_grads = tuple(
        g.detach().cpu().double() if cpu_reference else utils.to_reference(g, True)
        for g in grads
    )
    expected = torch.autograd.grad(refs, ref_inp, ref_grads)[0]
    check_result(actual, expected, "gradient")


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
@pytest.mark.parametrize("dim", [None, 1])
def test_std_mean_backward_mean_only_nonfinite_std(value, dim):
    inp = torch.full((3, 4), value, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    ref = torch.std_mean(ref_inp, dim=dim, correction=1)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, correction=1)
    finally:
        lib._destroy()
    grad = torch.randn_like(res[1])
    actual = torch.autograd.grad(res[1], inp, grad)[0]
    expected = torch.autograd.grad(ref[1], ref_inp, utils.to_reference(grad, True))[0]
    utils.gems_assert_close(
        actual, expected.to(dtype=actual.dtype), actual.dtype, atol=2e-5
    )


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("output", ["std", "mean", "both"])
@pytest.mark.parametrize("dim", [None, -1])
def test_std_mean_backward_complex(dtype, output, dim):
    is_ascend = flag_gems.vendor_name == "ascend"
    if is_ascend and dtype == torch.complex128:
        pytest.skip("complex128 is not supported on Ascend")
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex128:
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic; "
            "complex128 std_mean cannot be compiled on this backend"
        )
    sample_device = "cpu" if is_ascend else flag_gems.device
    sample = torch.randn(3, 4, dtype=dtype, device=sample_device)
    inp = sample.to(flag_gems.device).detach().requires_grad_()
    ref_inp = utils.to_reference(sample, True).detach().requires_grad_()
    ref = torch.std_mean(ref_inp, dim=dim, correction=1)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, correction=1)
    finally:
        lib._destroy()
    indices = {"std": (0,), "mean": (1,), "both": (0, 1)}[output]
    outputs = tuple(res[i] for i in indices)
    refs = tuple(ref[i] for i in indices)
    grads = tuple(
        torch.randn(value.shape, dtype=value.dtype, device=sample_device).to(
            value.device
        )
        for value in outputs
    )
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    expected = torch.autograd.grad(
        refs, ref_inp, tuple(grad.to(value) for grad, value in zip(grads, refs))
    )[0]
    utils.gems_assert_close(actual, expected.to(dtype=actual.dtype), dtype, atol=2e-5)


@pytest.mark.std_mean_backward
def test_std_mean_backward_cpu_scope():
    inp = torch.randn(3, 4, requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        out = torch.std_mean(inp, dim=1)[0]
        assert out.requires_grad
        torch.autograd.grad(out.sum(), inp)
    finally:
        lib._destroy()
    assert torch.std_mean(inp, dim=1)[0].requires_grad
