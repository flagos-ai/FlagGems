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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .accuracy_utils import _SKIP_FP64

_SKIP_FP64_KUNLUNXIN = pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="kunlunxin does not support FP64 for nanquantile",
)

DTYPES = [torch.float32]
if not cfg.QUICK_MODE:
    DTYPES.append(
        pytest.param(
            torch.float64,
            marks=[
                _SKIP_FP64,
                _SKIP_FP64_KUNLUNXIN,
                pytest.mark.skipif(
                    flag_gems.vendor_name == "enflame",
                    reason="Enflame Float64 storage does not preserve double values",
                ),
            ],
        )
    )

INTERPOLATIONS = (
    ["linear"]
    if cfg.QUICK_MODE
    else [
        "linear",
        "lower",
        "higher",
        "nearest",
        "midpoint",
    ]
)


def _input(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    flat = inp.reshape(-1)
    flat[::5] = float("nan")
    return inp


def _reference_input(inp, upcast=False):
    if flag_gems.vendor_name == "kunlunxin":
        # KunlunXin eager ``aten.nanquantile`` returns wrong values as soon as
        # the input holds a NaN (every dim and every interpolation), so the
        # reference has to be computed on the CPU there.
        inp = inp.cpu()
    elif flag_gems.vendor_name == "enflame":
        # Native GCU nanquantile requires Long indices that can be invalid.
        ref = inp.cpu()
        return ref.double() if upcast else ref
    return utils.to_reference(inp, upcast)


def _assert_close(result, reference, dtype, reduction_size):
    assert result.device.type == torch.device(flag_gems.device).type
    assert result.dtype == dtype
    assert result.shape == reference.shape
    utils.gems_assert_close(
        result,
        reference,
        dtype,
        reduce_dim=reduction_size,
        equal_nan=True,
    )


@pytest.mark.nanquantile
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("dim, keepdim", [(None, False), (1, False), (-1, True)])
def test_nanquantile_tensor(dtype, interpolation, dim, keepdim):
    use_cpu_reference = (
        flag_gems.vendor_name == "mthreads"
        and dtype == torch.float64
        and interpolation != "linear"
    )
    inp = _input((7, 33), dtype).T
    q = torch.tensor([0.0, 0.2, 0.5, 0.8, 1.0], dtype=dtype, device=inp.device)
    upcast = interpolation == "linear"
    if use_cpu_reference:
        ref_inp, ref_q = inp.cpu(), q.cpu()
        if upcast:
            ref_inp, ref_q = ref_inp.double(), ref_q.double()
    else:
        ref_inp = _reference_input(inp, upcast)
        ref_q = _reference_input(q, upcast)
    reference = torch.ops.aten.nanquantile.default(
        ref_inp, ref_q, dim, keepdim, interpolation=interpolation
    )
    result = flag_gems.nanquantile(
        inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation
    )
    if use_cpu_reference:
        assert result.device == inp.device
    reduction_size = inp.numel() if dim is None else inp.shape[dim]
    _assert_close(result, reference, dtype, reduction_size)


@pytest.mark.nanquantile_scalar
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("dim, keepdim", [(None, False), (0, True), (-1, False)])
def test_nanquantile_scalar(dtype, interpolation, dim, keepdim):
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.TO_CPU
        and dtype == torch.float64
    ):
        pytest.skip("Ascend native nanquantile sorting does not support Float64")
    inp = _input((17, 19), dtype)
    ref_inp = _reference_input(inp)
    reference = torch.ops.aten.nanquantile.scalar(
        ref_inp, 0.37, dim, keepdim, interpolation=interpolation
    )
    result = flag_gems.nanquantile_scalar(
        inp, 0.37, dim=dim, keepdim=keepdim, interpolation=interpolation
    )
    reduction_size = inp.numel() if dim is None else inp.shape[dim]
    _assert_close(result, reference, dtype, reduction_size)


@pytest.mark.nanquantile_out
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("q_shape", [(), (3,), (0,)])
def test_nanquantile_out(dtype, q_shape):
    inp = _input((5, 13), dtype)
    q = torch.empty(q_shape, dtype=dtype, device=inp.device)
    if q.numel():
        values = torch.linspace(0.1, 0.9, q.numel(), dtype=dtype, device=inp.device)
        q.copy_(values.reshape(q_shape))
    ref_inp, ref_q = _reference_input(inp), _reference_input(q)
    # The CPU reference is upcast, so the out buffer must follow its dtype.
    ref_out = torch.empty(0, dtype=ref_inp.dtype, device=ref_inp.device)
    reference = torch.ops.aten.nanquantile.out(
        ref_inp, ref_q, 1, True, interpolation="linear", out=ref_out
    )
    out = torch.empty(0, dtype=dtype, device=inp.device)
    result = flag_gems.nanquantile_out(
        inp, q, dim=1, keepdim=True, interpolation="linear", out=out
    )
    assert result is out
    _assert_close(result, reference, dtype, inp.shape[1])


@pytest.mark.nanquantile_scalar_out
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_nanquantile_scalar_out(dtype, interpolation):
    inp = _input((11, 15), dtype)
    ref_inp = _reference_input(inp)
    # The CPU reference is upcast, so the out buffer must follow its dtype.
    ref_out = torch.empty(0, dtype=ref_inp.dtype, device=ref_inp.device)
    reference = torch.ops.aten.nanquantile.scalar_out(
        ref_inp, 0.73, 0, False, interpolation=interpolation, out=ref_out
    )
    out = torch.empty((1,), dtype=dtype, device=inp.device)
    result = flag_gems.nanquantile_scalar_out(
        inp, 0.73, dim=0, interpolation=interpolation, out=out
    )
    assert result is out
    _assert_close(result, reference, dtype, inp.shape[0])


@pytest.mark.nanquantile
@pytest.mark.parametrize("tensor_q", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
def test_nanquantile_dim_none_keepdim_shape(tensor_q, use_out):
    inp = _input((2, 3), torch.float32)
    ref_inp = _reference_input(inp)
    q = torch.tensor([0.25, 0.75], device=inp.device) if tensor_q else 0.25
    ref_q = _reference_input(q) if tensor_q else q
    if use_out:
        out = torch.empty(0, device=inp.device)
        ref_out = torch.empty(0, device=ref_inp.device)
        if tensor_q:
            reference = torch.ops.aten.nanquantile.out(
                ref_inp, ref_q, None, True, interpolation="linear", out=ref_out
            )
            result = flag_gems.nanquantile_out(inp, q, dim=None, keepdim=True, out=out)
        else:
            reference = torch.ops.aten.nanquantile.scalar_out(
                ref_inp, q, None, True, interpolation="linear", out=ref_out
            )
            result = flag_gems.nanquantile_scalar_out(
                inp, q, dim=None, keepdim=True, out=out
            )
        assert result is out
        assert reference is ref_out
    elif tensor_q:
        reference = torch.nanquantile(ref_inp, ref_q, keepdim=True)
        result = flag_gems.nanquantile(inp, q, keepdim=True)
    else:
        reference = torch.nanquantile(ref_inp, q, keepdim=True)
        result = flag_gems.nanquantile_scalar(inp, q, keepdim=True)
    assert result.shape == reference.shape
    _assert_close(result, reference, torch.float32, inp.numel())


@pytest.mark.nanquantile
@pytest.mark.parametrize("valid_count", [0, 1])
def test_nanquantile_maximum_reduction_one_valid(valid_count):
    # Exercise the binary-search upper bound through the complete public path.
    size = 1 << 24
    inp = torch.full((size,), float("nan"), device=flag_gems.device)
    if valid_count:
        inp[0] = 13.0
    q = torch.tensor([0.0, 0.5, 1.0], device=inp.device)
    reference = torch.nanquantile(_reference_input(inp), _reference_input(q))
    result = flag_gems.nanquantile(inp, q)
    utils.gems_assert_equal(result, reference, equal_nan=True)


@pytest.mark.nanquantile
@pytest.mark.parametrize("size", [1025, 2049])
def test_nanquantile_large_q_is_tiled(size):
    inp = _input((2, size), torch.float32)
    q = torch.linspace(0, 1, 513, device=inp.device)
    reference = torch.nanquantile(_reference_input(inp), _reference_input(q), dim=1)
    result = flag_gems.nanquantile(inp, q, dim=1)
    _assert_close(result, reference, torch.float32, size)


@pytest.mark.nanquantile
@pytest.mark.parametrize(
    "interpolation", ["linear", "lower", "higher", "nearest", "midpoint"]
)
def test_nanquantile_gather_interpolations(interpolation):
    inp = _input((2, 4097), torch.float32)
    q = torch.tensor([0.13, 0.51, 0.92], device=inp.device)
    reference = torch.nanquantile(
        _reference_input(inp),
        _reference_input(q),
        dim=1,
        interpolation=interpolation,
    )
    result = flag_gems.nanquantile(inp, q, dim=1, interpolation=interpolation)
    _assert_close(result, reference, torch.float32, inp.shape[1])


@pytest.mark.nanquantile_out
def test_nanquantile_noncontiguous_out():
    inp = _input((3, 1025), torch.float32)
    q = torch.tensor([0.2, 0.5, 0.8], device=inp.device)
    ref_inp, ref_q = _reference_input(inp), _reference_input(q)
    out = torch.empty((3, 3), device=inp.device).T
    ref_out = torch.empty((3, 3), device=ref_inp.device).T
    reference = torch.ops.aten.nanquantile.out(
        ref_inp, ref_q, 1, False, interpolation="linear", out=ref_out
    )
    result = flag_gems.nanquantile_out(inp, q, dim=1, out=out)
    assert result is out
    assert reference is ref_out
    assert not result.is_contiguous()
    _assert_close(result, reference, torch.float32, inp.shape[1])


@pytest.mark.nanquantile
@pytest.mark.parametrize("size", [1, 1024, 1025, 4097])
def test_nanquantile_all_nan_and_path_boundaries(size):
    inp = torch.full((3, size), float("nan"), device=flag_gems.device)
    inp[1, 0] = -float("inf")
    inp[1, -1] = float("inf")
    q = torch.tensor([0.0, 0.5, 1.0], device=inp.device)
    reference = torch.nanquantile(_reference_input(inp), _reference_input(q), dim=1)
    result = flag_gems.nanquantile(inp, q, dim=1)
    _assert_close(result, reference, torch.float32, size)


@pytest.mark.nanquantile
def test_nanquantile_special_values_and_scalar_tensor_q():
    inp = torch.tensor(
        [[float("nan"), -0.0, 0.0, -float("inf"), float("inf"), 2.0]],
        device=flag_gems.device,
    )
    q = torch.tensor(0.5, device=inp.device)
    reference = torch.nanquantile(_reference_input(inp), _reference_input(q), dim=1)
    result = flag_gems.nanquantile(inp, q, dim=1)
    _assert_close(result, reference, torch.float32, inp.shape[1])
    comparison = utils.to_cpu(result, reference)
    result_valid = ~torch.isnan(comparison)
    reference_valid = ~torch.isnan(reference)
    utils.gems_assert_equal(
        torch.signbit(comparison)[result_valid],
        torch.signbit(reference)[reference_valid],
    )


@pytest.mark.nanquantile
def test_nanquantile_errors():
    inp = torch.randn((3, 5), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.nanquantile(
            inp.to(torch.float16), torch.tensor(0.5, device=inp.device)
        )
    with pytest.raises(RuntimeError):
        flag_gems.nanquantile(inp, torch.ones((1, 1), device=inp.device))
    with pytest.raises(RuntimeError):
        flag_gems.nanquantile(
            inp, torch.tensor(0.5, device=inp.device), interpolation="bad"
        )
    with pytest.raises(RuntimeError):
        flag_gems.nanquantile(torch.empty(0, device=inp.device), 0.5)
    with pytest.raises(RuntimeError):
        flag_gems.nanquantile(
            torch.empty(0, device=inp.device), torch.tensor(0.5, device=inp.device)
        )
