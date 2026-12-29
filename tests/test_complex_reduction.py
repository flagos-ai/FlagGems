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

import importlib

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from tests import accuracy_utils as utils

pytestmark = [
    pytest.mark.sum,
    pytest.mark.sum_dim,
    pytest.mark.sum_out,
    pytest.mark.sum_dim_out,
    pytest.mark.mean,
    pytest.mark.mean_dim,
    pytest.mark.prod,
    pytest.mark.prod_dim,
    pytest.mark.skipif(
        not utils.complex_is_supported or flag_gems.vendor_name == "enflame",
        reason=(
            "backend does not advertise complex tensor storage support; "
            "enflame GCU Triton frontend cannot lower complex dtypes and native "
            "aten complex reductions abort on device"
        ),
    ),
]


def _require_dtype(dtype):
    if dtype in (torch.float64, torch.complex128) and not utils.fp64_is_supported:
        pytest.skip("complex128 requires real FP64 storage and arithmetic support")
    if dtype == torch.int64 and not utils.int64_is_supported:
        pytest.skip("backend does not advertise int64 tensor support")


def _flag(x, flag):
    if flag == "conj":
        return x.conj()
    if flag == "neg":
        return torch._neg_view(x)
    if flag == "both":
        return torch._neg_view(x.conj())
    return x


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize("dim", [None, 1])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("flag", ["normal", "conj", "neg", "both"])
def test_complex_registered_reduction(name, dim, dtype, flag, monkeypatch):
    _require_dtype(dtype)
    source = torch.tensor([[1 + 2j, 3 - 1j], [-2 + 1j, 1 + 0j]], dtype=dtype)
    backing = torch.empty((2, 5), dtype=dtype, device=flag_gems.device)
    x = backing[:, 1::2]
    x.copy_(source.to(flag_gems.device))
    source, x = _flag(source, flag), _flag(x, flag)
    kwargs = {} if dim is None else {"dim": dim}
    expected = getattr(torch, name)(source, **kwargs)
    entry = name if dim is None else name + "_dim"
    original = getattr(flag_gems, entry)
    hits = []
    dispatched = []

    def observed(*args, **kwargs):
        hits.append(True)
        if flag_gems.vendor_name == "kunlunxin" and flag in ("neg", "both"):
            dispatched.append(args[0])
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, entry, observed)
    with utils.scoped_reduction_registration(entry):
        actual = getattr(torch, name)(x, **kwargs)
    assert hits == [True]
    try:
        atol = 1e-7 if dtype == torch.complex128 else 1e-5
        utils.gems_assert_close(actual.cpu(), expected, dtype, atol=atol)
    except AssertionError:
        # Negative dispatch may resolve the view before the vendor entry.
        # Report only the fixed 2x2 fixture, and keep the original assertion.
        if dispatched:
            seen = dispatched[0]
            direct = original(x, **kwargs)
            print(
                "XPU negative view:",
                "input",
                (x.is_neg(), x.is_conj(), x.stride()),
                "entry",
                (seen.is_neg(), seen.is_conj(), seen.stride()),
                "entry values",
                seen.cpu().tolist(),
                "direct result",
                direct.cpu().tolist(),
            )
        raise


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize(
    "source_dtype,dtype",
    [
        (torch.float32, torch.complex64),
        (torch.int64, torch.complex64),
        (torch.complex128, torch.complex64),
        (torch.complex64, torch.float32),
        (torch.complex64, torch.int16),
        (torch.complex64, torch.uint8),
        (torch.complex64, torch.bool),
    ],
)
def test_complex_reduction_cast_before_reduce(name, source_dtype, dtype):
    _require_dtype(source_dtype)
    _require_dtype(dtype)
    if name == "mean" and not (dtype.is_floating_point or dtype.is_complex):
        pytest.skip("mean integral dtype rejection is covered by the guard test")
    if source_dtype.is_complex:
        source = torch.tensor([[1 + 1j, -1 - 1j], [0 + 1j, 0 - 1j]], dtype=source_dtype)
        if source_dtype == torch.complex128:
            source[0, 0], source[0, 1] = 16777217 + 1j, -16777216 + 0j
        if dtype == torch.uint8:
            source = torch.tensor(
                [[-1.5 + 3j, 256.9 - 2j], [1.5 + 0j, 2.5 + 1j]], dtype=source_dtype
            )
    else:
        source = torch.tensor([[1, -1], [0, 2]], dtype=source_dtype)
        if source_dtype == torch.int64:
            source[0, 0], source[0, 1] = 2**40 + 1, -(2**40)
    expected = getattr(torch, name)(source, dim=1, dtype=dtype)
    x = source.to(flag_gems.device)
    entry = name + "_dim"
    with utils.scoped_reduction_registration(entry):
        actual = getattr(torch, name)(x, dim=1, dtype=dtype)
    if dtype.is_floating_point or dtype.is_complex:
        utils.gems_assert_close(actual.cpu(), expected, dtype, atol=1e-5)
    else:
        utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize("dim", [None, 1])
@pytest.mark.parametrize(
    "dtype,midpoint", [(torch.float16, 2**-11), (torch.bfloat16, 2**-8)]
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_complex128_reduction_low_precision_rounding(
    name, dim, dtype, midpoint, sign, monkeypatch
):
    _require_dtype(torch.complex128)
    # A direct FP64 -> low-precision cast rounds away from one. ATen's
    # conversion through FP32 lands exactly on the tie and rounds to one.
    # Use one element so CPU/CUDA mean accumulation differences do not enter.
    source = torch.tensor(
        [[complex(sign * (1 + midpoint + 2**-40), 0)]], dtype=torch.complex128
    )
    kwargs = {"dtype": dtype}
    if dim is not None:
        kwargs["dim"] = dim
    expected = getattr(torch, name)(source, **kwargs)
    utils.gems_assert_equal(expected, torch.full_like(expected, sign))
    x = source.to(flag_gems.device)
    entry = name if dim is None else name + "_dim"
    original = getattr(flag_gems, entry)
    hits = []

    def observed(*args, **kwargs):
        hits.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, entry, observed)
    with utils.scoped_reduction_registration(entry):
        actual = getattr(torch, name)(x, **kwargs)
    assert hits == [True]
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int16, torch.uint8])
def test_complex_mean_integer_dtype_guard(dtype):
    source = torch.ones((2, 3), dtype=torch.complex64)
    with pytest.raises(RuntimeError):
        torch.mean(source, dim=1, dtype=dtype)
    x = source.to(flag_gems.device)
    with utils.scoped_reduction_registration("mean_dim"), pytest.raises(RuntimeError):
        torch.mean(x, dim=1, dtype=dtype)


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize(
    "shape,dim", [((), 0), ((0,), 0), ((2, 0, 3), 1), ((0, 2, 3), 1)]
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_complex_reduction_scalar_and_empty(name, shape, dim, keepdim):
    source = torch.ones(shape, dtype=torch.complex64)
    expected = getattr(torch, name)(source, dim=dim, keepdim=keepdim)
    x = source.to(flag_gems.device)
    with utils.scoped_reduction_registration(name + "_dim"):
        actual = getattr(torch, name)(x, dim=dim, keepdim=keepdim)
    utils.gems_assert_close(
        actual.cpu(), expected, expected.dtype, equal_nan=True, atol=1e-5
    )


@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize("keepdim", [False, True])
def test_complex_reduction_multiple_dims(name, keepdim):
    source = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).to(torch.complex64)
    source = (source + 1j).permute(2, 0, 1)
    expected = getattr(torch, name)(source, dim=(2, 0), keepdim=keepdim)
    x = source.permute(1, 2, 0).to(flag_gems.device).permute(2, 0, 1)
    with utils.scoped_reduction_registration(name + "_dim"):
        actual = getattr(torch, name)(x, dim=(2, 0), keepdim=keepdim)
    utils.gems_assert_close(actual.cpu(), expected, expected.dtype, atol=1e-5)


def _view_metadata(tensor):
    return (
        tensor.shape,
        tensor.stride(),
        tensor.data_ptr(),
        tensor.is_conj(),
        tensor.is_neg(),
    )


def _sum_out_cpu(out, actual_backing):
    if flag_gems.vendor_name == "kunlunxin" and out.is_neg():
        # This backend's native device-to-host copy can drop the lazy negative
        # bit. Read unflagged storage and apply the checked view bits on CPU.
        physical = actual_backing[..., 1]
        if out.is_conj():
            physical = physical.conj()
        return torch._neg_view(physical)
    return out.cpu()


@pytest.mark.parametrize("flag", ["normal", "conj", "neg", "both"])
@pytest.mark.parametrize("dim", [None, [1]])
def test_complex_sum_public_out_flags_and_stride(flag, dim, monkeypatch):
    source = torch.tensor([[1 + 2j, -3 + 1j], [2 - 1j, 4 + 0j]])
    expected = torch.sum(source, dim=dim)
    shape = () if dim is None else (2,)
    # Older XPU native full does not implement complex64. Initialize on CPU
    # as for the reference, then retain the real device output view.
    backing = torch.full((*shape, 3), -17 + 3j, dtype=torch.complex64).to(
        flag_gems.device
    )
    out = _flag(backing[..., 1], flag)

    metadata = _view_metadata(out)
    expected_backing = torch.full((*shape, 3), -17 + 3j, dtype=backing.dtype)
    expected_backing[..., 1] = _flag(expected, flag)
    x = source.to(flag_gems.device)
    entry = "sum_out" if dim is None else "sum_dim_out"
    seen = []
    if flag_gems.vendor_name == "kunlunxin":
        original = getattr(flag_gems, entry)

        def observed(*args, **kwargs):
            seen.append(_view_metadata(kwargs["out"]))
            return original(*args, **kwargs)

        observed.__name__ = original.__name__
        monkeypatch.setattr(flag_gems, entry, observed)
    with utils.scoped_reduction_registration(entry):
        result = (
            torch.ops.aten.sum.out(x, out=out)
            if dim is None
            else torch.ops.aten.sum.IntList_out(x, dim, False, out=out)
        )
    assert result is out
    if flag_gems.vendor_name == "kunlunxin":
        assert seen == [metadata], "registered sum saw changed out storage or flags"
    assert _view_metadata(out) == metadata
    actual_backing = backing.cpu()
    utils.gems_assert_equal(actual_backing, expected_backing)
    utils.gems_assert_close(
        _sum_out_cpu(out, actual_backing), expected, expected.dtype, atol=1e-5
    )
    utils.gems_assert_equal(backing[..., 0].cpu(), torch.full(shape, -17 + 3j))
    utils.gems_assert_equal(backing[..., 2].cpu(), torch.full(shape, -17 + 3j))


@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="KunlunXin math-bit dispatch regression",
)
@pytest.mark.parametrize("input_flag", ["normal", "neg", "conj", "both"])
@pytest.mark.parametrize("out_flag", ["normal", "neg", "conj", "both"])
@pytest.mark.parametrize("dim", [None, [1]])
def test_complex_sum_strided_view_input_and_out(input_flag, out_flag, dim):
    source = torch.tensor([[1 + 2j, 3 - 1j], [-2 + 1j, 1 + 0j]], dtype=torch.complex64)
    expected = torch.sum(_flag(source, input_flag), dim=dim)
    initial = torch.full((2, 5), -17 + 3j, dtype=source.dtype)
    initial[:, 1::2] = source
    backing = initial.to(flag_gems.device)
    x = _flag(backing[:, 1::2], input_flag)

    physical = torch.full((*expected.shape, 3), -17 + 3j, dtype=source.dtype)
    bank = physical.to(flag_gems.device)
    cpu_bank = physical.clone()
    physical[..., 1] = _flag(expected, out_flag)
    out = _flag(bank[..., 1], out_flag)
    metadata = _view_metadata(out)
    cpu = _flag(cpu_bank[..., 1], out_flag)
    if dim is None:
        entry, op, args = "sum_out", torch.ops.aten.sum.out, ()
    else:
        entry, op, args = "sum_dim_out", torch.ops.aten.sum.IntList_out, (dim, False)

    with utils.scoped_reduction_registration(entry, "clone", "copy_"):
        assert op(x, *args, out=out) is out
        assert op(_flag(source, input_flag), *args, out=cpu) is cpu

    assert _view_metadata(out) == metadata
    actual_backing = bank.cpu()
    utils.gems_assert_equal(actual_backing, physical)
    utils.gems_assert_equal(_sum_out_cpu(out, actual_backing), expected)
    utils.gems_assert_equal(cpu, expected)
    utils.gems_assert_equal(cpu_bank, physical)
    utils.gems_assert_equal(backing.cpu(), initial)


def test_complex_sum_out_resize_and_input_alias():
    source = torch.tensor([[1 + 2j, -3 + 1j], [2 - 1j, 4 + 0j]])
    expected = torch.sum(source, dim=1)
    x = source.to(flag_gems.device)
    out = x[:, 0]
    with utils.scoped_reduction_registration("sum_dim_out"):
        assert torch.ops.aten.sum.IntList_out(x, [1], False, out=out) is out
    utils.gems_assert_close(out.cpu(), expected, expected.dtype, atol=1e-5)
    out = torch.empty(0, dtype=torch.complex64, device=flag_gems.device)
    with utils.scoped_reduction_registration("sum_out"):
        assert torch.ops.aten.sum.out(source.to(flag_gems.device), out=out) is out
    utils.gems_assert_close(out.cpu(), torch.sum(source), source.dtype, atol=1e-5)


def test_complex_sum_empty_zero_stride_out():
    source = torch.empty((0, 2, 3), dtype=torch.complex64)
    cpu_out = torch.empty(0, dtype=source.dtype).as_strided((0, 3), (0, 0))
    assert torch.ops.aten.sum.IntList_out(source, [1], False, out=cpu_out) is cpu_out
    x = source.to(flag_gems.device)
    out = torch.empty(0, dtype=source.dtype, device=x.device).as_strided((0, 3), (0, 0))
    with utils.scoped_reduction_registration("sum_dim_out"):
        assert torch.ops.aten.sum.IntList_out(x, [1], False, out=out) is out
    utils.gems_assert_equal(out.cpu(), cpu_out)


@pytest.mark.parametrize("dim", [None, [1]])
def test_real_input_complex_sum_out_infers_dtype(dim):
    source = torch.tensor([[1.0, -1.0], [2.0, 3.0]])
    shape = () if dim is None else (2,)
    cpu_out = torch.full(shape, -17 + 3j, dtype=torch.complex64)
    if dim is None:
        with pytest.raises(RuntimeError):
            torch.ops.aten.sum.out(source, out=cpu_out)
    else:
        torch.ops.aten.sum.IntList_out(source, dim, False, out=cpu_out)
    x = source.to(flag_gems.device)
    out = torch.full(shape, -17 + 3j, dtype=torch.complex64).to(x.device)
    entry = "sum_out" if dim is None else "sum_dim_out"
    with utils.scoped_reduction_registration(entry):
        if dim is None:
            with pytest.raises(RuntimeError):
                torch.ops.aten.sum.out(x, out=out)
            utils.gems_assert_equal(out.cpu(), cpu_out)
            return
        actual = torch.ops.aten.sum.IntList_out(x, dim, False, out=out)
    assert actual is out
    utils.gems_assert_close(out.cpu(), cpu_out, cpu_out.dtype, atol=1e-5)


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize("size", [257, 65537])
def test_complex_reduction_multiple_partial_stages(name, size, monkeypatch):
    source = torch.ones(size, dtype=torch.complex64)
    source[-1] = 2 + 3j
    expected = getattr(torch, name)(source)
    stages = []
    if flag_gems.vendor_name == "kunlunxin":
        module = importlib.import_module("flag_gems.utils.complex_reduction")

        class ObservePartial:
            def __init__(self, kernel):
                self.kernel = kernel

            def __getitem__(self, grid):
                launch = self.kernel[grid]

                def record(source, partial, *args, **kwargs):
                    launch(source, partial, *args, **kwargs)
                    stages.append(partial)

                return record

        for op in ("_reduce_complex_tile", "_xpu_short_complex_rows"):
            monkeypatch.setattr(module, op, ObservePartial(getattr(module, op)))
    with utils.scoped_reduction_registration(name):
        actual = getattr(torch, name)(source.to(flag_gems.device))
    try:
        utils.gems_assert_close(actual.cpu(), expected, expected.dtype, atol=1e-5)
    except AssertionError:
        for i, stage in enumerate(stages):
            tail = stage[0, -2:].cpu()
            print(
                f"KunlunXin complex {name} {size}: stage {i} partial tail={tail.tolist()}"
            )
        raise


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize(
    "values",
    [
        [complex(float("inf"), 0)],
        [1 + 0j, complex(float("inf"), 0)],
        [complex(float("inf"), 0), 1 + 0j],
    ],
)
def test_complex_reduction_nonfinite_device_contract(name, values):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU native aten complex64 reduction is unsupported "
            "(topsatenSum returns TOPSATEN_STATUS_NOT_SUPPORT and aborts)"
        )
    # Prefer same-device ATen parity, without FlagGems registration.
    x = torch.tensor(values, dtype=torch.complex64, device=flag_gems.device)
    try:
        native = getattr(torch, name)(x)
    except RuntimeError as exc:
        if (
            flag_gems.vendor_name == "kunlunxin"
            and name in ("sum", "mean")
            and "[NOT IMPLEMENTED]: error code= 4" in str(exc)
            and f"eager_customized/{name}.cpp" in str(exc)
        ):
            # Native XMLIR rejected this exact complex64 reduction. Compare
            # to independent CPU FP64 by component: real-valued division of
            # the mean must not multiply +inf by zero in complex arithmetic.
            source = torch.tensor(values, dtype=torch.complex128)
            reduce = getattr(torch, name)
            expected = torch.complex(reduce(source.real), reduce(source.imag)).to(
                x.dtype
            )
        elif (
            flag_gems.device == "musa"
            and "SetMUTensorDType Unsupported tensor dtype: ComplexFloat" in str(exc)
        ) or (
            flag_gems.vendor_name == "kunlunxin"
            and name == "prod"
            and "[NOT IMPLEMENTED]: error code= 4" in str(exc)
            and "aten_codegen/generated/CUDANativeFunctions.cpp:" in str(exc)
        ):
            # The native reference rejects complex64 here. These fixtures contain
            # one +inf and otherwise positive real units, with zero imaginary
            # inputs. Sum and mean preserve +inf + 0j; CUDA's complex product
            # has an imaginary NaN from inf * 0, in either input order.
            imag = float("nan") if name == "prod" else 0.0
            expected = torch.tensor(complex(float("inf"), imag), dtype=torch.complex64)
        else:
            raise
    else:
        expected = native.cpu()
    with utils.scoped_reduction_registration(name):
        actual = getattr(torch, name)(x).cpu()
    utils.gems_assert_close(
        actual.real, expected.real, torch.float32, equal_nan=True, atol=1e-5
    )
    utils.gems_assert_close(
        actual.imag, expected.imag, torch.float32, equal_nan=True, atol=1e-5
    )


@pytest.mark.skipif(
    flag_gems.vendor_name != "metax", reason="MetaX complex64 global product"
)
@pytest.mark.parametrize(
    "values",
    [
        [],
        [-2 + 3j],
        [2 + 1j, 3 - 2j, -1 + 1j],
        [complex(-float("inf"), 0)],
        [complex(0, float("inf")), 1 + 0j],
        [1 + 0j, complex(0, -float("inf"))],
        [1 + 0j, complex(float("inf"), 0), -1 + 0j],
        [1 + 0j] * 256 + [complex(-float("inf"), 0)],
    ],
)
def test_metax_complex64_global_product(values):
    x = torch.tensor(values, dtype=torch.complex64, device=flag_gems.device)
    expected = torch.prod(x).cpu()
    with utils.scoped_reduction_registration("prod"):
        actual = torch.prod(x).cpu()
    utils.gems_assert_equal(
        torch.view_as_real(actual), torch.view_as_real(expected), equal_nan=True
    )


def test_complex_reduction_legal_graph_replay():
    graph_type = next(
        (
            getattr(torch_device_fn, name)
            for name in ("CUDAGraph", "MUSAGraph", "NPUGraph")
            if hasattr(torch_device_fn, name)
        ),
        None,
    )
    if graph_type is None or not hasattr(torch_device_fn, "graph"):
        pytest.skip("no supported graph API is exposed by this backend")
    source = torch.tensor([[1 + 2j, -3 + 1j], [2 - 1j, 4 + 0j]])
    x = source.to(flag_gems.device)
    out = torch.empty(2, dtype=torch.complex64, device=flag_gems.device)
    warmup = torch_device_fn.Stream()
    warmup.wait_stream(torch_device_fn.current_stream())
    with utils.scoped_reduction_registration("sum_dim_out", "mean", "prod"):
        with torch_device_fn.stream(warmup):
            for _ in range(3):
                torch.sum(x, dim=1, out=out)
                torch.mean(x)
                torch.prod(x)
        torch_device_fn.current_stream().wait_stream(warmup)
        graph = graph_type()
        with torch_device_fn.graph(graph):
            torch.sum(x, dim=1, out=out)
            mean = torch.mean(x)
            product = torch.prod(x)
        source = source + 1
        x.copy_(source.to(flag_gems.device))
        graph.replay()
    torch_device_fn.synchronize()
    utils.gems_assert_close(
        out.cpu(), torch.sum(source, dim=1), source.dtype, atol=1e-5
    )
    utils.gems_assert_close(mean.cpu(), torch.mean(source), source.dtype, atol=1e-5)
    utils.gems_assert_close(product.cpu(), torch.prod(source), source.dtype, atol=1e-5)
