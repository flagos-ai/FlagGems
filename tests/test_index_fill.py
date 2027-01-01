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
import math
from types import SimpleNamespace

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import (
    BOOL_TYPES,
    FLOAT_DTYPES,
    INT_DTYPES,
    gems_assert_equal,
    to_reference,
)
from .conftest import QUICK_MODE, TO_CPU

INDEX_FILL_SHAPES = [(2, 32)] if QUICK_MODE else [(1, 2), (4, 8), (2, 3, 5)]
DIM_LIST = [1] if QUICK_MODE else [0, -1]
INDEX_CASES = ["normal", "negative", "scalar"]
_INDEX_FILL_DTYPES = FLOAT_DTYPES + INT_DTYPES + BOOL_TYPES
INDEX_FILL_DTYPES = [
    pytest.param(
        dtype,
        marks=pytest.mark.skipif(
            flag_gems.device == "npu" and dtype == torch.int16,
            reason="torch_npu does not support int16 index_fill reference",
        ),
    )
    for dtype in _INDEX_FILL_DTYPES
]
INDEX_FILL_OPS = [
    "index_fill",
    "index_fill_",
]
INDEX_FILL_OOB_PATHS = ("python_contiguous", "python_strided")


# The earlier "core dumped" verdict came from the device-side aten reference of
# test_index_fill_tensor_value, not from the kernels under test: on enflame GCU,
# aten index_fill aborts when the 0-dim value tensor stays on the host while the
# other operands are on the device (see _to_ref_value below). With the
# reference value moved onto the reference device, the whole module runs on GCU:
# 230 passed with --ref=cpu (the accuracy gate default) and with the device-side
# reference, so no module-level skip is needed.


def _make_input(shape, dtype):
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, device=flag_gems.device).bool()
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return torch.randint(-10, 10, shape, dtype=dtype, device=flag_gems.device)


def _cpu_ref(dtype, index):
    # Kunlunxin's device aten index_fill reference is unusable for int16/bool
    # (XDNN_UNIMPLEMENTED) and for negative last-dim entries (it leaves the
    # final outer slice unfilled). Use the same-interface CPU reference for the
    # expected values; the kernels still run on the device. Other dtypes and
    # vendors keep the configured reference.
    if TO_CPU or flag_gems.vendor_name != "kunlunxin":
        return False
    return dtype in (torch.int16, torch.bool) or bool((index < 0).any().item())


def _scalar_value(dtype):
    if dtype == torch.bool:
        return True
    if dtype.is_floating_point:
        return -3.5
    return -3


def _make_index(dim_size, case):
    if case == "normal":
        values = [0, dim_size - 1] if dim_size > 1 else [0]
        return torch.tensor(values, dtype=torch.long, device=flag_gems.device)
    if case == "negative":
        return torch.tensor([-1], dtype=torch.long, device=flag_gems.device)
    if case == "scalar":
        return torch.tensor(0, dtype=torch.long, device=flag_gems.device)
    raise ValueError(f"Unknown index case: {case}")


def _to_ref_value(value):
    if isinstance(value, torch.Tensor):
        return to_reference(value, False)
    return value


@pytest.mark.index_fill
@pytest.mark.parametrize("shape", INDEX_FILL_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", INDEX_FILL_DTYPES)
@pytest.mark.parametrize("index_case", INDEX_CASES)
def test_index_fill_scalar(shape, dim, dtype, index_case):
    inp = _make_input(shape, dtype)
    dim = dim % inp.ndim
    index = _make_index(inp.size(dim), index_case)
    value = _scalar_value(dtype)

    cpu_ref = _cpu_ref(dtype, index)
    ref_inp = inp.cpu() if cpu_ref else to_reference(inp, False)
    ref_index = index.cpu() if cpu_ref else to_reference(index, False)
    ref_out = ref_inp.index_fill(dim, ref_index, value)

    res_out = flag_gems.index_fill(inp, dim, index, value)

    gems_assert_equal(res_out, ref_out)
    assert res_out is not inp


@pytest.mark.index_fill_
@pytest.mark.parametrize("shape", INDEX_FILL_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", INDEX_FILL_DTYPES)
@pytest.mark.parametrize("index_case", INDEX_CASES)
def test_index_fill_scalar_(shape, dim, dtype, index_case):
    inp = _make_input(shape, dtype)
    dim = dim % inp.ndim
    index = _make_index(inp.size(dim), index_case)
    value = _scalar_value(dtype)

    cpu_ref = _cpu_ref(dtype, index)
    ref_inp = inp.cpu() if cpu_ref else to_reference(inp.clone(), False)
    ref_index = index.cpu() if cpu_ref else to_reference(index, False)
    ref_inp.index_fill_(dim, ref_index, value)

    res_out = flag_gems.index_fill_(inp, dim, index, value)

    assert res_out is inp
    gems_assert_equal(inp, ref_inp)


@pytest.mark.index_fill
@pytest.mark.parametrize("dtype", INDEX_FILL_DTYPES)
@pytest.mark.parametrize("value_device", ["device", "cpu"])
def test_index_fill_tensor_value(dtype, value_device):
    inp = _make_input((3, 4), dtype)
    index = torch.tensor([1, -1], dtype=torch.long, device=flag_gems.device)
    value = torch.tensor(
        _scalar_value(dtype),
        dtype=dtype,
        device=flag_gems.device if value_device == "device" else "cpu",
    )

    cpu_ref = _cpu_ref(dtype, index)
    ref_inp = inp.cpu() if cpu_ref else to_reference(inp, False)
    ref_index = index.cpu() if cpu_ref else to_reference(index, False)
    ref_value = value.cpu() if cpu_ref else _to_ref_value(value)
    ref_out = ref_inp.index_fill(1, ref_index, ref_value)

    res_out = flag_gems.index_fill(inp, 1, index, value)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.index_fill_
def test_index_fill_duplicate_index():
    inp = torch.arange(12, dtype=torch.float32, device=flag_gems.device).reshape(3, 4)
    index = torch.tensor([1, 1, -1], dtype=torch.long, device=flag_gems.device)
    cpu_ref = _cpu_ref(inp.dtype, index)
    ref_inp = inp.cpu() if cpu_ref else to_reference(inp.clone(), False)
    ref_index = index.cpu() if cpu_ref else to_reference(index, False)
    ref_inp.index_fill_(1, ref_index, -7.0)

    flag_gems.index_fill_(inp, 1, index, -7.0)

    gems_assert_equal(inp, ref_inp)


@pytest.mark.index_fill_
@pytest.mark.parametrize("shape", [(2, 16321), (4, 151936)])
def test_index_fill_large_row_fill(shape):
    # A large inner size used to produce a 2-D (m, n) launch with more than 255
    # n-blocks, which backends such as Enflame GCU reject ("out of resource:
    # grid.y"). The fill must stay within the launch limits and stay exact.
    inp = torch.arange(
        shape[0] * shape[1], dtype=torch.float32, device=flag_gems.device
    ).reshape(shape)
    index = torch.tensor([0, shape[0] - 1], dtype=torch.long, device=flag_gems.device)

    ref_inp = to_reference(inp.clone(), False)
    ref_index = to_reference(index, False)
    ref_inp.index_fill_(0, ref_index, -5.0)

    res_out = flag_gems.index_fill_(inp, 0, index, -5.0)

    assert res_out is inp
    gems_assert_equal(inp, ref_inp)


@pytest.mark.index_fill_
def test_index_fill_grid_stride(monkeypatch):
    # Cap the flat launch below the number of tile blocks so the kernel's
    # grid-stride loop runs several iterations; this is what keeps oversized
    # fills legal on backends with small grid limits. Vendor overrides (e.g.
    # Ascend's `_ascend.ops.index_fill`) bound their own launches and have no
    # `_MAX_GRID`; the correctness checks below still run for them.
    index_fill_ops = importlib.import_module(flag_gems.index_fill_.__module__)
    if hasattr(index_fill_ops, "_MAX_GRID"):
        monkeypatch.setattr(index_fill_ops, "_MAX_GRID", 3)

    shape = (256, 16)
    inp = torch.arange(
        shape[0] * shape[1], dtype=torch.float32, device=flag_gems.device
    ).reshape(shape)
    index = torch.arange(shape[0], dtype=torch.long, device=flag_gems.device)

    ref_inp = to_reference(inp.clone(), False)
    ref_index = to_reference(index, False)
    ref_inp.index_fill_(0, ref_index, -6.0)
    flag_gems.index_fill_(inp, 0, index, -6.0)
    gems_assert_equal(inp, ref_inp)

    # Same fill through the generic strided kernel (non-contiguous input).
    base = torch.arange(
        shape[1] * shape[0], dtype=torch.float32, device=flag_gems.device
    ).reshape(shape[1], shape[0])
    view = base.t()
    ref_view = to_reference(view.clone(), False)
    ref_view.index_fill_(0, ref_index, -6.0)
    flag_gems.index_fill_(view, 0, index, -6.0)
    gems_assert_equal(view, ref_view)


@pytest.mark.index_fill
def test_index_fill_noncontiguous():
    # Functional fill on a transposed view: the output is a strided clone
    # filled via the generic strided kernel, and the input is left untouched.
    base = torch.arange(12, dtype=torch.float32, device=flag_gems.device).reshape(3, 4)
    view = base.t()
    index = torch.tensor([0, -1], dtype=torch.long, device=flag_gems.device)

    cpu_ref = _cpu_ref(view.dtype, index)
    ref_view = view.cpu() if cpu_ref else to_reference(view.clone(), False)
    ref_index = index.cpu() if cpu_ref else to_reference(index, False)
    ref_out = ref_view.index_fill(1, ref_index, -8.0)

    res_out = flag_gems.index_fill(view, 1, index, -8.0)

    gems_assert_equal(res_out, ref_out)
    assert res_out is not view
    assert torch.equal(
        base,
        torch.arange(12, dtype=torch.float32, device=flag_gems.device).reshape(3, 4),
    )


@pytest.mark.index_fill_
@pytest.mark.parametrize("layout", ["plain", "dense", "overlapping"])
def test_index_fill_noncontiguous_int32_inplace(layout):
    if layout == "dense":
        inp = (
            torch.arange(304, dtype=torch.int32, device=flag_gems.device)
            .remainder(251)
            .to(torch.uint8)
        )
        planes = [
            inp[:48].view(4, 12),
            inp[48:176].view(4, 32),
            inp[176:].view(4, 32),
        ]
    else:
        inp = torch.arange(20, dtype=torch.int32, device=flag_gems.device).view(4, 5)
        planes = [inp[:, :3], inp[:, 2:]] if layout == "overlapping" else [inp]
    targets = [plane.view(torch.int32) for plane in planes]
    ref_inp = to_reference(inp.clone(), False)
    if layout == "dense":
        ref_planes = [
            ref_inp[:48].view(4, 12),
            ref_inp[48:176].view(4, 32),
            ref_inp[176:].view(4, 32),
        ]
    else:
        ref_planes = (
            [ref_inp[:, :3], ref_inp[:, 2:]] if layout == "overlapping" else [ref_inp]
        )
    ref_targets = [plane.view(torch.int32) for plane in ref_planes]
    index = torch.tensor([3], dtype=torch.long, device=flag_gems.device)
    ref_index = to_reference(index, False)

    for target in ref_targets:
        target.index_fill_(0, ref_index, 0)
    for target in targets:
        result = flag_gems.index_fill_(target, 0, index, 0)
        assert result is target

    torch.testing.assert_close(to_reference(inp, False), ref_inp, rtol=0, atol=0)


def _generic_index_fill_module():
    index_fill_ops = importlib.import_module(flag_gems.index_fill_.__module__)
    if not hasattr(index_fill_ops, "_int64_needs_unmasked_store"):
        pytest.skip("vendor index_fill override does not use the generic launcher")
    return index_fill_ops


INT64_OFFSET_MODES = [
    pytest.param(False, id="int32_offsets"),
    pytest.param(True, id="int64_offsets"),
]


def _force_int64_tail_path(monkeypatch, index_fill_ops, int64_offsets):
    if int64_offsets:
        if not index_fill_ops.runtime_device.support_int64:
            pytest.skip("test device does not support int64 offsets")
        monkeypatch.setattr(
            index_fill_ops,
            "_int64_needs_unmasked_store",
            lambda out: out.dtype == torch.int64,
        )
    else:
        # Reproduce the Enflame GCU300 capability flag on any test device so
        # the int64 unmasked-store path is exercised by the regular CI.
        monkeypatch.setattr(
            index_fill_ops, "runtime_device", SimpleNamespace(support_int64=False)
        )


INT64_TAIL_CASES = [
    ((3, 16321), 0, [1]),
    ((2, 16321), 0, [0]),
    ((3, 100), 0, [0]),
    ((3, 16384), 0, [1]),
    ((3, 16320), 0, [1]),
]


@pytest.mark.index_fill_
@pytest.mark.parametrize("int64_offsets", INT64_OFFSET_MODES)
@pytest.mark.parametrize("shape,dim,index_values", INT64_TAIL_CASES)
def test_index_fill_int64_tail_inplace(
    monkeypatch, int64_offsets, shape, dim, index_values
):
    # Large int64 fills with a non-aligned inner size used to leave inactive
    # lanes in the final store row; on GCU300 those lanes clobbered the next
    # row with zeros. The tail path must keep the surrounding rows intact.
    index_fill_ops = _generic_index_fill_module()
    _force_int64_tail_path(monkeypatch, index_fill_ops, int64_offsets)

    inp = torch.arange(
        math.prod(shape), dtype=torch.int64, device=flag_gems.device
    ).reshape(shape)
    index = torch.tensor(index_values, dtype=torch.long, device=flag_gems.device)

    ref_inp = to_reference(inp.clone(), False)
    ref_index = to_reference(index, False)
    ref_inp.index_fill_(dim, ref_index, -1)

    original_pointer = inp.data_ptr()
    returned = flag_gems.index_fill_(inp, dim, index, -1)

    assert returned is inp
    assert inp.data_ptr() == original_pointer
    gems_assert_equal(inp, ref_inp)


@pytest.mark.index_fill
@pytest.mark.parametrize("shape", [(3, 16321), (2, 16321), (3, 100)])
def test_index_fill_int64_tail_out_of_place(monkeypatch, shape):
    # The functional entry point owns both a flat copy and the fill, so its
    # copy tail must be scalar as well while keeping input/allocation semantics.
    index_fill_ops = _generic_index_fill_module()
    _force_int64_tail_path(monkeypatch, index_fill_ops, False)

    source = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape)
    inp = source.to(flag_gems.device)
    index = torch.tensor([0], dtype=torch.long, device=flag_gems.device)
    ref_out = to_reference(inp.clone(), False)
    ref_out.index_fill_(0, to_reference(index, False), -1)

    res_out = flag_gems.index_fill(inp, 0, index, -1)

    assert res_out is not inp
    gems_assert_equal(res_out, ref_out)
    assert torch.equal(inp.cpu(), source)


@pytest.mark.index_fill_
@pytest.mark.parametrize("int64_offsets", INT64_OFFSET_MODES)
@pytest.mark.parametrize(
    "shape,dim,index_values",
    [
        ((3, 16321), 0, [1]),
        ((3, 100), 0, [0]),
    ],
)
def test_index_fill_int64_tail_strided(
    monkeypatch, int64_offsets, shape, dim, index_values
):
    index_fill_ops = _generic_index_fill_module()
    _force_int64_tail_path(monkeypatch, index_fill_ops, int64_offsets)

    base_shape = (shape[0], shape[1] * 2)
    base = torch.arange(
        math.prod(base_shape), dtype=torch.int64, device=flag_gems.device
    ).reshape(base_shape)
    view = base[:, ::2]
    assert not view.is_contiguous()
    index = torch.tensor(index_values, dtype=torch.long, device=flag_gems.device)

    ref_base = to_reference(base.clone(), False)
    ref_base[:, ::2].index_fill_(dim, to_reference(index, False), -1)

    returned = flag_gems.index_fill_(view, dim, index, -1)

    assert returned is view
    gems_assert_equal(base, ref_base)


class _KernelRecorder:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((self.name, grid, args, kwargs))

        return launch


@pytest.mark.index_fill_
@pytest.mark.parametrize("int64_offsets", INT64_OFFSET_MODES)
@pytest.mark.parametrize("shape,fill_numel", [((3, 16321), 16321), ((3, 100), 100)])
def test_index_fill_int64_tail_launch_partition(
    monkeypatch, int64_offsets, shape, fill_numel
):
    # The generic launcher must never hand a partial block to the masked fill
    # kernel for int64 data; the remainder goes to the scalar tail kernel.
    index_fill_ops = _generic_index_fill_module()
    _force_int64_tail_path(monkeypatch, index_fill_ops, int64_offsets)
    calls = []
    monkeypatch.setattr(
        index_fill_ops, "index_fill_kernel", _KernelRecorder("fill", calls)
    )
    monkeypatch.setattr(
        index_fill_ops, "index_fill_tail_kernel", _KernelRecorder("tail", calls)
    )

    out = torch.empty(shape, dtype=torch.int64)
    index = torch.tensor([1], dtype=torch.long)
    index_fill_ops._index_fill_contiguous_launch(out, 0, index, -1, False, fill_numel)

    full = fill_numel - fill_numel % index_fill_ops._BLOCK_SIZE
    tail = fill_numel - full
    assert [call[0] for call in calls] == (
        (["fill"] if full else []) + (["tail"] if tail else [])
    )
    if full:
        _, grid, args, kwargs = calls[0]
        assert grid[0] <= index_fill_ops._MAX_GRID
        assert args[3] == full
        assert full % index_fill_ops._BLOCK_SIZE == 0
        assert kwargs["INT64_OFFSETS"] is int64_offsets
    if tail:
        _, grid, args, kwargs = calls[-1]
        assert grid == (tail,)
        assert args[3] == full
        assert args[4] == fill_numel
        assert kwargs["INT64_OFFSETS"] is int64_offsets


@pytest.mark.index_fill
@pytest.mark.parametrize("numel,tail", [(3 * 16321, 835), (300, 300)])
def test_index_fill_int64_copy_tail_launch_partition(monkeypatch, numel, tail):
    index_fill_ops = _generic_index_fill_module()
    _force_int64_tail_path(monkeypatch, index_fill_ops, False)
    calls = []
    monkeypatch.setattr(
        index_fill_ops,
        "index_fill_copy_kernel",
        _KernelRecorder("copy", calls),
    )
    monkeypatch.setattr(
        index_fill_ops,
        "index_fill_copy_tail_kernel",
        _KernelRecorder("copy_tail", calls),
    )

    out = torch.empty(numel, dtype=torch.int64)
    inp = torch.empty(numel, dtype=torch.int64)
    index_fill_ops._launch_copy(out, inp)

    full = numel - numel % index_fill_ops._COPY_BLOCK_SIZE
    assert tail == numel - full
    expected = (["copy"] if full else []) + (["copy_tail"] if tail else [])
    assert [call[0] for call in calls] == expected
    if full:
        _, grid, args, kwargs = calls[0]
        assert grid[0] <= index_fill_ops._MAX_GRID
        assert args[2] == full
        assert full % index_fill_ops._COPY_BLOCK_SIZE == 0
    if tail:
        _, grid, args, _ = calls[-1]
        assert grid == (tail,)
        assert args[2] == full
        assert args[3] == numel


INDEX_FILL_BACKWARD_CASES = [((1, 2), 0), ((4, 8), 0), ((2, 3, 5), 2)]


@pytest.mark.index_fill_backward
@pytest.mark.parametrize("shape, dim", INDEX_FILL_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_fill_backward(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    index = torch.randperm(shape[dim], device=flag_gems.device)[: shape[dim] // 2]
    value = torch.tensor(2.0, dtype=dtype, device=flag_gems.device)
    value.requires_grad_(True)

    # KLX device aten index_fill rejects an empty index (XDNN INVALID
    # PARAMETER); use the same-interface CPU reference for that case. Other
    # shapes keep the configured reference.
    cpu_ref = not TO_CPU and flag_gems.vendor_name == "kunlunxin" and index.numel() == 0
    if cpu_ref:
        ref_inp = utils.to_reference(inp.cpu(), True)
        ref_index = index.cpu()
        ref_value = utils.to_reference(value.cpu(), True)
    else:
        ref_inp = utils.to_reference(inp, True)
        ref_index = utils.to_reference(index)
        ref_value = utils.to_reference(value, True)

    ref_out = torch.index_fill(ref_inp, dim, ref_index, ref_value)
    res_out = flag_gems.index_fill(inp, dim, index, value)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = (
        utils.to_reference(out_grad.cpu(), True)
        if cpu_ref
        else utils.to_reference(out_grad, True)
    )

    res_dinp, res_dval = torch.autograd.grad(res_out, (inp, value), out_grad)
    ref_dinp, ref_dval = torch.autograd.grad(
        ref_out, (ref_inp, ref_value), ref_out_grad
    )
    utils.gems_assert_close(res_dinp, ref_dinp, dtype)
    utils.gems_assert_close(res_dval, ref_dval, dtype)

    res_dinp_direct, res_dval_direct = flag_gems.index_fill_backward(
        out_grad, dim, index, True
    )
    utils.gems_assert_close(res_dinp_direct, ref_dinp, dtype)
    utils.gems_assert_close(res_dval_direct, ref_dval, dtype)


@pytest.mark.index_fill
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon dense fill path")
def test_index_fill_hygon_dense():
    inp = torch.arange(2048 * 4096, dtype=torch.float32, device=flag_gems.device)
    inp = inp.reshape(2048, 4096)
    index = torch.arange(-4096, 0, device=flag_gems.device)[::2]
    index[-1] = index[0]
    value = torch.tensor(-4.0, dtype=inp.dtype, device=inp.device)
    expected = torch.index_fill(
        to_reference(inp), 1, to_reference(index), to_reference(value)
    )

    gems_assert_equal(flag_gems.index_fill(inp, 1, index, value), expected)
    assert flag_gems.index_fill_(inp, 1, index, value) is inp
    gems_assert_equal(inp, expected)


@pytest.mark.index_fill_backward
@pytest.mark.parametrize(
    "needs_input_grad, needs_value_grad", [(True, False), (False, True)]
)
def test_index_fill_backward_one_gradient(needs_input_grad, needs_value_grad):
    inp = torch.randn(64, 16, device=flag_gems.device, requires_grad=needs_input_grad)
    value = torch.tensor(2.0, device=flag_gems.device, requires_grad=needs_value_grad)
    index = torch.tensor([1, 3, 15], device=flag_gems.device)
    out_grad = torch.arange(16, dtype=inp.dtype, device=inp.device)
    out_grad = out_grad.expand_as(inp).contiguous()
    inputs = (inp,) if needs_input_grad else (value,)

    ref_inp = to_reference(inp)
    ref_value = to_reference(value)
    ref_out = torch.index_fill(ref_inp, -1, to_reference(index), ref_value)
    ref_inputs = (ref_inp,) if needs_input_grad else (ref_value,)
    (expected,) = torch.autograd.grad(ref_out, ref_inputs, to_reference(out_grad))

    out = flag_gems.index_fill(inp, -1, index, value)
    (actual,) = torch.autograd.grad(out, inputs, out_grad)
    gems_assert_equal(actual, expected)
