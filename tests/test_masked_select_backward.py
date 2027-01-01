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

FLOAT_DTYPES = [torch.float32] if cfg.QUICK_MODE else utils.FLOAT_DTYPES
SHAPES = [(0,), (17,), (4096,), (4097,), (128, 256), (65536,), (65537,)]
BOUNDARY_SHAPES = [(32769,), (262144,), (262145,)]
if not cfg.QUICK_MODE:
    SHAPES += [(1024, 1024)]


EXTENDED_DTYPES = [
    torch.bool,
    torch.int32,
    pytest.param(
        torch.float64,
        # The fp64 path needs an fp64 datapath: torch_xmlir silently downcasts
        # float64 to float32 on Kunlunxin, Enflame downcasts too, and Ascend has
        # no fp64 support at all (so the kernel does not compile there).
        marks=pytest.mark.skipif(
            not utils.fp64_is_supported,
            reason="float64 is not supported on this device",
        ),
    ),
]
if utils.complex_is_supported:
    EXTENDED_DTYPES.append(torch.complex64)


@pytest.fixture(autouse=True)
def _cpu_reference_on_kunlunxin(monkeypatch):
    """Compute the reference on CPU on Kunlunxin.

    CI runs this file without ``--ref cpu``. The on-device eager
    ``masked_select_backward`` cannot serve as the reference on XPU:
    ``torch_xmlir``'s ``masked_scatter`` does not implement bool/complex
    inputs, and the eager result keeps the input's memory format while
    upstream ATen always returns a contiguous tensor. Flip the shared
    ``--ref cpu`` switch for the duration of each test, so the reference
    follows the same path as that mode.
    """
    if flag_gems.vendor_name == "kunlunxin":
        monkeypatch.setattr(utils, "TO_CPU", True)


def _make_args(shape, dtype, threshold=0.5):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.rand(shape, device=flag_gems.device) < threshold
    grad = torch.randn(int(mask.sum()), dtype=dtype, device=flag_gems.device)
    return grad, inp, mask


def _assert_matches_reference(grad, inp, mask):
    ref = torch.ops.aten.masked_select_backward.default(
        utils.to_reference(grad),
        utils.to_reference(inp),
        utils.to_reference(mask),
    )
    result = flag_gems.masked_select_backward(grad, inp, mask)
    utils.gems_assert_equal(result, ref)
    assert result.stride() == ref.stride()


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_select_backward(shape, dtype):
    _assert_matches_reference(*_make_args(shape, dtype))


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("shape", BOUNDARY_SHAPES)
def test_accuracy_masked_select_backward_kernel_boundaries(shape):
    _assert_matches_reference(*_make_args(shape, torch.float32))


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("shape", [(32769,), (262145,)])
@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_accuracy_masked_select_backward_mask_extremes(shape, threshold):
    grad, inp, mask = _make_args(shape, torch.float32, threshold)
    # ATen accepts a source longer than the number of selected mask entries.
    grad = torch.cat((grad, torch.randn(3, device=flag_gems.device)))
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("dtype", EXTENDED_DTYPES)
def test_accuracy_masked_select_backward_extended_dtypes(dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype == torch.complex64
        and not utils.TO_CPU
    ):
        pytest.skip(
            "on-device native aten masked_select_backward aborts for complex64 "
            "on enflame; the CPU reference path covers this dtype"
        )
    shape = (73, 71)
    mask = torch.rand(shape, device=flag_gems.device) < 0.4
    if dtype == torch.bool:
        inp = torch.rand(shape, device=flag_gems.device) < 0.5
        grad = torch.rand(int(mask.sum()), device=flag_gems.device) < 0.5
    elif dtype.is_complex:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        grad = torch.randn(int(mask.sum()), dtype=dtype, device=flag_gems.device)
    elif dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        grad = torch.randn(int(mask.sum()), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-5, 6, shape, dtype=dtype, device=flag_gems.device)
        grad = torch.randint(
            -5, 6, (int(mask.sum()),), dtype=dtype, device=flag_gems.device
        )
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("case", ["input", "mask"])
def test_accuracy_masked_select_backward_broadcast(case):
    inp_shape, mask_shape = ((1, 7), (5, 7)) if case == "input" else ((5, 7), (1, 7))
    inp = torch.randn(inp_shape, device=flag_gems.device)
    mask = torch.rand(mask_shape, device=flag_gems.device) < 0.5
    count = int(torch.broadcast_tensors(inp, mask)[1].sum())
    grad = torch.randn(count, device=flag_gems.device)
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("layout", ["transpose", "channels_last"])
def test_accuracy_masked_select_backward_preserves_layout(layout):
    if layout == "transpose":
        inp = torch.randn((11, 7), device=flag_gems.device).T
    elif flag_gems.vendor_name == "ascend":
        pytest.skip("channels_last memory format is not supported on NPU")
    else:
        inp = torch.randn((2, 3, 5, 7), device=flag_gems.device).contiguous(
            memory_format=torch.channels_last
        )
    mask = (torch.rand_like(inp) < 0.5).contiguous()
    grad = torch.randn(int(mask.sum()), device=flag_gems.device)
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize(
    "input_shape,mask_shape",
    [
        ((), (3, 5)),
        ((2, 1, 5), (3, 1)),
        ((0, 3), (1, 3)),
        ((2, 3), ()),
    ],
)
def test_masked_select_backward_broadcast_metadata(input_shape, mask_shape):
    inp = torch.randn(input_shape, device=flag_gems.device)
    mask = torch.rand(mask_shape, device=flag_gems.device) < 0.5
    count = int(torch.broadcast_tensors(inp, mask)[1].sum())
    grad = torch.randn(count, device=flag_gems.device)
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
def test_masked_select_backward_broadcast_nonzero_storage_offset():
    inp = torch.randn((4, 5), device=flag_gems.device)[1:2]
    mask = (torch.rand((5, 4), device=flag_gems.device) < 0.5)[:, 1:].T
    grad = torch.randn(int(mask.sum()), device=flag_gems.device)
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
def test_masked_select_backward_incompatible_broadcast():
    inp = torch.randn((2, 3), device=flag_gems.device)
    mask = torch.ones((4, 3), dtype=torch.bool, device=flag_gems.device)
    grad = torch.ones(12, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.ops.aten.masked_select_backward(
            utils.to_reference(grad), utils.to_reference(inp), utils.to_reference(mask)
        )
    with pytest.raises(RuntimeError):
        flag_gems.masked_select_backward(grad, inp, mask)


@pytest.mark.masked_select_backward
def test_accuracy_masked_select_backward_noncontiguous_inputs():
    inp = torch.randn((67, 65), device=flag_gems.device)
    mask = (torch.rand((65, 67), device=flag_gems.device) < 0.5).T
    grad_storage = torch.randn(int(mask.sum()) * 2, device=flag_gems.device)
    grad = grad_storage[::2]
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
def test_masked_select_backward_errors():
    inp = torch.randn((8,), device=flag_gems.device)
    grad = torch.randn((4,), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.masked_select_backward(grad, inp, torch.ones_like(inp))
    with pytest.raises(RuntimeError):
        flag_gems.masked_select_backward(
            grad.to(torch.float64), inp, torch.ones_like(inp, dtype=torch.bool)
        )

    mask = torch.ones_like(inp, dtype=torch.bool)
    error = "Number of elements of source < number of ones in mask"
    with pytest.raises(RuntimeError, match=error):
        flag_gems.masked_select_backward(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("size", [17, 65537, 262145])
@pytest.mark.parametrize(
    "dtype",
    [torch.int32] + ([torch.int64] if utils.int64_is_supported else []),
)
def test_masked_select_backward_large_integer_values(size, dtype):
    inp = torch.zeros(size, dtype=dtype, device=flag_gems.device)
    # int32 indices: torch.arange defaults to int64, and comparing an int64
    # tensor aborts the process on backends without int64 support.
    mask = (
        torch.arange(size, dtype=torch.int32, device=inp.device) % 3 != 0
        if not utils.int64_is_supported
        else torch.arange(size, device=inp.device) % 3 != 0
    )
    count = int(mask.sum())
    base = 2**25 + 1 if dtype == torch.int32 else 2**60 + 1
    grad = torch.arange(count, dtype=dtype, device=inp.device) + base
    grad[::2] = -grad[::2]
    _assert_matches_reference(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize(
    "dtype",
    (
        [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
        if utils.complex_is_supported
        else []
    ),
)
def test_masked_select_backward_conjugated_grad(dtype):
    inp = torch.randn(73, dtype=dtype, device=flag_gems.device)
    mask = torch.arange(73, device=inp.device) % 2 == 0
    grad = torch.randn(int(mask.sum()), dtype=dtype, device=inp.device).conj()
    assert grad.is_conj() and grad.is_contiguous()
    _assert_matches_reference(grad, inp, mask)
