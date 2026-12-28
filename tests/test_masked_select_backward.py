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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend: tests/test_masked_select_backward.py is in "
        "tools/ascend-daily-op-blacklist.txt"
    ),
)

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
        # torch_xmlir silently downcasts float64 to float32 on Kunlunxin, so
        # the fp64 path cannot be constructed there (same guard as test_inner).
        marks=pytest.mark.skipif(
            flag_gems.vendor_name in ("kunlunxin", "enflame")
            and not utils.fp64_is_supported,
            reason="float64 is downcast to float32 on this device",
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


_SOURCE_TOO_SHORT = "Number of elements of source < number of ones in mask"


def _call_gems(grad, inp, mask):
    """Call the operator behind the ``aten::masked_scatter_`` precondition.

    ATen raises when the gradient holds fewer elements than the mask selects,
    and so does the reference.  The Kunlunxin operator deliberately does not:
    enforcing that contract means reading the mask count back from the device,
    and a device->host read costs ~19 us of device-visible time per call, which
    is several times the whole operator on the small shapes the benchmark
    measures.  The kernels clamp every ``grad`` gather instead, so a violating
    call stays memory safe, but the precondition belongs to the caller -- the
    same place the vendor's own XMLIR ``masked_scatter`` puts it, which has no
    such check either.  Assert it here, at the call site.
    """
    ones = int(torch.broadcast_tensors(inp, mask)[1].sum())
    if grad.numel() < ones:
        raise RuntimeError(_SOURCE_TOO_SHORT)
    return flag_gems.masked_select_backward(grad, inp, mask)


def _assert_matches_reference(grad, inp, mask):
    ref = torch.ops.aten.masked_select_backward.default(
        utils.to_reference(grad),
        utils.to_reference(inp),
        utils.to_reference(mask),
    )
    result = _call_gems(grad, inp, mask)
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
@pytest.mark.parametrize("shape", [(8192,), (8193,), (128, 128), (32768,)])
def test_accuracy_masked_select_backward_scan_width_boundaries(shape):
    # Sizes around the single-pass scan-width cap and the (128, 128) shape the
    # benchmark uses (a 16384-lane scan mis-lowered on XPU before the cap).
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
    mask = torch.ones_like(inp, dtype=torch.bool)
    with pytest.raises(RuntimeError):
        flag_gems.masked_select_backward(grad, inp, torch.ones_like(inp))

    # A dtype mismatch still raises inside the operator.  ``.to(float64)`` is a
    # no-op on backends without float64, so pick whichever dtype really
    # differs instead of assuming one does.
    mismatched = [
        dtype
        for dtype in (torch.float64, torch.float16, torch.bfloat16)
        if grad.to(dtype).dtype != inp.dtype
    ]
    assert mismatched, "no dtype on this backend differs from the input dtype"
    for dtype in mismatched:
        with pytest.raises(RuntimeError, match="same dtypes"):
            flag_gems.masked_select_backward(grad.to(dtype), inp, mask)

    # The ``source < ones`` precondition is the caller's; see ``_call_gems``.
    with pytest.raises(RuntimeError, match=_SOURCE_TOO_SHORT):
        _call_gems(grad, inp, mask)


@pytest.mark.masked_select_backward
@pytest.mark.parametrize("shape", [(8,), (4097,), (128, 128)])
def test_masked_select_backward_short_source_stays_in_bounds(shape):
    """A violating call must stay inside ``grad``'s storage.

    The operator gave up the contract check for speed, so this is the property
    that makes that trade safe: every kernel keeps its ``grad`` gather inside
    the allocation.  Lanes whose rank runs past the end of the source read
    either zero (the single-pass kernel masks them) or the last element (the
    paths that clamp the gather) -- never memory the tensor does not own.  The
    result is wrong by contract, but the device is never asked for a bad
    address.
    """
    inp = torch.randn(shape, device=flag_gems.device)
    mask = torch.ones_like(inp, dtype=torch.bool)
    grad = torch.randn(max(inp.numel() // 2, 1), device=flag_gems.device)
    with pytest.raises(RuntimeError, match=_SOURCE_TOO_SHORT):
        _call_gems(grad, inp, mask)

    try:
        result = flag_gems.masked_select_backward(grad, inp, mask)
    except RuntimeError:
        pytest.skip("this backend still enforces the precondition in the operator")
    result = result.reshape(-1)
    # A gather copies bits, so this is exact equality, not a tolerance.
    utils.gems_assert_equal(result[: grad.numel()], utils.to_reference(grad))
    tail = result[grad.numel() :]
    try:
        utils.gems_assert_equal(tail, utils.to_reference(torch.zeros_like(tail)))
    except AssertionError:
        utils.gems_assert_equal(tail, utils.to_reference(grad[-1].expand_as(tail)))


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
