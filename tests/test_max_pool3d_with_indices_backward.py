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
from .accuracy_utils import FLOAT_DTYPES, gems_assert_close, to_reference

MAXPOOL3D_BACKWARD_CONFIGS = [
    # (shape, kernel_size, stride, padding, dilation, ceil_mode)
    # Classic 3x3x3 kernel, stride 2, padding 1
    ((4, 3, 16, 16, 16), 3, 2, 1, 1, False),
    # Non-cubic kernel and stride
    ((8, 16, 12, 14, 14), (2, 3, 3), (1, 2, 2), (0, 1, 1), 1, False),
    # ceil_mode
    ((2, 4, 15, 15, 15), 3, 2, 1, 1, True),
    # dilation
    ((1, 1, 9, 9, 9), 2, 1, 0, 2, False),
    # Typical 3D CNN shape
    ((1, 64, 8, 28, 28), 3, 2, 1, 1, False),
    # No padding
    ((2, 8, 8, 16, 16), 2, 2, 0, 1, False),
    # Non-symmetric padding
    ((2, 8, 10, 16, 20), 2, 2, (0, 1, 0), 1, False),
    # Small input
    ((1, 1, 5, 5, 5), 2, 1, 0, 1, False),
    # Large batch
    ((8, 16, 8, 8, 8), 3, 1, 1, 1, False),
]


@pytest.fixture(autouse=True)
def _cpu_reference_on_kunlunxin(monkeypatch):
    """Compute the reference on CPU on Kunlunxin.

    CI runs this file without ``--ref cpu``. torch_xmlir's on-device eager
    ``max_pool3d_with_indices`` (used here for the reference forward and its
    autograd backward) returns all-zero indices and raises NOT IMPLEMENTED
    for some configurations, so it cannot serve as the device reference.
    Flip the shared ``--ref cpu`` switch for the duration of each test, so
    the oracle is computed on CPU like that mode does.
    """
    if flag_gems.vendor_name == "kunlunxin":
        monkeypatch.setattr(utils, "TO_CPU", True)


@pytest.mark.max_pool3d_with_indices_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL3D_BACKWARD_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_max_pool3d_with_indices_backward(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype, monkeypatch
):
    if flag_gems.vendor_name == "ascend" and dilation != 1:
        # Ascend native forward supports unit dilation only.
        monkeypatch.setattr(utils, "TO_CPU", True)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = to_reference(inp, upcast=True)

    # Forward pass to get indices (reference)
    ref_out = torch.nn.functional.max_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    # Keep the candidate forward and its INT64 indices in the test.
    res_out, res_indices = flag_gems.max_pool3d_with_indices(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )
    assert res_out.device == inp.device and res_out.dtype == inp.dtype
    assert res_indices.device == inp.device
    assert res_indices.dtype == torch.int64
    assert res_out.shape == res_indices.shape

    # Generate gradient
    out_grad = torch.randn_like(res_out, device=flag_gems.device)
    ref_grad = to_reference(out_grad, upcast=True)

    # Reference backward via autograd
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)

    # Gems backward via direct call
    expected = (inp.device, inp.dtype, inp.shape)
    res_in_grad = flag_gems.max_pool3d_with_indices_backward(
        out_grad,
        inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        res_indices,
    )

    assert isinstance(res_in_grad, torch.Tensor)
    assert (res_in_grad.device, res_in_grad.dtype, res_in_grad.shape) == expected

    # max_pool3d backward is scatter-based (each output grad maps to exactly
    # one input position), so no significant accumulation tolerance needed.
    gems_assert_close(res_in_grad, ref_in_grad, dtype)


CHANNELS_LAST_3D_CONFIGS = [
    # (shape, kernel_size, stride, padding, dilation, ceil_mode)
    ((4, 3, 16, 16, 16), 3, 2, 1, 1, False),
    ((2, 8, 8, 16, 16), 2, 2, 0, 1, False),
    ((2, 4, 15, 15, 15), 3, 2, 1, 1, True),
]


def _as_channels_last_3d(tensor):
    if flag_gems.vendor_name == "ascend":
        return tensor.permute(0, 2, 3, 4, 1).contiguous().permute(0, 4, 1, 2, 3)
    return tensor.to(memory_format=torch.channels_last_3d)


# The backward kernel addresses grad_output/grad_input storage linearly under
# an NCDHW-contiguous assumption. A channels_last_3d input makes zeros_like
# allocate the gradient in NDHWC order, so the scatter would land at wrong
# addresses. These tests pin the wrapper's layout handling: values and
# gradients must match ATen even though the input is in channels_last_3d
# memory format.
@pytest.mark.max_pool3d_with_indices_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    CHANNELS_LAST_3D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_max_pool3d_with_indices_backward_channels_last_3d(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype, monkeypatch
):
    if flag_gems.vendor_name == "ascend":
        monkeypatch.setattr(utils, "TO_CPU", True)
    inp = _as_channels_last_3d(
        torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    )
    assert inp.is_contiguous(memory_format=torch.channels_last_3d)
    inp.requires_grad_(True)
    ref_inp = to_reference(inp, upcast=True).contiguous()

    res_out, res_indices = flag_gems.max_pool3d_with_indices(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    ref_out = torch.nn.functional.max_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    out_grad = torch.randn_like(res_out)
    ref_grad = to_reference(out_grad, upcast=True)

    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)

    res_in_grad = flag_gems.max_pool3d_with_indices_backward(
        out_grad,
        inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        res_indices,
    )

    gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.max_pool3d_with_indices_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "layout",
    ("unbatched", "strided", "strided_grad", "strided_index", "channels_last", "empty"),
)
def test_accuracy_max_pool3d_with_indices_backward_ascend_dispatch(dtype, layout):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Tests the Ascend backend override and its supported input layouts")

    shape = (2, 5, 7, 9) if layout == "unbatched" else (2, 3, 5, 7, 9)
    if layout == "empty":
        shape = (0, *shape[1:])
    x_cpu = torch.randn(shape, dtype=dtype).double()
    kernel, stride, padding, dilation = [2], [], [1], [2]
    values, index_cpu = torch.ops.aten.max_pool3d_with_indices(
        x_cpu, kernel, stride, padding, dilation, True
    )
    grad_cpu = torch.randn(values.shape, dtype=dtype).double()
    if layout == "unbatched":
        # ATen scatters according to the supplied spatial index, including when a
        # direct caller routes multiple gradients to the same voxel.
        index_cpu.zero_()

    native = torch.ops.aten.max_pool3d_with_indices_backward.default
    ref = native(grad_cpu, x_cpu, kernel, stride, padding, dilation, True, index_cpu)
    x = x_cpu.to(device=flag_gems.device, dtype=dtype)
    grad = grad_cpu.to(device=flag_gems.device, dtype=dtype)
    index = index_cpu.to(device=flag_gems.device)
    if layout == "channels_last":
        x = _as_channels_last_3d(x)
        index = _as_channels_last_3d(index)
    if layout in ("strided", "strided_grad"):
        grad = grad.transpose(-2, -1).contiguous().transpose(-2, -1)
        assert not grad.is_contiguous()
    if layout in ("strided", "strided_index"):
        index = index.transpose(-3, -1).contiguous().transpose(-3, -1)
        assert not index.is_contiguous()

    assert "_ascend" in flag_gems.max_pool3d_with_indices_backward.__module__.split(".")
    result = flag_gems.max_pool3d_with_indices_backward(
        grad, x, kernel, stride, padding, dilation, True, index
    )
    assert (result.shape, result.device, result.dtype) == (x.shape, x.device, dtype)
    if result.numel():
        for tensor in (x, grad, index):
            assert result.data_ptr() != tensor.data_ptr()
    gems_assert_close(result, ref.to(dtype), dtype)
    if layout == "channels_last":
        assert result.is_contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.max_pool3d_with_indices_backward
def test_accuracy_max_pool3d_with_indices_backward_ascend_autograd(caplog):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Tests the Ascend backend override in max_pool3d autograd")

    x_cpu = torch.randn((2, 3, 4, 4, 4), dtype=torch.float32).double()
    x_cpu.requires_grad_(True)
    y_cpu = torch.nn.functional.max_pool3d(x_cpu, 2, 2)
    grad = torch.randn(y_cpu.shape, dtype=torch.float32)
    (expected,) = torch.autograd.grad(y_cpu, x_cpu, grad.double())
    x = x_cpu.detach().to(device=flag_gems.device, dtype=torch.float32).requires_grad_()
    y = flag_gems.max_pool3d(x, 2, 2)
    with caplog.at_level(
        "DEBUG",
        logger=utils.gems_log_logger(flag_gems.max_pool3d_with_indices_backward),
    ):
        (actual,) = torch.autograd.grad(y, x, grad.to(y.device))
    assert "GEMS_ASCEND MAX_POOL3D_WITH_INDICES_BACKWARD" in caplog.text
    gems_assert_close(actual, expected.float(), torch.float32)


@pytest.mark.max_pool3d_with_indices_backward
@pytest.mark.parametrize(
    "shape, kernel, stride, padding, repeat",
    [
        ((17, 17, 2, 3, 3), [2], [], [0], False),
        ((3, 7, 4, 4, 17), [2], [], [0], False),
        ((3, 7, 4, 4, 17), [2], [], [0], True),
        ((3, 7, 3, 5, 65), [3], [2], [1], True),
    ],
)
def test_accuracy_max_pool3d_with_indices_backward_ascend_tails(
    shape, kernel, stride, padding, repeat
):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Exercises the Ascend plane and row kernels")

    dtype = torch.float16
    x = torch.randn(shape, dtype=dtype).double()
    args = (kernel, stride, padding, [1], False)
    values, index = torch.ops.aten.max_pool3d_with_indices(x, *args)
    grad = torch.randn(values.shape, dtype=dtype).double()
    if repeat:
        # A legal plane index can point outside the source window.
        index[-1, -1].fill_(1)
    expected = torch.ops.aten.max_pool3d_with_indices_backward(grad, x, *args, index)
    x = x.to(device=flag_gems.device, dtype=dtype)
    grad = grad.to(device=flag_gems.device, dtype=dtype)
    index = index.to(device=flag_gems.device, dtype=torch.int32)
    inputs = (grad, x, index)
    saved = [t.cpu().clone() for t in inputs]
    result = flag_gems.max_pool3d_with_indices_backward(grad, x, *args, index)
    assert (result.shape, result.device, result.dtype) == (x.shape, x.device, dtype)
    for tensor, original in zip(inputs, saved):
        assert tensor.data_ptr() != result.data_ptr()
        utils.gems_assert_equal(tensor, original)
    gems_assert_close(result, expected.to(dtype), dtype)
