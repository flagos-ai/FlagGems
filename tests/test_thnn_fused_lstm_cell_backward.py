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

DTYPES = utils.ALL_FLOAT_DTYPES
SHAPES = [(1, 4), (2, 17), (8, 64), (33, 129), (513, 129)]
if cfg.QUICK_MODE:
    SHAPES = [(2, 17)]

GRAD_MODES = [(True, True), (True, False), (False, True), (False, False)]


def _skip_unsupported_reference(dtype):
    # The reference leg builds its inputs with the native fused LSTM-cell
    # forward, which on Ascend accepts only float and half; bfloat16 inputs
    # cannot be constructed there.
    if flag_gems.vendor_name == "ascend" and dtype == torch.bfloat16:
        pytest.skip(
            "reference leg unavailable: Ascend native fused LSTM cell supports "
            "only float and half"
        )


def _skip_unsupported_optional_grads(has_grad_hy, has_grad_cy):
    # Ascend's native aclnnThnnFusedLstmCellBackward requires a non-null
    # gradCOptional tensor (it fails with EZ1001 when grad_cy is None), so the
    # native backward reference cannot serve cases with a missing gradient.
    if flag_gems.vendor_name == "ascend" and not (has_grad_hy and has_grad_cy):
        pytest.skip(
            "reference leg unavailable: Ascend native aclnnThnnFusedLstmCellBackward "
            "requires non-null gradCOptional"
        )


def _skip_unsupported_reshaped_workspace():
    # Ascend's native aclnnThnnFusedLstmCellBackward validates the workspace
    # storage shape against (batch, 4 * hidden) and rejects reshaped
    # workspaces with EZ1001 "Input tensor storage dim 0 mismatch".
    if flag_gems.vendor_name == "ascend":
        pytest.skip(
            "reference leg unavailable: Ascend native aclnnThnnFusedLstmCellBackward "
            "requires the original (batch, 4 * hidden) workspace storage shape"
        )


def _skip_unsupported_empty_shape(shape):
    # Ascend's native aclnnThnnFusedLstmCellBackward rejects empty inputs:
    # CANN 9.1.1 host CheckShapeValid requires batch > 0 and hidden > 0 and
    # fails with error 161002 when either dimension is zero.
    if flag_gems.vendor_name == "ascend" and (shape[0] == 0 or shape[1] == 0):
        pytest.skip(
            "reference leg unavailable: Ascend native aclnnThnnFusedLstmCellBackward "
            "does not support empty shapes (batch == 0 or hidden == 0)"
        )


@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize(
    "dtype",
    [
        torch.int32,
        torch.int64,
        torch.complex64,
        pytest.param(torch.complex128, marks=_SKIP_FP64),
    ],
)
def test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype(dtype):
    if flag_gems.vendor_name == "kunlunxin":
        if dtype == torch.complex128:
            pytest.skip("Kunlunxin target storage converts complex128 to complex64")
        if not cfg.TO_CPU:
            pytest.skip(
                "Kunlunxin native fused LSTM backward accepts integers and raises "
                "ValueError for complex inputs instead of the expected RuntimeError"
            )
    state = torch.zeros((2, 3), dtype=dtype, device=flag_gems.device)
    workspace = torch.zeros((2, 12), dtype=dtype, device=flag_gems.device)
    args = (state, state, state, state, workspace, True)
    with torch.no_grad():
        with pytest.raises(RuntimeError):
            utils.ref_thnn_fused_lstm_cell_backward(*args)
        with pytest.raises(RuntimeError, match="only supports"):
            flag_gems._thnn_fused_lstm_cell_backward(*args)


def _make_args(
    batch_size,
    hidden_size,
    dtype,
    *,
    has_grad_hy=True,
    has_grad_cy=True,
    has_bias=True,
    noncontiguous=False,
):
    device = flag_gems.device
    input_gates = torch.randn(batch_size, 4 * hidden_size, dtype=dtype, device=device)
    hidden_gates = torch.randn_like(input_gates)
    cx = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    bias = (
        torch.randn(4 * hidden_size, dtype=dtype, device=device) if has_bias else None
    )
    with torch.no_grad():
        hy, cy, workspace = torch.ops.aten._thnn_fused_lstm_cell(
            input_gates, hidden_gates, cx, bias, bias
        )
    grad_hy = torch.randn_like(hy) if has_grad_hy else None
    grad_cy = torch.randn_like(cy) if has_grad_cy else None

    if noncontiguous:

        def make_noncontiguous(tensor):
            return None if tensor is None else tensor.T.contiguous().T

        grad_hy = make_noncontiguous(grad_hy)
        grad_cy = make_noncontiguous(grad_cy)
        cx = make_noncontiguous(cx)
        cy = make_noncontiguous(cy)
        workspace = make_noncontiguous(workspace)

    return grad_hy, grad_cy, cx, cy, workspace, has_bias


def _assert_outputs(result, reference, dtype, batch_size):
    assert len(result) == len(reference) == 5
    assert result[0] is result[1]
    assert result[3] is result[4]
    atol = {
        torch.float16: 1e-3,
        torch.bfloat16: 5e-3,
        torch.float32: 1e-5,
        torch.float64: 1e-10,
    }[dtype]
    for actual, expected in zip(result, reference):
        if expected is None:
            assert actual is None
            continue
        assert actual is not None
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.is_contiguous()
        utils.gems_assert_close(
            actual,
            expected,
            dtype,
            equal_nan=True,
            reduce_dim=max(batch_size, 1),
            atol=atol,
        )


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("has_bias", [False, True])
def test_thnn_fused_lstm_cell_backward(dtype, shape, has_bias):
    _skip_unsupported_reference(dtype)
    args = _make_args(*shape, dtype, has_bias=has_bias)
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, dtype, shape[0])


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("has_grad_hy,has_grad_cy", GRAD_MODES)
def test_thnn_fused_lstm_cell_backward_optional_grads(dtype, has_grad_hy, has_grad_cy):
    _skip_unsupported_reference(dtype)
    _skip_unsupported_optional_grads(has_grad_hy, has_grad_cy)
    args = _make_args(
        5,
        19,
        dtype,
        has_grad_hy=has_grad_hy,
        has_grad_cy=has_grad_cy,
    )
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, dtype, 5)


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("dtype", DTYPES)
def test_thnn_fused_lstm_cell_backward_noncontiguous(dtype):
    _skip_unsupported_reference(dtype)
    args = _make_args(5, 19, dtype, noncontiguous=True)
    assert all(
        not value.is_contiguous()
        for value in args[:-1]
        if isinstance(value, torch.Tensor)
    )
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, dtype, 5)


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("has_bias", [False, True])
def test_thnn_fused_lstm_cell_backward_end_to_end(dtype, has_bias):
    _skip_unsupported_reference(dtype)
    batch_size, hidden_size = 5, 19
    input_gates = torch.randn(
        batch_size,
        4 * hidden_size,
        dtype=dtype,
        device=flag_gems.device,
    )
    hidden_gates = torch.randn_like(input_gates)
    cx = torch.randn(batch_size, hidden_size, dtype=dtype, device=flag_gems.device)
    bias = (
        torch.randn(4 * hidden_size, dtype=dtype, device=flag_gems.device)
        if has_bias
        else None
    )

    with torch.no_grad():
        ref_hy, ref_cy = utils.ref_thnn_fused_lstm_cell(
            input_gates, hidden_gates, cx, bias, bias
        )
        hy, cy, workspace = flag_gems._thnn_fused_lstm_cell(
            input_gates, hidden_gates, cx, bias, bias
        )
        grad_hy = torch.randn_like(hy)
        grad_cy = torch.randn_like(cy)
        reference = utils.ref_thnn_fused_lstm_cell_backward(
            grad_hy, grad_cy, cx, cy, workspace, has_bias
        )
        result = flag_gems._thnn_fused_lstm_cell_backward(
            grad_hy, grad_cy, cx, cy, workspace, has_bias
        )

    utils.gems_assert_close(hy, ref_hy, dtype, reduce_dim=batch_size)
    utils.gems_assert_close(cy, ref_cy, dtype, reduce_dim=batch_size)
    _assert_outputs(result, reference, dtype, batch_size)


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("workspace_shape", [(1, 80), (10, 8), (20, 4)])
def test_thnn_fused_lstm_cell_backward_reshaped_workspace(workspace_shape):
    _skip_unsupported_reshaped_workspace()
    args = list(_make_args(5, 4, torch.float32))
    args[4] = args[4].reshape(workspace_shape)
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)

    assert result[0].shape == workspace_shape
    assert result[1].shape == workspace_shape
    _assert_outputs(result, reference, torch.float32, 5)


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(64, 256), (48, 1368)])
def test_thnn_fused_lstm_cell_backward_large_bias_shape(dtype, shape):
    # Exercises the large-shape bias reduction path (rows >= 32, wide gate
    # column with a row count divisible by the tile), including a non-power-of-
    # two gate width.  The existing SHAPES list only reaches the small-shape
    # column path.
    _skip_unsupported_reference(dtype)
    args = _make_args(*shape, dtype, has_bias=True)
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, dtype, shape[0])


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
@pytest.mark.parametrize("shape", [(0, 8), (2, 0)])
def test_thnn_fused_lstm_cell_backward_empty(shape):
    _skip_unsupported_empty_shape(shape)
    args = _make_args(*shape, torch.float32)
    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, torch.float32, shape[0])


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame: no aten reference for fused LSTM backward",
)
@pytest.mark.thnn_fused_lstm_cell_backward
def test_thnn_fused_lstm_cell_backward_special_values():
    device = flag_gems.device
    grad_hy = torch.tensor([[float("inf"), -float("inf"), 0.0, -0.0]], device=device)
    grad_cy = torch.tensor([[1.0, -1.0, float("nan"), 0.0]], device=device)
    cx = torch.tensor([[float("inf"), -float("inf"), 0.0, -0.0]], device=device)
    cy = torch.tensor([[1.0, -1.0, float("nan"), 0.0]], device=device)
    workspace = torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            0.25,
            0.75,
            0.0,
            1.0,
            -1.0,
        ],
        device=device,
    ).reshape(1, 16)
    args = grad_hy, grad_cy, cx, cy, workspace, True

    with torch.no_grad():
        reference = utils.ref_thnn_fused_lstm_cell_backward(*args)
        result = flag_gems._thnn_fused_lstm_cell_backward(*args)
    _assert_outputs(result, reference, torch.float32, 1)

    for actual, expected in zip(result, reference):
        valid = ~torch.isnan(expected)
        utils.gems_assert_equal(
            torch.signbit(actual)[valid], torch.signbit(expected)[valid]
        )


@pytest.mark.skipif(cfg.TO_CPU, reason="native fused LSTM cell is CUDA-only")
@pytest.mark.thnn_fused_lstm_cell_backward
def test_thnn_fused_lstm_cell_backward_requires_no_grad():
    args = _make_args(2, 4, torch.float32)
    with pytest.raises(RuntimeError, match="grad mode disabled"):
        flag_gems._thnn_fused_lstm_cell_backward(*args)
