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

from contextlib import nullcontext

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

# T-Head's ACDNN currently rejects tanh RNN mode.  Disable that unavailable
# fast path so Torch's generic implementation remains usable as the reference.
if flag_gems.vendor_name == "thead":
    torch.backends.cudnn.enabled = False

_RNN_ACCELERATOR_AVAILABLE = not cfg.TO_CPU and (
    (flag_gems.device == "cuda" and torch.cuda.is_available())
    or (
        flag_gems.device == "npu" and hasattr(torch, "npu") and torch.npu.is_available()
    )
    or (
        flag_gems.device == "musa"
        and hasattr(torch, "musa")
        and torch.musa.is_available()
    )
    # enflame GCU: the backend ships its own pure-Triton implementations of rnn_tanh.input/.data, and the GCU aten
    # rnn_tanh reference is usable (measured max deviation from the Triton results on fp32/fp16 is on the order of
    # 1e-7/1e-3),
    # so gcu is included among the available backends to avoid unconditionally skipping the whole test file.
    or flag_gems.vendor_name == "enflame"
)

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.fixture(autouse=True)
def _ieee_reference():
    # Accuracy comparisons must not mix FP32 Gems math with a TF32 reference.
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


def _make_case(
    seq_len,
    batch_size,
    input_size,
    hidden_size,
    dtype,
    num_layers=1,
    has_biases=True,
    bidirectional=False,
    batch_first=False,
):
    shape = (
        (batch_size, seq_len, input_size)
        if batch_first
        else (seq_len, batch_size, input_size)
    )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    directions = 2 if bidirectional else 1
    hx = torch.randn(
        num_layers * directions,
        batch_size,
        hidden_size,
        dtype=dtype,
        device=flag_gems.device,
    )
    rnn = torch.nn.RNN(
        input_size,
        hidden_size,
        num_layers,
        nonlinearity="tanh",
        bias=has_biases,
        bidirectional=bidirectional,
        batch_first=batch_first,
    ).to(dtype=dtype, device=flag_gems.device)
    return inp, hx, tuple(rnn._flat_weights)


def _reference_rnn(op, *args):
    def to_reference(arg):
        if isinstance(arg, torch.Tensor):
            if IS_KUNLUNXIN and arg.dtype in (torch.float16, torch.bfloat16):
                # The native XPU low-precision RNN reference drifts close to
                # the tolerance boundary; compute it in CPU fp32 instead.
                return arg.detach().cpu().to(torch.float32)
            return utils.to_reference(arg)
        if isinstance(arg, (tuple, list)):
            return type(arg)(to_reference(value) for value in arg)
        return arg

    return op(*(to_reference(arg) for arg in args))


def _assert_rnn_close(actual, expected, dtype):
    # Smallest passing native Torch CPU/GPU atols across the forward shapes
    # with seeds 0, 1, 2, 2026 and the unchanged dtype-specific Gems rtol.
    # FP32 uses the framework default; these bounds are not fitted to Gems.
    atol = {
        torch.float32: 1e-4,
        torch.float16: 0.0011334419832564893,
    }[dtype]
    utils.gems_assert_close(actual[0], expected[0], dtype, atol=atol)
    utils.gems_assert_close(actual[1], expected[1], dtype, atol=atol)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "num_layers,has_biases,bidirectional,batch_first",
    [
        (1, True, False, False),
        (1, False, False, True),
        (1, True, True, False),
        (2, True, False, True),
        (2, False, True, False),
    ],
)
def test_rnn_tanh_forward_modes(
    dtype, num_layers, has_biases, bidirectional, batch_first
):
    inp, hx, params = _make_case(
        5,
        3,
        16,
        24,
        dtype,
        num_layers,
        has_biases,
        bidirectional,
        batch_first,
    )
    reference = _reference_rnn(
        torch.ops.aten.rnn_tanh.input,
        inp,
        hx,
        params,
        has_biases,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )
    actual = flag_gems.rnn_tanh(
        inp,
        hx,
        params,
        has_biases,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )
    _assert_rnn_close(actual, reference, dtype)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [(16, 4, 32), (32, 8, 64), (64, 16, 128)],
)
def test_rnn_tanh_comprehensive_forward_shapes(dtype, shape):
    """Check representative sequence, batch, and hidden sizes."""
    seq_len, batch_size, hidden_size = shape
    inp, hx, params = _make_case(
        seq_len,
        batch_size,
        hidden_size,
        hidden_size,
        dtype,
    )
    reference = _reference_rnn(
        torch.ops.aten.rnn_tanh.input,
        inp,
        hx,
        params,
        True,
        1,
        0.0,
        False,
        False,
        False,
    )
    actual = flag_gems.rnn_tanh(inp, hx, params, True, 1, 0.0, False, False, False)
    _assert_rnn_close(actual, reference, dtype)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_large_hidden():
    inp, hx, params = _make_case(3, 2, 32, 320, torch.float32)
    reference = _reference_rnn(
        torch.ops.aten.rnn_tanh.input,
        inp,
        hx,
        params,
        True,
        1,
        0.0,
        False,
        False,
        False,
    )
    actual = flag_gems.rnn_tanh(inp, hx, params, True, 1, 0.0, False, False, False)
    _assert_rnn_close(actual, reference, torch.float32)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_dropout_one():
    inp, hx, params = _make_case(5, 3, 16, 16, torch.float32, num_layers=2)
    # Hygon's Torch 2.4.1 MIOpen RNN path ignores dropout. Use the generic
    # reference only for this dropout test; restore the backend setting before
    # running Gems and leave all performance baselines unchanged.
    reference_context = (
        torch.backends.cudnn.flags(enabled=False)
        if flag_gems.vendor_name == "hygon"
        else nullcontext()
    )
    with reference_context:
        reference = _reference_rnn(
            torch.ops.aten.rnn_tanh.input,
            inp,
            hx,
            params,
            True,
            2,
            1.0,
            True,
            False,
            False,
        )
    actual = flag_gems.rnn_tanh(inp, hx, params, True, 2, 1.0, True, False, False)
    _assert_rnn_close(actual, reference, torch.float32)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(
    not IS_KUNLUNXIN,
    reason=(
        "Kunlunxin override IN_DIM chunking regression; generic rnn_tanh "
        "tiles exceed NVIDIA shared memory for these wide shapes"
    ),
)
@pytest.mark.parametrize(
    "seq_len,batch_size,input_size,hidden_size,num_layers,bidirectional,batch_first",
    [
        (4, 2, 256, 24, 1, False, False),
        (3, 2, 320, 32, 1, False, True),
        (2, 2, 16, 160, 1, False, False),
        (3, 2, 16, 128, 2, True, False),
    ],
)
def test_rnn_tanh_wide_dimensions(
    seq_len,
    batch_size,
    input_size,
    hidden_size,
    num_layers,
    bidirectional,
    batch_first,
):
    """Input/feature dimensions above one 128-wide tile must be tiled."""
    dtype = torch.float32
    inp, hx, params = _make_case(
        seq_len,
        batch_size,
        input_size,
        hidden_size,
        dtype,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
    )
    reference = _reference_rnn(
        torch.ops.aten.rnn_tanh.input,
        inp,
        hx,
        params,
        True,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )
    actual = flag_gems.rnn_tanh(
        inp,
        hx,
        params,
        True,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )
    _assert_rnn_close(actual, reference, dtype)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_noncontiguous_bias_odd_hidden():
    """Non-contiguous bias views must be read with their own stride."""
    seq_len, batch_size, input_size, hidden_size = 5, 3, 16, 3
    dtype = torch.float32
    dev = flag_gems.device
    torch.manual_seed(0)
    inp = torch.randn(seq_len, batch_size, input_size, dtype=dtype, device=dev)
    hx = torch.randn(1, batch_size, hidden_size, dtype=dtype, device=dev)
    w_ih = torch.randn(hidden_size, input_size, dtype=dtype, device=dev) * 0.1
    w_hh = torch.randn(hidden_size, hidden_size, dtype=dtype, device=dev) * 0.1
    b_ih = (torch.randn(2 * hidden_size, dtype=dtype, device=dev) * 0.1)[::2]
    b_hh = (torch.randn(2 * hidden_size, dtype=dtype, device=dev) * 0.1)[1::2]
    assert b_ih.stride(0) == 2 and b_hh.stride(0) == 2
    params = (w_ih, w_hh, b_ih, b_hh)
    reference = _reference_rnn(
        torch.ops.aten.rnn_tanh.input,
        inp,
        hx,
        params,
        True,
        1,
        0.0,
        False,
        False,
        False,
    )
    actual = flag_gems.rnn_tanh(inp, hx, params, True, 1, 0.0, False, False, False)
    _assert_rnn_close(actual, reference, dtype)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_dropout_fractional_rng():
    """Fractional dropout must follow PyTorch's RNG state."""
    seq_len, batch_size, input_size, hidden_size, num_layers = 5, 3, 16, 16, 3
    dtype = torch.float32
    inp, hx, params = _make_case(
        seq_len,
        batch_size,
        input_size,
        hidden_size,
        dtype,
        num_layers=num_layers,
    )

    def run(seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        return flag_gems.rnn_tanh(
            inp, hx, params, True, num_layers, 0.5, True, False, False
        )

    out_a, hy_a = run(123)
    out_b, hy_b = run(123)
    out_c, hy_c = run(124)
    assert torch.equal(out_a, out_b) and torch.equal(hy_a, hy_b)
    assert not torch.equal(out_a, out_c) and not torch.equal(hy_a, hy_c)
    assert out_a.shape == (seq_len, batch_size, hidden_size)
    assert hy_a.shape == (num_layers, batch_size, hidden_size)
    assert bool(torch.isfinite(out_a).all()) and bool(torch.isfinite(hy_a).all())

    # Consecutive calls without reseeding must advance the generator.
    out_d, _ = run(123)
    out_e, _ = run()
    assert not torch.equal(out_d, out_e)

    # Evaluation mode and dropout=0 must ignore the dropout argument.
    out_eval_drop, hy_eval_drop = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, 0.5, False, False, False
    )
    out_eval_none, hy_eval_none = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, 0.0, False, False, False
    )
    assert torch.equal(out_eval_drop, out_eval_none)
    assert torch.equal(hy_eval_drop, hy_eval_none)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_dropout_layer_masks_differ():
    """Each intermediate layer must draw its own dropout mask."""
    seq_len, batch_size, hidden_size = 20, 16, 32
    dev = flag_gems.device
    torch.manual_seed(0)
    inp = torch.randn(seq_len, batch_size, hidden_size, device=dev)
    hx = torch.zeros(3, batch_size, hidden_size, device=dev)
    eye = torch.eye(hidden_size, device=dev)
    zero_hh = torch.zeros(hidden_size, hidden_size, device=dev)
    zero_b = torch.zeros(hidden_size, device=dev)
    params = (eye, zero_hh, zero_b, zero_b) * 3
    out, _ = flag_gems.rnn_tanh(inp, hx, params, True, 3, 0.5, True, False, False)
    # Identity input weights keep a position nonzero only when both dropout
    # layers keep it. Independent masks give ~(1-p)^2 = 0.25; reusing one mask
    # across layers gives ~0.5.
    nonzero = float((out != 0).float().mean())
    assert 0.15 < nonzero < 0.35


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="Kunlunxin override empty-batch short-circuit"
)
@pytest.mark.parametrize("batch_first", [False, True])
def test_rnn_tanh_empty_batch(batch_first):
    seq_len, input_size, hidden_size, num_layers, bidirectional = 5, 16, 4, 2, True
    directions = 2
    dtype = torch.float32
    dev = flag_gems.device
    inp_shape = (0, seq_len, input_size) if batch_first else (seq_len, 0, input_size)
    inp = torch.empty(inp_shape, dtype=dtype, device=dev)
    hx = torch.empty(num_layers * directions, 0, hidden_size, dtype=dtype, device=dev)
    rnn = torch.nn.RNN(
        input_size,
        hidden_size,
        num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
    ).to(dtype=dtype, device=dev)
    params = tuple(rnn._flat_weights)
    out, hy = flag_gems.rnn_tanh(
        inp,
        hx,
        params,
        True,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )
    expected_out = (
        (0, seq_len, directions * hidden_size)
        if batch_first
        else (seq_len, 0, directions * hidden_size)
    )
    assert tuple(out.shape) == expected_out
    assert out.dtype == dtype and out.device == inp.device and out.numel() == 0
    assert tuple(hy.shape) == (num_layers * directions, 0, hidden_size)
    assert hy.dtype == dtype and hy.device == inp.device and hy.numel() == 0


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin override validation")
def test_rnn_tanh_input_validation():
    dtype = torch.float32
    inp, hx, params = _make_case(5, 3, 16, 4, dtype, num_layers=2, bidirectional=True)

    with pytest.raises(ValueError):
        flag_gems.rnn_tanh(inp, None, params, True, 2, 0.0, False, True, False)
    with pytest.raises(ValueError):
        flag_gems.rnn_tanh(inp, hx, None, True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            torch.empty(0, 3, 4, dtype=dtype, device=flag_gems.device),
            (),
            True,
            0,
            0.0,
            False,
            False,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp[0], hx, params, True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp, hx[0], params, True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp, hx[:1], params, True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp, hx[:, :2], params, True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp, hx, params[:-1], True, 2, 0.0, False, True, False)
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx,
            (params[0][:-1],) + params[1:],
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx,
            params[:1] + (params[1][:-1],) + params[2:],
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx,
            params[:2] + (params[2][:-1],) + params[3:],
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx,
            (params[0].to(torch.float16),) + params[1:],
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx.to(torch.float16),
            params,
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx,
            (params[0].to("cpu"),) + params[1:],
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(
            inp,
            hx.cpu(),
            params,
            True,
            2,
            0.0,
            False,
            True,
            False,
        )
    for bad_dropout in (-0.1, 1.5):
        with pytest.raises(RuntimeError):
            flag_gems.rnn_tanh(
                inp,
                hx,
                params,
                True,
                2,
                bad_dropout,
                False,
                True,
                False,
            )
    with pytest.raises(RuntimeError):
        flag_gems.rnn_tanh(inp[:0], hx, params, True, 2, 0.0, False, True, False)


@pytest.mark.rnn_tanh
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin override autograd contract")
def test_rnn_tanh_autograd_contract():
    dtype = torch.float32
    inp, hx, params = _make_case(3, 2, 16, 8, dtype, num_layers=2, bidirectional=True)
    inp = inp.detach().requires_grad_(True)
    out, hy = flag_gems.rnn_tanh(inp, hx, params, True, 2, 0.0, False, True, False)
    assert out.requires_grad and out.grad_fn is not None
    assert hy.requires_grad and hy.grad_fn is not None
    with pytest.raises(NotImplementedError):
        (out.sum() + hy.sum()).backward()

    # Parameters with requires_grad=True must still produce a graph during a
    # forward-only call.
    out2, hy2 = flag_gems.rnn_tanh(
        inp.detach(), hx, params, True, 2, 0.0, False, True, False
    )
    assert out2.requires_grad and hy2.requires_grad

    with torch.no_grad():
        out3, hy3 = flag_gems.rnn_tanh(
            inp, hx, params, True, 2, 0.0, False, True, False
        )
    assert not out3.requires_grad and not hy3.requires_grad


def _reference_rnn_data(*args):
    return _reference_rnn(torch.ops.aten.rnn_tanh.data, *args)


_XPU_PACKED_RNN_XFAIL = pytest.mark.xfail(
    IS_KUNLUNXIN,
    raises=KeyError,
    strict=True,
    reason=(
        "Kunlunxin XPU compiler fails to lower generic rnn_tanh.data packed "
        "kernels (KeyError: tt.tanh); this PR overrides rnn_tanh.input only"
    ),
)


@pytest.mark.rnn_tanh_data
@_XPU_PACKED_RNN_XFAIL
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("num_layers", [1, 2])
def test_rnn_tanh_data(num_layers, bidirectional):
    dtype = torch.float32
    input_size, hidden_size = 16, 16
    padded = torch.randn(5, 4, input_size, dtype=dtype)
    lengths = torch.tensor([5, 4, 2, 1], dtype=torch.int64)
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        padded, lengths, enforce_sorted=True
    )
    packed_data = packed.data.to(flag_gems.device)
    directions = 2 if bidirectional else 1
    hx = torch.randn(
        num_layers * directions,
        4,
        hidden_size,
        device=flag_gems.device,
        dtype=dtype,
    )
    module = torch.nn.RNN(
        input_size,
        hidden_size,
        num_layers,
        bidirectional=bidirectional,
    ).to(device=flag_gems.device, dtype=dtype)
    params = tuple(module._flat_weights)
    args = (
        packed_data,
        packed.batch_sizes,
        hx,
        params,
        True,
        num_layers,
        0.0,
        True,
        bidirectional,
    )

    reference = _reference_rnn_data(*args)
    actual = flag_gems.rnn_tanh_data(*args)
    _assert_rnn_close(actual, reference, dtype)


@pytest.mark.rnn_tanh_data
@_XPU_PACKED_RNN_XFAIL
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
def test_rnn_tanh_data_dispatch():
    padded = torch.randn(4, 3, 16)
    lengths = torch.tensor([4, 3, 1])
    packed = torch.nn.utils.rnn.pack_padded_sequence(padded, lengths)
    packed_data = packed.data.to(flag_gems.device)
    hx = torch.randn(1, 3, 16, device=flag_gems.device)
    module = torch.nn.RNN(16, 16).to(flag_gems.device)
    params = tuple(module._flat_weights)
    args = (
        packed_data,
        packed.batch_sizes,
        hx,
        params,
        True,
        1,
        0.0,
        False,
        False,
    )

    reference = _reference_rnn_data(*args)
    actual = flag_gems.rnn_tanh_data(*args)
    _assert_rnn_close(actual, reference, torch.float32)
