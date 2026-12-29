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

_RNN_KUNLUNXIN_AVAILABLE = (
    flag_gems.vendor_name == "kunlunxin"
    and flag_gems.device == "cuda"
    and torch.cuda.is_available()
)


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
            return utils.to_reference(arg)
        if isinstance(arg, (tuple, list)):
            return type(arg)(to_reference(value) for value in arg)
        return arg

    return op(*(to_reference(arg) for arg in args))


def _assert_rnn_close(actual, expected, dtype, atol=None):
    # Smallest passing native Torch CPU/GPU atols across the forward shapes
    # with seeds 0, 1, 2, 2026 and the unchanged dtype-specific Gems rtol.
    # FP32 uses the framework default; these bounds are not fitted to Gems.
    if atol is None:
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


# --------------------------------------------------------------------------- #
# Kunlunxin projection K-chunk / padded-input coverage
# --------------------------------------------------------------------------- #
_KUNLUNXIN_ONLY = pytest.mark.skipif(
    not _RNN_KUNLUNXIN_AVAILABLE,
    reason="Kunlunxin rnn_tanh projection K-chunk coverage",
)
_KUNLUNXIN_ATOL = {
    torch.float32: 1e-4,
    # Wide reductions make the CPU fp16 reference round differently from the
    # native device path even though the two numerics agree there bit-for-bit.
    torch.float16: 3e-3,
    # bfloat16 accumulation error across a chunked reduction.
    torch.bfloat16: 2e-2,
}


def _check_kunlunxin_rnn(
    inp,
    hx,
    params,
    dtype,
    num_layers=1,
    has_biases=True,
    bidirectional=False,
    batch_first=False,
):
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
    _assert_rnn_close(actual, reference, dtype, atol=_KUNLUNXIN_ATOL[dtype])


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "seq_len,batch_size,input_size,hidden_size",
    [
        (3, 2, 200, 32),
        (3, 2, 256, 32),
        (3, 2, 512, 32),
        (2, 3, 512, 256),
    ],
)
def test_rnn_tanh_projection_k_chunks(
    dtype, seq_len, batch_size, input_size, hidden_size
):
    inp, hx, params = _make_case(seq_len, batch_size, input_size, hidden_size, dtype)
    _check_kunlunxin_rnn(inp, hx, params, dtype)


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize(
    "seq_len,batch_size,input_size,hidden_size,has_biases,bidirectional",
    [
        (2, 4, 1, 16, True, False),
        (2, 4, 128, 16, False, False),
        (4, 1, 129, 24, True, False),
        (3, 3, 200, 130, True, True),
    ],
)
def test_rnn_tanh_projection_edges(
    seq_len, batch_size, input_size, hidden_size, has_biases, bidirectional
):
    inp, hx, params = _make_case(
        seq_len,
        batch_size,
        input_size,
        hidden_size,
        torch.float32,
        has_biases=has_biases,
        bidirectional=bidirectional,
    )
    _check_kunlunxin_rnn(
        inp,
        hx,
        params,
        torch.float32,
        has_biases=has_biases,
        bidirectional=bidirectional,
    )


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rnn_tanh_chunked_multilayer(dtype):
    # Layer two has input_size = 2 * hidden_size = 200 as well, so both layers
    # take the padded chunked-projection path.
    inp, hx, params = _make_case(
        4,
        2,
        200,
        100,
        dtype,
        num_layers=2,
        has_biases=True,
        bidirectional=True,
        batch_first=True,
    )
    _check_kunlunxin_rnn(
        inp,
        hx,
        params,
        dtype,
        num_layers=2,
        has_biases=True,
        bidirectional=True,
        batch_first=True,
    )


def _make_strided_case(seq_len, batch_size, input_size, hidden_size, layout):
    dtype = torch.float32
    if layout == "feature_stride":
        base = torch.randn(
            seq_len,
            batch_size,
            2 * input_size,
            dtype=dtype,
            device=flag_gems.device,
        )
        inp = base[:, :, ::2]
    else:
        base = torch.randn(
            batch_size,
            seq_len,
            input_size,
            dtype=dtype,
            device=flag_gems.device,
        )
        inp = base.transpose(0, 1)
    assert not inp.is_contiguous()
    hx = torch.randn(1, batch_size, hidden_size, dtype=dtype, device=flag_gems.device)
    rnn = torch.nn.RNN(input_size, hidden_size, nonlinearity="tanh").to(
        dtype=dtype, device=flag_gems.device
    )
    return inp, hx, tuple(rnn._flat_weights)


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("layout", ["feature_stride", "transposed"])
@pytest.mark.parametrize("input_size", [200, 256])
def test_rnn_tanh_noncontiguous_input(layout, input_size):
    inp, hx, params = _make_strided_case(3, 2, input_size, 32, layout)
    _check_kunlunxin_rnn(inp, hx, params, torch.float32)


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("input_size", [200, 256])
def test_rnn_tanh_noncontiguous_bias(input_size):
    dtype = torch.float32
    hidden_size = 32
    inp, hx, params = _make_case(3, 2, input_size, hidden_size, dtype)
    w_ih, w_hh, _, _ = params
    b_ih_base = torch.randn(2 * hidden_size, dtype=dtype, device=flag_gems.device)
    b_hh_base = torch.randn(2 * hidden_size, dtype=dtype, device=flag_gems.device)
    params = (w_ih, w_hh, b_ih_base[::2], b_hh_base[::2])
    assert not params[2].is_contiguous() and not params[3].is_contiguous()
    _check_kunlunxin_rnn(inp, hx, params, dtype)


@pytest.mark.rnn_tanh
@_KUNLUNXIN_ONLY
def test_rnn_tanh_kunlunxin_dropout_kernel():
    """Exercise _dropout_kernel across layers and check its RNG and scale."""
    dtype = torch.float32
    dropout_p = 0.5
    num_layers = 3
    batch_size = 8192
    dev = flag_gems.device

    def zeros(*shape):
        return torch.zeros(shape, dtype=dtype, device=dev)

    # Layer 0 ignores the input and emits c = tanh(0.2).  Each subsequent
    # layer is linear with weight 1, so dropout scales its input by
    # 1 / (1 - p) before the tanh.  The final lane is nonzero only when both
    # layer masks keep it, and its value pins down the inverted-dropout scale.
    c_bias = 0.2
    inp = zeros(1, batch_size, 1)
    hx = zeros(num_layers, batch_size, 1)
    params = (
        zeros(1, 1),  # layer 0 w_ih
        zeros(1, 1),  # layer 0 w_hh
        torch.full((1,), c_bias, dtype=dtype, device=dev),
        zeros(1),  # layer 0 b_hh
        torch.ones((1, 1), dtype=dtype, device=dev),
        zeros(1, 1),
        zeros(1),
        zeros(1),
        torch.ones((1, 1), dtype=dtype, device=dev),
        zeros(1, 1),
        zeros(1),
        zeros(1),
    )

    torch.manual_seed(2026)
    out, _ = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, dropout_p, True, False, False
    )
    flat = out.reshape(-1)
    assert torch.isfinite(flat).all()
    kept = flat != 0
    n = flat.numel()
    expected_frac = (1.0 - dropout_p) ** (num_layers - 1)
    sigma = (expected_frac * (1.0 - expected_frac) / n) ** 0.5
    assert abs(kept.float().mean().item() - expected_frac) < 6.0 * sigma

    c = torch.tanh(torch.tensor(c_bias, dtype=dtype, device=dev))
    expected_val = torch.tanh(torch.tanh(c / (1.0 - dropout_p)) / (1.0 - dropout_p))
    torch.testing.assert_close(
        flat[kept], expected_val.expand(flat[kept].shape), atol=1e-4, rtol=0.0
    )

    # Consecutive calls must draw fresh masks from the torch RNG, while
    # replaying from the same seed reproduces the first call.
    out_next, _ = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, dropout_p, True, False, False
    )
    assert not torch.equal(kept, out_next.reshape(-1) != 0)
    torch.manual_seed(2026)
    out_replay, _ = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, dropout_p, True, False, False
    )
    assert torch.equal(out, out_replay)

    # Evaluation mode ignores dropout and stays deterministic.
    eval_out, _ = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, dropout_p, False, False, False
    )
    eval_out_replay, _ = flag_gems.rnn_tanh(
        inp, hx, params, True, num_layers, dropout_p, False, False, False
    )
    assert torch.equal(eval_out, eval_out_replay)
    expected_eval = torch.tanh(torch.tanh(c))
    torch.testing.assert_close(
        eval_out.reshape(-1),
        expected_eval.expand(eval_out.reshape(-1).shape),
        atol=1e-4,
        rtol=0.0,
    )
    assert not torch.equal(flat, eval_out.reshape(-1))


def _reference_rnn_data(*args):
    return _reference_rnn(torch.ops.aten.rnn_tanh.data, *args)


@pytest.mark.rnn_tanh_data
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="generic rnn_tanh_data packed path does not lower on Kunlunxin; "
    "this backend overrides only rnn_tanh.input",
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
@pytest.mark.skipif(
    not _RNN_ACCELERATOR_AVAILABLE,
    reason="Triton RNN kernel requires a CUDA or NPU accelerator",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="generic rnn_tanh_data packed path does not lower on Kunlunxin; "
    "this backend overrides only rnn_tanh.input",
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
