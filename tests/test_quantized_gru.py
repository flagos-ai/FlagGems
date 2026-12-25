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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# Building the reference requires a quantization engine compiled into PyTorch
# (fbgemm/qnnpack/onednn/x86). The reference GRU runs on CPU while the FlagGems
# implementation runs on flag_gems.device; only skip when no engine is present.
_has_quantized_engine = any(
    engine != "none" for engine in torch.backends.quantized.supported_engines
)
pytestmark = pytest.mark.skipif(
    not _has_quantized_engine,
    reason="PyTorch build has no quantization engine for the reference GRU",
)


def _make_dynamic_quantized_gru(
    input_size,
    hidden_size,
    num_layers=1,
    bidirectional=False,
    batch_first=True,
    dtype=torch.qint8,
):
    float_gru = torch.nn.GRU(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        bias=True,
        batch_first=batch_first,
        bidirectional=bidirectional,
    ).eval()
    float_gru.qconfig = (
        torch.ao.quantization.default_dynamic_qconfig
        if dtype == torch.qint8
        else torch.ao.quantization.float16_dynamic_qconfig
    )
    quantized_gru = torch.ao.nn.quantized.dynamic.GRU.from_float(float_gru)
    params = [module.param for module in quantized_gru._all_weight_values]
    return quantized_gru, params


def _make_sparse_qint8_gru(
    input_size, hidden_size, recurrent=False, num_layers=1, batch_first=True
):
    """qint8 GRU with only column 0 of the gate-n weight row block set to one."""
    float_gru = torch.nn.GRU(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        bias=True,
        batch_first=batch_first,
    ).eval()
    with torch.no_grad():
        for parameter in float_gru.parameters():
            parameter.zero_()
        weight = float_gru.weight_hh_l0 if recurrent else float_gru.weight_ih_l0
        weight[2 * hidden_size :, 0] = 1.0
    float_gru.qconfig = torch.ao.quantization.default_dynamic_qconfig
    quantized_gru = torch.ao.nn.quantized.dynamic.GRU.from_float(float_gru)
    params = [module.param for module in quantized_gru._all_weight_values]
    return quantized_gru, params


@pytest.mark.quantized_gru
@pytest.mark.parametrize("shape", [(4, 10, 16), (8, 32, 64)], ids=["small", "medium"])
@pytest.mark.parametrize("hidden_size", [16, 32, 257])
# weight_dtype is qint8/float16 for dynamic quantization; standard FLOAT_DTYPES not applicable
@pytest.mark.parametrize("weight_dtype", [torch.qint8, torch.float16])
@pytest.mark.parametrize(
    "num_layers,bidirectional", [(1, False), (2, True)], ids=["single", "stacked_bidir"]
)
def test_quantized_gru(shape, hidden_size, weight_dtype, num_layers, bidirectional):
    """Compare the dense Triton implementation with packed dynamic GRU."""
    quantized_gru_input = flag_gems.quantized_gru_input

    batch_size, seq_len, input_size = shape
    directions = 2 if bidirectional else 1
    ref_gru, params = _make_dynamic_quantized_gru(
        input_size,
        hidden_size,
        num_layers=num_layers,
        bidirectional=bidirectional,
        dtype=weight_dtype,
    )
    input_tensor = torch.randn(
        batch_size,
        seq_len,
        input_size,
        dtype=torch.float32,
        device=flag_gems.device,
    )
    hx = torch.zeros(
        num_layers * directions,
        batch_size,
        hidden_size,
        dtype=torch.float32,
        device=flag_gems.device,
    )
    # Reference runs on CPU via torch.ao dynamic quantized GRU
    # PyTorch's quantized_gru only supports CPU, so explicitly move to CPU
    ref_input = utils.to_reference(input_tensor).cpu()
    ref_hx = utils.to_reference(hx).cpu()
    ref_output, ref_hx_out = ref_gru(ref_input, ref_hx)

    output, out_hx = quantized_gru_input(
        input_tensor,
        hx,
        params,
        True,
        num_layers,
        0.0,
        False,
        bidirectional,
        True,
    )
    assert output.shape == ref_output.shape
    assert out_hx.shape == ref_hx_out.shape
    # Quantized GRU has higher tolerance due to int8/fp16 weight quantization
    atol = 0.15 if weight_dtype == torch.qint8 else 0.03
    gems_assert_close = torch.testing.assert_close
    gems_assert_close(output.cpu(), ref_output, rtol=0.08, atol=atol)
    gems_assert_close(out_hx.cpu(), ref_hx_out, rtol=0.08, atol=atol)


@pytest.mark.quantized_gru
@pytest.mark.parametrize("bidirectional", [False, True])
def test_quantized_gru_packed_data(bidirectional):
    quantized_gru_data = flag_gems.quantized_gru_data

    batch_size, seq_len, input_size, hidden_size = 3, 5, 8, 20
    directions = 2 if bidirectional else 1
    ref_gru, params = _make_dynamic_quantized_gru(
        input_size,
        hidden_size,
        bidirectional=bidirectional,
        batch_first=False,
    )
    padded = torch.randn(seq_len, batch_size, input_size)
    lengths = torch.tensor([5, 3, 2], dtype=torch.int64)
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        padded, lengths, enforce_sorted=True
    )
    hx_cpu = torch.zeros(directions, batch_size, hidden_size)
    ref_output, ref_hx = ref_gru(packed, hx_cpu)

    output, out_hx = quantized_gru_data(
        packed.data.to(flag_gems.device),
        packed.batch_sizes,
        hx_cpu.to(flag_gems.device),
        params,
        True,
        1,
        0.0,
        False,
        bidirectional,
    )
    # Quantized GRU: custom tolerance due to quantization error
    torch.testing.assert_close(output.cpu(), ref_output.data, rtol=0.08, atol=0.15)
    torch.testing.assert_close(out_hx.cpu(), ref_hx, rtol=0.08, atol=0.15)


@pytest.mark.quantized_gru
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="kunlunxin qint8 dynamic activation quantization path"
)
@pytest.mark.parametrize("outlier", [1000.0, -1000.0], ids=["pos", "neg"])
def test_quantized_gru_qint8_dynamic_activation_quantization(outlier):
    """Dynamic qint8 GRU quantizes input activations, not just the weights.

    One-step GRU, H=16, input size 1000: column 0 is 1.0 while column 1 is
    +/-1000.  Symmetric dynamic quantization maps column 0 to zero, so the
    PyTorch reference returns zero; feeding fp32 activations to the
    dequantized weight gives about 0.38.
    """
    hidden_size, input_size = 16, 1000
    ref_gru, params = _make_sparse_qint8_gru(input_size, hidden_size)
    input_cpu = torch.zeros(1, 1, input_size)
    input_cpu[0, 0, 0] = 1.0
    input_cpu[0, 0, 1] = outlier
    hx_cpu = torch.zeros(1, 1, hidden_size)
    ref_output, ref_hx = ref_gru(input_cpu, hx_cpu)

    output, out_hx = flag_gems.quantized_gru_input(
        input_cpu.to(flag_gems.device),
        hx_cpu.to(flag_gems.device),
        params,
        True,
        1,
        0.0,
        False,
        False,
        True,
    )
    zero_output = torch.zeros_like(ref_output)
    zero_hx = torch.zeros_like(ref_hx)
    torch.testing.assert_close(ref_output, zero_output, rtol=0, atol=1e-6)
    torch.testing.assert_close(output.cpu(), zero_output, rtol=0, atol=1e-6)
    torch.testing.assert_close(out_hx.cpu(), zero_hx, rtol=0, atol=1e-6)


@pytest.mark.quantized_gru
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="kunlunxin qint8 dynamic hidden quantization path"
)
def test_quantized_gru_qint8_dynamic_hidden_quantization():
    """The recurrent hidden state is also dynamically quantized each step.

    With h=[1, 1000, ...] the quantized hidden value at lane 0 is zero, so
    only the residual path ``z * h_old`` with ``z = sigmoid(0) = 0.5``
    survives and the output is exactly 0.5.
    """
    hidden_size, input_size = 16, 16
    ref_gru, params = _make_sparse_qint8_gru(input_size, hidden_size, recurrent=True)
    input_cpu = torch.zeros(1, 1, input_size)
    hx_cpu = torch.zeros(1, 1, hidden_size)
    hx_cpu[0, 0, 0] = 1.0
    hx_cpu[0, 0, 1] = 1000.0
    ref_output, ref_hx = ref_gru(input_cpu, hx_cpu)

    output, out_hx = flag_gems.quantized_gru_input(
        input_cpu.to(flag_gems.device),
        hx_cpu.to(flag_gems.device),
        params,
        True,
        1,
        0.0,
        False,
        False,
        True,
    )
    assert ref_output[0, 0, 0].item() == pytest.approx(0.5, abs=1e-5)
    torch.testing.assert_close(output.cpu(), ref_output, rtol=0.08, atol=0.05)
    torch.testing.assert_close(out_hx.cpu(), ref_hx, rtol=0.08, atol=0.05)


@pytest.mark.quantized_gru
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="kunlunxin packed multilayer padding write path"
)
def test_quantized_gru_packed_multilayer_padding():
    """A packed layer must write its padded hidden lanes too.

    With H=16 the hidden tile is HP=64, but the packed gate writes only the
    first H columns of the layer-0 staging buffer.  The second layer reads the
    full HP input width; stale NaNs left in the padding columns would multiply
    the zero-padded layer-1 weight columns.  Poison the device allocator with
    NaN blocks so those stale lanes are observable.
    """
    hidden_size, input_size = 16, 8
    num_layers, seq_len, batch_size = 2, 5, 3
    torch.manual_seed(0)
    padded = torch.randn(seq_len, batch_size, input_size)
    lengths = torch.tensor([5, 3, 2], dtype=torch.int64)
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        padded, lengths, enforce_sorted=True
    )
    ref_gru, params = _make_dynamic_quantized_gru(
        input_size,
        hidden_size,
        num_layers=num_layers,
        bidirectional=False,
        batch_first=False,
    )
    hx_cpu = torch.zeros(num_layers, batch_size, hidden_size)
    ref_output, ref_hx = ref_gru(packed, hx_cpu)

    # 10 packed rows pad to 16; HP=64 gives [padded_rows, HP] = [16, 64] for
    # out_p and [16, 3*HP] = [16, 192] for the pre-activation buffer.
    poison = [
        torch.full(shape, float("nan"), device=flag_gems.device)
        for shape in ((16, 64), (16, 192))
        for _ in range(16)
    ]
    del poison

    output, out_hx = flag_gems.quantized_gru_data(
        packed.data.to(flag_gems.device),
        packed.batch_sizes,
        hx_cpu.to(flag_gems.device),
        params,
        True,
        num_layers,
        0.0,
        False,
        False,
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(out_hx).all()
    torch.testing.assert_close(output.cpu(), ref_output.data, rtol=0.08, atol=0.15)
    torch.testing.assert_close(out_hx.cpu(), ref_hx, rtol=0.08, atol=0.15)
