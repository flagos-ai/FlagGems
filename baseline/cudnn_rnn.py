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


"""NVIDIA native baseline for `cudnn_rnn`.

Mirrors benchmark/test_cudnn_rnn.py:
    op_name  = "cudnn_rnn"
    torch_op = torch.ops.aten._cudnn_rnn
    dtypes   = consts.FLOAT_DTYPES
    cases    = (seq_len, batch, input_size, hidden_size, num_layers,
                bidirectional, mode, batch_first)

The generated shell refused on "external import: import os" -- the benchmark
reads core_shapes.yaml itself, so its shapes come from one of two places, and
this grid holds both: the five cases core_shapes.yaml pins under `cudnn_rnn`,
and the eleven in the benchmark's own fallback list.  They are not duplicates
of each other even where the numbers agree: the YAML spells `bidirectional` and
`batch_first` as 0/1 while the fallback list spells them False/True, the
recorded call keeps that distinction, and the matcher compares a bool to an int
as unequal.  Keeping both spellings means a record exists whichever list the
run used.

mode is cuDNN's RNN kind -- 0 RNN_RELU, 1 RNN_TANH, 2 LSTM, 3 GRU -- and
selects which torch.nn module supplies the weights.  weight_stride0 is 4: four
weight tensors per layer (input, hidden and the two biases).  `cx` is passed
only for LSTM.

The benchmark seeds flag_gems' philox state before building its inputs.  That
is for dropout, and this grid runs with dropout 0.0 and train False, so no RNG
is consumed and the baseline does not need the flag_gems utility to reproduce
the call.
"""

import json

import torch

OP_NAME = "cudnn_rnn"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
SCHEMA = "aten::_cudnn_rnn(Tensor input, Tensor[] weight, int weight_stride0, Tensor? weight_buf, Tensor hx, Tensor? cx, int mode, SymInt hidden_size, SymInt proj_size, int num_layers, bool batch_first, float dropout, bool train, bool bidirectional, SymInt[] batch_sizes, Tensor? dropout_state) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_RNN_RELU, _RNN_TANH, _LSTM, _GRU = 0, 1, 2, 3

# core_shapes.yaml: cudnn_rnn (0/1 flags, as written there)
_YAML_CASES = [
    [16, 4, 128, 128, 1, 0, _LSTM, 0],
    [32, 8, 256, 256, 1, 0, _LSTM, 0],
    [16, 4, 128, 128, 1, 0, _RNN_RELU, 0],
    [16, 4, 128, 128, 1, 0, _GRU, 0],
    [16, 4, 128, 128, 1, 1, _LSTM, 0],
]

# CudnnRnnBenchmark.set_shapes fallback (bool flags)
_FALLBACK_CASES = [
    [16, 4, 128, 128, 1, False, _LSTM, False],
    [16, 4, 128, 128, 2, False, _LSTM, False],
    [32, 8, 256, 256, 1, False, _LSTM, False],
    [32, 2, 512, 512, 1, False, _LSTM, False],
    [64, 2, 256, 256, 1, False, _LSTM, False],
    [16, 4, 128, 128, 1, False, _GRU, False],
    [32, 8, 256, 256, 1, False, _GRU, False],
    [16, 4, 128, 128, 1, False, _RNN_RELU, False],
    [16, 4, 128, 128, 1, False, _RNN_TANH, False],
    [16, 4, 128, 128, 1, True, _LSTM, False],
    [16, 4, 128, 128, 1, False, _LSTM, True],
]

_WEIGHT_STRIDE0 = 4
_PROJ_SIZE = 0
_DROPOUT = 0.0
_TRAIN = False


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._cudnn_rnn
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"case": case} for case in _YAML_CASES + _FALLBACK_CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def _module(mode, input_size, hidden_size, num_layers, bidirectional):
    if mode == _LSTM:
        return torch.nn.LSTM(
            input_size, hidden_size, num_layers, bidirectional=bidirectional
        )
    if mode == _GRU:
        return torch.nn.GRU(
            input_size, hidden_size, num_layers, bidirectional=bidirectional
        )
    return torch.nn.RNN(
        input_size,
        hidden_size,
        num_layers,
        nonlinearity="relu" if mode == _RNN_RELU else "tanh",
        bidirectional=bidirectional,
    )


def build_inputs(binding, dtype, device):
    (
        seq_len,
        batch_size,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        mode,
        batch_first,
    ) = binding["case"]
    rnn = _module(mode, input_size, hidden_size, num_layers, bidirectional)
    rnn = rnn.to(dtype=dtype, device=device)
    rnn.flatten_parameters()
    weights = tuple(rnn._flat_weights)

    input_shape = (
        (batch_size, seq_len, input_size)
        if batch_first
        else (seq_len, batch_size, input_size)
    )
    inp = torch.randn(input_shape, dtype=dtype, device=device)
    num_directions = 2 if bidirectional else 1
    state_shape = (num_layers * num_directions, batch_size, hidden_size)
    hx = torch.randn(state_shape, dtype=dtype, device=device)
    cx = torch.randn(state_shape, dtype=dtype, device=device) if mode == _LSTM else None
    return (
        inp,
        weights,
        _WEIGHT_STRIDE0,
        None,
        hx,
        cx,
        mode,
        hidden_size,
        _PROJ_SIZE,
        num_layers,
        batch_first,
        _DROPOUT,
        _TRAIN,
        bidirectional,
        [],
        None,
    ), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The benchmark's own callable takes (*args), so its side has no parameter
    names to match by and records the args/kwargs envelope.  This has to be the
    envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
