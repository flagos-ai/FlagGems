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

"""NVIDIA native baseline for `quantized_gru`.

Mirrors benchmark/test_quantized_gru.py:
    op_name  = "quantized_gru"
    torch_op = torch_gru_baseline(input, hx, params, has_biases, num_layers,
                                  dropout, train, bidirectional, batch_first)
    dtypes   = float16, float32
    shapes   = (seq_len, batch, input_size, hidden_size)
    inputs   = one keyword dict, params being the quantized cell params

NOTE ON WHAT THIS MEASURES.  The benchmark's own reference is not the quantized
operator: `torch_gru_baseline` looks the matching float weights up and calls
`aten::gru.input`, so its gems kernel is compared against a cuDNN FLOAT GRU.
This module deliberately records `aten::quantized_gru.input` instead, as the
native baseline for the operator it is named after.  The number here is
therefore not the number the benchmark compares against.

CAVEAT: the quantized cell params are CPU-side objects -- the dynamic
quantization backends are CPU-only -- while the benchmark's input and hidden
state are on the device.  aten::quantized_gru.input may well refuse that
combination, in which case the collector's pre-check reports it and the
operator stays uncollected.  That is the designed outcome for an operator this
host cannot run, and is preferred here over quietly measuring the float GRU
instead, which is a different operator.
"""

import torch

OP_NAME = "quantized_gru"
DTYPES = [torch.float16, torch.float32]
IS_INPLACE = False

# (seq_len, batch, input_size, hidden_size), as harvested from the run logs.
_SHAPES = [
    [1, 4, 10, 20],
    [10, 8, 32, 64],
    [32, 16, 64, 128],
    [64, 32, 128, 256],
]

# The flags the benchmark pins.
_HAS_BIASES = True
_NUM_LAYERS = 1
_DROPOUT = 0.0
_TRAIN = False
_BIDIRECTIONAL = False
_BATCH_FIRST = False


def _quantized_gru(
    input,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    """The benchmark's signature, calling aten::quantized_gru.input directly."""
    return torch.ops.aten.quantized_gru.input(
        input,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )


def native():
    if getattr(torch.ops.aten, "quantized_gru", None) is None:
        return None
    return _quantized_gru


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def _cell_params(input_size, hidden_size):
    """The benchmark's own construction of the quantized cell params."""
    gru = torch.nn.GRU(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=_NUM_LAYERS,
        bias=_HAS_BIASES,
        batch_first=_BATCH_FIRST,
    ).eval()
    gru.qconfig = torch.ao.quantization.default_dynamic_qconfig
    qgru = torch.ao.nn.quantized.dynamic.GRU.from_float(gru)
    return [module.param for module in qgru._all_weight_values]


def build_inputs(binding, dtype, device):
    seq_len, batch, input_size, hidden_size = binding["shape"]
    return (), {
        "input": torch.randn(seq_len, batch, input_size, dtype=dtype, device=device),
        "hx": torch.randn(1, batch, hidden_size, dtype=dtype, device=device),
        "params": _cell_params(input_size, hidden_size),
        "has_biases": _HAS_BIASES,
        "num_layers": _NUM_LAYERS,
        "dropout": _DROPOUT,
        "train": _TRAIN,
        "bidirectional": _BIDIRECTIONAL,
        "batch_first": _BATCH_FIRST,
    }


def config(binding, dtype):
    # The call the benchmark records.  A CellParamsBase has no describable
    # form, so the record holds a one-element list of null -- matched here.
    seq_len, batch, input_size, hidden_size = binding["shape"]
    return {
        "inputs": {
            "args": [],
            "kwargs": {
                "input": {
                    "shape": [seq_len, batch, input_size],
                    "dtype": str(dtype),
                },
                "hx": {"shape": [1, batch, hidden_size], "dtype": str(dtype)},
                "params": [None],
                "has_biases": _HAS_BIASES,
                "num_layers": _NUM_LAYERS,
                "dropout": _DROPOUT,
                "train": _TRAIN,
                "bidirectional": _BIDIRECTIONAL,
                "batch_first": _BATCH_FIRST,
            },
        },
    }
