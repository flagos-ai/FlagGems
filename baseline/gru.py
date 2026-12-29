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


"""NVIDIA native baseline for `gru`.

Mirrors benchmark/test_gru.py (GRUBenchmark):
    op_name  = "gru"
    torch_op = torch.gru
    dtypes   = float32, and float64 where the device supports it
    cases    = (batch, seq_len, input_size, hidden_size, num_layers,
                bidirectional, batch_first, has_biases)

The generated shell refused with "external import: import flag_gems" -- the
benchmark imports it to read vendor_name and support_fp64.  Neither decides
anything on this host beyond the dtype list, which is pinned here: the
benchmark's comment says torch.nn.GRU has precision issues in fp16 and bf16 on
both CPU and GPU, so it benchmarks fp32 and fp64 only.

The weights are the ones torch.nn.GRU itself allocates, via flatten_parameters
so they are one contiguous block, exactly as the benchmark does it.  Building
the module is input preparation and stays outside the timed call.

The benchmark disables TF32 for cuDNN and for matmul at import, process-wide.
That changes what the fp32 kernels do, so the wrapper turns it off around the
call and restores it afterwards -- restoring rather than setting it once at
import keeps this module from changing the precision of every other operator
collected in the same process.
"""

import json

import torch

OP_NAME = "gru"
DTYPES = [torch.float32, torch.float64]
IS_INPLACE = False
SCHEMA = "aten::gru.input(Tensor input, Tensor hx, Tensor[] params, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first) -> (Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_gru.py: _GRU_INPUT_SHAPES
_CASES = [
    [1, 512, 128, 128, 1, False, False, True],
    [1, 10, 512, 512, 1, False, False, True],
    [16, 100, 512, 1024, 1, False, False, True],
    [64, 100, 512, 512, 1, False, False, True],
    [64, 100, 512, 512, 2, False, False, True],
    [16, 128, 256, 256, 2, False, False, True],
    [256, 100, 512, 512, 1, False, False, True],
    [64, 100, 512, 512, 1, True, False, True],
    [64, 100, 512, 512, 1, False, True, True],
    [64, 100, 512, 512, 1, False, False, False],
    [64, 100, 512, 2048, 1, False, False, True],
    [8, 1000, 80, 512, 1, False, False, True],
]

# The benchmark passes these two unconditionally.
_DROPOUT = 0.0
_TRAIN = False


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = getattr(torch, "gru", None)
    if op is None or not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.gru is unavailable on this torch build"
        return None

    def torch_gru(*args, **kwargs):
        prev_cudnn = torch.backends.cudnn.allow_tf32
        prev_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return op(*args, **kwargs)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul

    return torch_gru


def grid():
    return [{"case": case} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    (
        batch_size,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        batch_first,
        has_biases,
    ) = binding["case"]
    gru = torch.nn.GRU(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        bias=has_biases,
        bidirectional=bidirectional,
        batch_first=batch_first,
    ).to(device=device, dtype=dtype)
    gru.flatten_parameters()

    input_shape = (
        (batch_size, seq_len, input_size)
        if batch_first
        else (seq_len, batch_size, input_size)
    )
    inp = torch.randn(input_shape, dtype=dtype, device=device)
    num_directions = 2 if bidirectional else 1
    h0 = torch.randn(
        (num_layers * num_directions, batch_size, hidden_size),
        dtype=dtype,
        device=device,
    )
    params = tuple(gru._flat_weights)
    return (
        inp,
        h0,
        params,
        has_biases,
        num_layers,
        _DROPOUT,
        _TRAIN,
        bidirectional,
        batch_first,
    ), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    torch.gru is C-implemented, so the benchmark side has no parameter names to
    match by and records the args/kwargs envelope.  This has to be the envelope
    too: naming the arguments after the wrapper's own signature would describe
    a call the matcher never sees.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
