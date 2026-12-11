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


"""NVIDIA native baseline for `cudnn_rnn_flatten_weight_out`.

Mirrors benchmark/test_cudnn_rnn_flatten_weight.py
(CudnnRnnFlattenWeightOutBenchmark, a subclass of
CudnnRnnFlattenWeightBenchmark):
    op_name  = "cudnn_rnn_flatten_weight_out"
    torch_op = aten::_cudnn_rnn_flatten_weight.out
    dtypes   = [torch.float16, torch.float32]
    inputs   = the parent's nine positional arguments, plus a
               {"out": empty(size)} kwarg dict

Same situation as cudnn_rnn_flatten_weight next to it: the generated shell
refused on "custom timing/run contract requires a dedicated adapter", but
`torch_op` is already the native overload and the override it balked at is
`_benchmark_callable`, which clones the weight list inside the timed closure
to keep the operator off its no-op fast path.  The collector rebuilds inputs
before the single sampled call, so it needs no equivalent and times the
operator alone.  See that module's docstring for the full reasoning.

The only addition here is the `out` buffer.  The benchmark sizes it by
calling the functional overload once outside the timed region
(`:135`); build_inputs does the same, so the length is the layout's and not
a guess.
"""

import torch

OP_NAME = "cudnn_rnn_flatten_weight_out"
DTYPES = [torch.float16, torch.float32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# (input_size, hidden_size, num_layers)
_SHAPES = [
    (256, 256, 1),
    (512, 512, 2),
    (1024, 1024, 2),
]

# (module class name, cudnn mode, proj_size, nonlinearity)
_RNN_MODES = [
    ("RNN", 0, 0, "relu"),
    ("RNN", 1, 0, "tanh"),
    ("LSTM", 2, 0, None),
    ("GRU", 3, 0, None),
    ("LSTM", 2, 2, None),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._cudnn_rnn_flatten_weight.out
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::_cudnn_rnn_flatten_weight.out is unavailable on this torch build"
        )
        return None
    return op


def grid():
    out = []
    for shape in _SHAPES:
        for bidirectional in (False, True):
            for bias in (True, False):
                for cls_name, mode, proj_size, nonlinearity in _RNN_MODES:
                    out.append(
                        {
                            "shape": list(shape),
                            "bidirectional": bidirectional,
                            "bias": bias,
                            "module": cls_name,
                            "mode": mode,
                            "proj_size": proj_size,
                            "nonlinearity": nonlinearity,
                        }
                    )
    return out


def key_shape(binding):
    import json

    return json.dumps(binding, sort_keys=True)


def _flat_weights(binding, dtype, device):
    """get_input_iter's module construction, kept outside the timed call."""
    cls = {
        "RNN": torch.nn.RNN,
        "LSTM": torch.nn.LSTM,
        "GRU": torch.nn.GRU,
    }[binding["module"]]
    input_size, hidden_size, num_layers = binding["shape"]
    kwargs = {
        "num_layers": num_layers,
        "bidirectional": binding["bidirectional"],
        "bias": binding["bias"],
    }
    if binding["proj_size"]:
        kwargs["proj_size"] = binding["proj_size"]
    if binding["nonlinearity"]:
        kwargs["nonlinearity"] = binding["nonlinearity"]
    module = cls(input_size, hidden_size, **kwargs).to(dtype=dtype, device=device)
    return [w.detach().clone() for w in module._flat_weights]


def _tail_args(binding):
    input_size, hidden_size, num_layers = binding["shape"]
    stride0 = (4 if binding["bias"] else 2) + (1 if binding["proj_size"] else 0)
    return (
        stride0,
        input_size,
        binding["mode"],
        hidden_size,
        binding["proj_size"],
        num_layers,
        True,
        binding["bidirectional"],
    )


def _out_numel(binding, dtype, device):
    """The flat buffer length, from the functional overload, as the benchmark
    does it -- outside the timed region."""
    weights = _flat_weights(binding, dtype, device)
    return torch.ops.aten._cudnn_rnn_flatten_weight(
        weights, *_tail_args(binding)
    ).numel()


def build_inputs(binding, dtype, device):
    weights = _flat_weights(binding, dtype, device)
    size = _out_numel(binding, dtype, device)
    out = torch.empty(size, dtype=weights[0].dtype, device=device)
    return (weights, *_tail_args(binding)), {"out": out}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
