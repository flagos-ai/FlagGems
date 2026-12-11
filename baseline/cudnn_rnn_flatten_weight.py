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


"""NVIDIA native baseline for `cudnn_rnn_flatten_weight`.

Mirrors benchmark/test_cudnn_rnn_flatten_weight.py
(CudnnRnnFlattenWeightBenchmark):
    op_name  = "cudnn_rnn_flatten_weight"
    torch_op = aten::_cudnn_rnn_flatten_weight
    dtypes   = [torch.float16, torch.float32]  (bfloat16 weights are rejected
               by the cuDNN reference implementation)
    shapes   = _SHAPES x bidirectional x bias x _RNN_MODES

The generated shell refused on "custom timing/run contract requires a
dedicated adapter".  The operator itself is a single standard interface --
`torch_op` is already aten::_cudnn_rnn_flatten_weight -- so what the shell
balked at is the benchmark's `_benchmark_callable` override (`:49`), which
rebuilds the weight list with `clone()` *inside* the timed closure.

That override exists because the operator rebinds every weight onto the flat
buffer it returns, so a second call on the same list hits a no-op fast path.
base.Benchmark reuses one `args` for both legs, so without the rebuild the
candidate leg would measure host overhead only.

The collector does not need the same trick.  _build_profile_script_ops
rebuilds inputs from build_inputs before the sampled call and wraps exactly
one call in the "kiro_target" NVTX range, so each measured call sees freshly
allocated weights and the clone stays outside the range.  The number here is
the operator's kernels and nothing else -- narrower than the benchmark's own
native leg, which charges itself the clone as well.

`_benchmark_callable` is not one of the four methods base.py guards on
(`run`, `_measure_input`, `get_latency`, `_candidate_call` at base.py:127),
so this benchmark does reach _measure_input and will consume this record.
Its `latency_base` therefore drops by whatever the per-iteration clone cost,
which is the intended correction: the baseline measures the operator.

The nine positional arguments are the ones get_input_iter yields (`:71`):
weight_arr, weight_stride0, input_size, mode, hidden_size, proj_size,
num_layers, batch_first=True, bidirectional.  `nonlinearity` and the module
class only pick the cuDNN `mode` and the weight layout; they are not passed.
"""

import torch

OP_NAME = "cudnn_rnn_flatten_weight"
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
        op = torch.ops.aten._cudnn_rnn_flatten_weight.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::_cudnn_rnn_flatten_weight is unavailable on this torch build"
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


def build_inputs(binding, dtype, device):
    weights = _flat_weights(binding, dtype, device)
    return (weights, *_tail_args(binding)), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
