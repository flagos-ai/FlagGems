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


"""NVIDIA native baseline for `_batch_norm_with_update`.

Mirrors benchmark/test_batch_norm_with_update.py:
    op_name  = "_batch_norm_with_update"
    torch_op = torch.ops.aten._batch_norm_with_update
    dtypes   = consts.FLOAT_DTYPES

The shell this replaces is named `batch_norm_with_update`, without the leading underscore, and
that is why the generator refused it: "No exact benchmark entry found".  The
benchmark reports op_name "_batch_norm_with_update", and benchmark/baseline.py looks a record up by
exactly that string, so a module publishing under the shorter name could never
be found.  OP_NAME here is the benchmark's.  The shell stays as it is: it
reports a skip today and will keep reporting one.

The shapes are core_shapes.yaml's `NormBenchmark` entry, not an op_name entry:
base.py walks the class MRO looking for a class name in that file, and
NormBenchmark is what it finds.  set_more_shapes only adds to them at --level
comprehensive, so those additions are not part of this grid.

This overload is the one that also updates running_mean and running_var in
place, which is why it takes momentum; the benchmark builds both statistics in
the input dtype, as this module does.  On the collection host the CUDA kernel
may want float32 statistics for a half input -- if it does, that dtype's
collection fails loudly rather than silently measuring something else, which is
the same thing the benchmark would hit.
"""

import json

import torch

OP_NAME = "_batch_norm_with_update"
IS_INPLACE = False
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
SCHEMA = "aten::_batch_norm_with_update(Tensor input, Tensor? weight, Tensor? bias, Tensor(a!) running_mean, Tensor(b!) running_var, float momentum, float eps) -> (Tensor, Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# core_shapes.yaml: NormBenchmark (shape_desc "N, C, *")
_SHAPES = [
    [4, 16, 64, 4],
    [16, 16, 8, 48],
    [16, 16, 8, 88],
    [16, 16, 128],
    [20, 6, 65536],
]

_MOMENTUM = 0.1
_EPS = 1e-5


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._batch_norm_with_update
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return json.dumps({"shape": binding["shape"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    channels = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn((channels,), dtype=dtype, device=device)
    bias = torch.randn((channels,), dtype=dtype, device=device)
    running_mean = torch.randn((channels,), dtype=dtype, device=device)
    running_var = torch.abs(torch.randn((channels,), dtype=dtype, device=device)) + 0.1
    return (inp, weight, bias, running_mean, running_var, _MOMENTUM, _EPS), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side has no parameter names
    to match by and records the args/kwargs envelope; this has to be the
    envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
