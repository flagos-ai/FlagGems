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


"""NVIDIA native baseline for `_has_same_storage_numel`.

Mirrors benchmark/test_has_same_storage_numel.py:
    op_name  = "_has_same_storage_numel"
    torch_op = torch.ops.aten._has_same_storage_numel
    dtypes   = FLOAT_DTYPES + INT_DTYPES + BOOL_DTYPES
    shapes   = (1024,), (65536,), (1048576,)

The shell this replaces is named `has_same_storage_numel`, without the leading underscore, and
that is why the generator refused it: "No exact benchmark entry found".  The
benchmark reports op_name "_has_same_storage_numel", and benchmark/baseline.py looks a record up by
exactly that string, so a module publishing under the shorter name could never
be found.  OP_NAME here is the benchmark's.  The shell stays as it is: it
reports a skip today and will keep reporting one.

The operator compares two tensors' storage element counts and returns a bool;
it never reads element data, so every case is the same metadata question at a
different itemsize.  The dtype sweep is the benchmark's convention, and both
operands are torch.empty, left uninitialized as the benchmark leaves them --
reading them is not part of the work.
"""

import json

import torch

OP_NAME = "_has_same_storage_numel"
IS_INPLACE = False
DTYPES = [
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int16,
    torch.int32,
    torch.bool,
]
SCHEMA = "aten::_has_same_storage_numel(Tensor self, Tensor other) -> bool"
NATIVE_UNAVAILABLE_REASON = None

# HAS_SAME_STORAGE_NUMEL_SHAPES
_SHAPES = [[1024], [65536], [1048576]]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._has_same_storage_numel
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
    a = torch.empty(shape, dtype=dtype, device=device)
    b = torch.empty(shape, dtype=dtype, device=device)
    return (a, b), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side has no parameter names
    to match by and records the args/kwargs envelope; this has to be the
    envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
