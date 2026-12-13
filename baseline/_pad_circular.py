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


"""NVIDIA native baseline for `_pad_circular`.

Mirrors benchmark/test_pad_circular.py:
    op_name  = "_pad_circular"
    torch_op = torch.ops.aten._pad_circular
    dtypes   = consts.FLOAT_DTYPES
    cases    = (shape, pad)

The shell this replaces is named `pad_circular`, without the leading underscore, and
that is why the generator refused it: "No exact benchmark entry found".  The
benchmark reports op_name "_pad_circular", and benchmark/baseline.py looks a record up by
exactly that string, so a module publishing under the shorter name could never
be found.  OP_NAME here is the benchmark's.  The shell stays as it is: it
reports a skip today and will keep reporting one.

The pad list is two entries per padded dimension, innermost first, and the
benchmark keeps every |pad| <= the dimension it wraps, which is what circular
padding requires (it wraps at most once).  The pad is part of the key: it
decides how much of the output is a wrapped copy.
"""

import json

import torch

OP_NAME = "_pad_circular"
IS_INPLACE = False
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
SCHEMA = "aten::_pad_circular(Tensor self, SymInt[] pad) -> Tensor"
NATIVE_UNAVAILABLE_REASON = None

# PadCircularBenchmark.set_shapes
_CASES = [
    [[4096, 4096], [3, 3]],
    [[1024, 1024], [8, 8]],
    [[64, 512, 512], [2, 2, 2, 2]],
    [[256, 128, 128], [4, 4, 4, 4]],
    [[16, 32, 32, 32], [1, 1, 1, 1, 1, 1]],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._pad_circular
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": shape, "pad": pad} for shape, pad in _CASES]


def key_shape(binding):
    return json.dumps(
        {"shape": binding["shape"], "pad": binding["pad"]}, sort_keys=True
    )


def build_inputs(binding, dtype, device):
    inp = torch.randn(tuple(binding["shape"]), dtype=dtype, device=device)
    return (inp, list(binding["pad"])), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side has no parameter names
    to match by and records the args/kwargs envelope; this has to be the
    envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
