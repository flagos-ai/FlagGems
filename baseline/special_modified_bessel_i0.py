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


"""NVIDIA native baseline for `special_modified_bessel_i0`.

Mirrors benchmark/test_special_modified_bessel_i0.py
(base.UnaryPointwiseBenchmark):
    op_name  = "special_modified_bessel_i0"
    torch_op = torch.i0
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:Benchmark (benchmark/core_shapes.yaml)

The generated shell failed with `"modified_bessel_i0_cuda" not implemented
for 'Half'`, which is true of the operator it resolved and irrelevant to the
one the benchmark times.  The shell took ATEN_OVERLOAD =
"special_modified_bessel_i0.default"; the benchmark's torch_op is torch.i0.
Those are two different operators -- aten::special_modified_bessel_i0 is the
special-function family's entry and carries no Half CUDA kernel, while
torch.i0 does.

The sibling `special_modified_bessel_i0_out` was generated against torch.i0
and collected all three float dtypes on this host, which is the evidence that
the dtype set needs no gate here: the test file wires both entries to the
same torch_op (`:27` and `:37`), so the only difference between the two is
the out kwarg.
"""

import torch

OP_NAME = "special_modified_bessel_i0"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# core_shapes.yaml's generic `Benchmark:` list, as published for
# special_modified_bessel_i0_out.
_SHAPES = [
    (1073741824,),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1024, 1024, 1024),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = getattr(torch, "i0", None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.i0 is unavailable on this torch build"
        return None
    return op


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    # base.generate_tensor_input for a float dtype.
    inp = torch.randn(tuple(binding["shape"]), dtype=dtype, device=device)
    return (inp,), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
