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

"""NVIDIA native baseline for `mv`.

Mirrors benchmark/test_blas_perf.py (`MvBenchmark`):
    op_name  = "mv"
    torch_op = torch.Tensor.mv
    dtypes   = consts.FP16_BF16_DTYPES
    shapes   = yaml:mv (benchmark/core_shapes.yaml), shape_desc "N, K"
    inputs   = mv_input_fn: (mat[N, K], vec[K]).

`MvBenchmark` sweeps each (N, K) in up to two matrix layouts via
`gemm_layouts("mv", ...)`: row-major, and transposed-contiguous. The second is
skipped when either dimension is 1, where the two tensors coincide. The layout
changes the strides, so it is part of the recorded identity.
"""

import json

import torch

OP_NAME = "mv"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:mv -- (N, K)
_SHAPES = [
    (1, 2048),
    (1, 4096),
    (16, 2048),
    (16, 4096),
    (64, 2048),
    (64, 4096),
    (512, 2048),
    (512, 4096),
    (16384, 2048),
    (16384, 4096),
    (127, 2047),
    (129, 4097),
]


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent."""
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def _layouts(shape):
    """gemm_layouts("mv", shape): `mv` tests min over the whole shape."""
    return (False,) if min(shape) == 1 else (False, True)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = _resolve("torch.Tensor.mv")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.Tensor.mv is unavailable on this torch build"
        return None
    return op


def grid():
    out = []
    for n, k in _SHAPES:
        for column_major in _layouts((n, k)):
            out.append({"n": n, "k": k, "column_major": column_major})
    return out


def key_shape(binding):
    return json.dumps(
        {
            "shape": {"n": binding["n"], "k": binding["k"]},
            "column_major": binding["column_major"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    n, k = binding["n"], binding["k"]
    if binding["column_major"]:
        inp1 = torch.randn([k, n], dtype=dtype, device=device).t()
    else:
        inp1 = torch.randn([n, k], dtype=dtype, device=device)
    inp2 = torch.randn([k], dtype=dtype, device=device)
    return (inp1, inp2), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {
            "shape": {"n": binding["n"], "k": binding["k"]},
            "column_major": binding["column_major"],
        },
    }
