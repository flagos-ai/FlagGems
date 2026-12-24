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

"""NVIDIA native baseline for `baddbmm`.

Mirrors benchmark/test_baddbmm.py (BaddbmmBenchmark(base.BlasBenchmark)):
    op_name  = "baddbmm"
    torch_op = torch.baddbmm
    dtypes   = consts.FP16_BF16_DTYPES
    shapes   = yaml:baddbmm (benchmark/core_shapes.yaml), shape_desc "B, M, N, K"
    inputs   = baddbmm_input_fn (`:51`): (bias[B, M, N], inp1[B, M, K], inp2[B, K, N])

`BlasBenchmark` sweeps each (B, M, N, K) in up to two B layouts: row-major and
transposed-contiguous (`gemm_layouts`). The transposed one is skipped when
either of the last two dimensions is 1, because the two tensors then coincide.
That gives 45 cases from 24 shapes, and the layout is part of the
recorded identity -- the stride differs -- so `key_shape` carries it.
"""

import json

import torch

OP_NAME = "baddbmm"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:baddbmm -- (B, M, N, K)
_SHAPES = [
    (2, 1, 64, 4096),
    (2, 2, 16, 4096),
    (2, 32, 512, 4096),
    (2, 64, 4, 16384),
    (2, 16384, 1, 4096),
    (2, 512, 256, 2048),
    (2, 128, 128, 64),
    (2, 65, 257, 2049),
    (4, 1, 64, 4096),
    (4, 2, 16, 4096),
    (4, 32, 512, 4096),
    (4, 64, 4, 16384),
    (4, 16384, 1, 4096),
    (4, 512, 256, 2048),
    (4, 128, 128, 64),
    (4, 65, 257, 2049),
    (8, 1, 64, 4096),
    (8, 2, 16, 4096),
    (8, 32, 512, 4096),
    (8, 64, 4, 16384),
    (8, 16384, 1, 4096),
    (8, 512, 256, 2048),
    (8, 128, 128, 64),
    (8, 65, 257, 2049),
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
    """benchmark/gemm_shapes.py::gemm_layouts for a GEMM op.

    A second, transposed-contiguous B is only measured when it is not the same
    tensor as the row-major one, i.e. when neither of the last two dimensions
    is 1.
    """
    return (False,) if min(shape[-2:]) == 1 else (False, True)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = _resolve("torch.baddbmm")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.baddbmm is unavailable on this torch build"
        return None
    return op


def grid():
    out = []
    for b, m, n, k in _SHAPES:
        for column_major in _layouts((b, m, n, k)):
            out.append({"b": b, "m": m, "n": n, "k": k, "column_major": column_major})
    return out


def key_shape(binding):
    """Both layouts of one shape are separate measurements, so the key says which."""
    return json.dumps(
        {
            "shape": {k: binding[k] for k in ("b", "m", "n", "k")},
            "column_major": binding["column_major"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    b, m, n, k = (binding[x] for x in ("b", "m", "n", "k"))
    inp1 = torch.randn([b, m, k], dtype=dtype, device=device)
    if binding["column_major"]:
        inp2 = torch.randn([b, n, k], dtype=dtype, device=device).transpose(1, 2)
    else:
        inp2 = torch.randn([b, k, n], dtype=dtype, device=device)
    bias = torch.randn([b, m, n], dtype=dtype, device=device)
    return (bias, inp1, inp2), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {
            "shape": {k: binding[k] for k in ("b", "m", "n", "k")},
            "column_major": binding["column_major"],
        },
    }
