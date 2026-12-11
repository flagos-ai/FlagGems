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

"""NVIDIA native baseline for `addmm`.

Mirrors benchmark/test_addmm.py (base.BlasBenchmark):
    op_name  = "addmm"
    torch_op = torch.addmm
    dtypes   = consts.FP16_BF16_DTYPES
    shapes   = yaml:addmm (benchmark/core_shapes.yaml), shape_desc "B, M, N, K"
    inputs   = _input_fn (`:24`): (bias[M, N], mat1[M, K], mat2[K, N])

`BlasBenchmark` sweeps each (B, M, N, K) in up to two B layouts: row-major and
transposed-contiguous (`gemm_layouts`). The transposed one is skipped when
either of the last two dimensions is 1, because the two tensors then coincide.
That gives 62 cases from 32 shapes, and the layout is part of the
recorded identity -- the stride differs -- so `key_shape` carries it.
"""

import json

import torch

OP_NAME = "addmm"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:addmm -- (B, M, N, K)
_SHAPES = [
    (1, 1, 1, 2048),
    (1, 16384, 1, 4096),
    (1, 1, 64, 4096),
    (1, 2, 64, 4096),
    (1, 1, 256, 2048),
    (1, 1, 4096, 128),
    (1, 16, 256, 2048),
    (1, 32, 512, 4096),
    (1, 64, 2560, 4096),
    (1, 48, 2112, 7168),
    (1, 64, 384, 7168),
    (1, 64, 64, 4096),
    (1, 100, 64, 4096),
    (1, 16384, 64, 4096),
    (1, 1, 4, 16384),
    (1, 64, 4, 16384),
    (1, 64, 16, 4096),
    (1, 512, 256, 2048),
    (1, 16384, 2048, 4096),
    (1, 16384, 7168, 1024),
    (1, 16384, 2048, 512),
    (1, 16384, 1536, 1536),
    (1, 100, 16160, 7168),
    (1, 100, 20480, 7168),
    (1, 100, 248320, 2048),
    (1, 512, 512, 512),
    (1, 4096, 4096, 4096),
    (1, 63, 256, 2048),
    (1, 64, 255, 2048),
    (1, 64, 256, 2047),
    (1, 65, 257, 2049),
    (1, 144, 4096, 1024),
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
    op = _resolve("torch.addmm")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.addmm is unavailable on this torch build"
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
    m, n, k = binding["m"], binding["n"], binding["k"]
    inp1 = torch.randn([m, k], dtype=dtype, device=device)
    bias = torch.randn([m, n], dtype=dtype, device=device)
    if binding["column_major"]:
        inp2 = torch.randn([n, k], dtype=dtype, device=device).t()
    else:
        inp2 = torch.randn([k, n], dtype=dtype, device=device)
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
