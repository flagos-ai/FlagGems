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


"""NVIDIA native baseline for `sparse_coo_tensor`.

Mirrors benchmark/test_sparse_coo_tensor.py:
    torch_op = torch.sparse_coo_tensor
    cases    = (logical shape, nnz, dense shape) x infer_size in (False, True)
    dtypes   = consts.FLOAT_DTYPES

The generated shell refused with "custom timing/run contract requires a
dedicated adapter" -- the benchmark overrides get_latency to take synchronized
wall-clock samples, since this constructor's work is largely host-side.  That
override is about how it is timed, not about what is called, so a baseline
module can still measure the one operator.

`infer_size` is the second half of each case and is part of the key: with it
the constructor is handed only (indices, values) and has to derive the logical
shape by reducing over the indices, which is extra work; without it the shape
is passed and nothing is derived.

The indices are int64 coordinates drawn per sparse axis, as the benchmark draws
them -- this constructor reads them.
"""

import json

import torch

OP_NAME = "sparse_coo_tensor"
ATEN_OVERLOAD = "sparse_coo_tensor.indices"
SCHEMA = "aten::sparse_coo_tensor.indices(Tensor indices, Tensor values, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool? is_coalesced=None) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_sparse_coo_tensor.py: SPARSE_COO_TENSOR_SHAPES
_CASES = [
    [[4096, 4096], 10000, []],
    [[4096, 4096], 100000, []],
    [[1024, 8192], 50000, []],
    [[8192, 1024], 50000, []],
    [[2048, 2048, 64], 20000, [64]],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "sparse_coo_tensor".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"shape": shape, "nnz": nnz, "dense_shape": dense, "infer_size": infer_size}
        for shape, nnz, dense in _CASES
        for infer_size in (False, True)
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "nnz": binding["nnz"],
            "dense_shape": binding["dense_shape"],
            "infer_size": binding["infer_size"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    shape = binding["shape"]
    nnz = binding["nnz"]
    dense_shape = tuple(binding["dense_shape"])
    sparse_dim = len(shape) - len(dense_shape)
    indices = torch.stack(
        [torch.randint(shape[d], (nnz,), device=device) for d in range(sparse_dim)]
    )
    values = torch.randn((nnz, *dense_shape), dtype=dtype, device=device)
    if binding["infer_size"]:
        # The constructor derives the logical shape from the indices.
        return (indices, values), {}
    return (indices, values, tuple(shape)), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    baseline.py matches either by real parameter names (path B) or by the
    args/kwargs envelope (path A). C-implemented operators expose only
    (*args, **kwargs) to inspect, so binding yields the envelope itself; in
    that case emit path A rather than a dict with literal "args"/"kwargs" keys
    nested one level too deep.
    """
    import inspect

    from _common import describe as describe_call

    op = native()
    args, kwargs = build_inputs(binding, dtype, "cuda")
    try:
        bound = inspect.signature(op).bind(*args, **kwargs)
        bound.apply_defaults()
        named = describe_call((), bound.arguments)["kwargs"]
    except (TypeError, ValueError):
        named = None
    if not named or {"args", "kwargs"} & set(named):
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
