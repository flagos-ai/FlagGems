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


"""NVIDIA native baseline for `sparse_log_softmax_backward_data`.

Mirrors benchmark/test__sparse_log_softmax_backward_data.py
(SparseLogSoftmaxBackwardBenchmark, an OperatorBenchmark):
    op_name  = "sparse_log_softmax_backward_data"
    torch_op = torch.ops.aten._sparse_log_softmax_backward_data
    dtypes   = float32, and float64 behind support_fp64
    cases    = _DEFAULT_CASES, (shape, nnz[, sparse_dim, dim])
    inputs   = (grad_output, output, dim, self), three COO tensors sharing one
               support, plus a trailing empty kwargs mapping

The generated shell refused on "no shapes in run logs": the operator had never
been collected, so the log-derived planner had nothing to read.  The cases are
taken from the benchmark's own _DEFAULT_CASES instead, and _plan_fields,
_coords and _coo are reproduced below so the measured workload has the same
index layout -- several entries per normalization group, which is what keeps
the within-group sum from being trivial.

Two of the twelve cases are dropped, because baseline.py cannot tell them
apart from the ones kept:

    ((1 << 20,), 0)   collides with ((1 << 20,), 1 << 20)
    ((), 0, 0, -1)    collides with ((), 1, 0, -1)

A sparse tensor's recorded descriptor is its shape and dtype -- describe_call
records a stride only for a strided layout, and nnz is not part of it -- so
within one (shape, dim) the empty and the populated case produce identical
records, and two identical records make every lookup ambiguous and lose both.
The populated one is kept in each pair because it is the one with device work
to measure.

((4096,), 8192) asks for more entries than the shape has distinct positions.
That is valid uncoalesced COO and the benchmark keeps it as asked rather than
clamping it, so the support here carries duplicate coordinates too.
"""

import math

import torch

OP_NAME = "sparse_log_softmax_backward_data"
IS_INPLACE = False
DTYPES = [torch.float32, torch.float64]
NATIVE_UNAVAILABLE_REASON = None

# SparseLogSoftmaxBackwardBenchmark._DEFAULT_CASES, less the two cases that
# cannot be told apart from their populated counterparts; see the docstring.
_CASES = [
    ((1 << 20,), 1 << 20),
    ((1024, 1024), 1 << 20),
    ((2048, 2048), 1 << 20),
    ((4096, 4096), 1 << 20),
    ((256, 256, 256), 1 << 20),
    ((1024, 64), 1024, 1, 1),
    ((1024, 64, 16), 8192, 3, 1),
    ((4096,), 8192),
    ((), 1, 0, -1),
]


def _plan_fields(entry):
    """benchmark _plan_fields, verbatim semantics."""
    entry = tuple(entry)
    if entry and isinstance(entry[0], (tuple, list)):
        shape = tuple(entry[0])
        nnz = entry[1] if len(entry) > 1 else math.prod(shape)
        sparse_dim = entry[2] if len(entry) > 2 else len(shape)
        dim = entry[3] if len(entry) > 3 else len(shape) - 1
    else:
        shape = tuple(entry)
        nnz, sparse_dim, dim = math.prod(shape), len(shape), len(shape) - 1
    return shape, int(nnz), int(sparse_dim), int(dim)


def _coords(shape, sparse_dim, dim, nnz, device):
    """benchmark _coords, verbatim semantics.

    A normalization group is every sparse coordinate except the one along
    `dim`; several entries land in each group so the reduction has a
    within-group sum.
    """
    shape = tuple(shape)
    if sparse_dim == 0:
        return torch.empty((0, nnz), dtype=torch.long, device=device)
    if nnz == 0:
        return torch.empty((sparse_dim, 0), dtype=torch.long, device=device)
    if dim < 0:
        dim += len(shape)
    if dim < sparse_dim:
        dim_size = shape[dim]
        group_shape = tuple(shape[a] for a in range(sparse_dim) if a != dim)
        n_groups = math.prod(group_shape) if group_shape else 1
        cols = max(1, min(dim_size, nnz))
        index = torch.arange(nnz, device=device)
        used = max(1, -(-nnz // cols))
        step = max(1, n_groups // used)
        group_id = ((index // cols) * step) % n_groups
        dim_coord = index % cols
        parts = torch.unravel_index(group_id, group_shape) if group_shape else ()
        axes = iter(parts)
        flat = torch.stack(
            [dim_coord if a == dim else next(axes) for a in range(sparse_dim)]
        )
    else:
        spread = math.prod(shape[:sparse_dim])
        step = max(1, spread // nnz)
        flat = torch.stack(
            torch.unravel_index(
                (torch.arange(nnz, device=device) * step) % spread, shape[:sparse_dim]
            )
        )
    return flat.to(torch.long)


def _coo(shape, sparse_dim, dim, nnz, dtype, device):
    """benchmark _coo: values are generated directly, as float64 is not in
    consts.FLOAT_DTYPES and generate_tensor_input would return None for it."""
    size = tuple(shape)
    values = torch.randn((nnz,) + size[sparse_dim:], dtype=dtype, device=device)
    indices = _coords(shape, sparse_dim, dim, nnz, device)
    return torch.sparse_coo_tensor(indices, values, torch.Size(size), device=device)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_log_softmax_backward_data
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    out = []
    for case in _CASES:
        shape, nnz, sparse_dim, dim = _plan_fields(case)
        out.append(
            {
                "sparse_shape": list(shape),
                "nnz": nnz,
                "sparse_dim": sparse_dim,
                "dim": dim,
            }
        )
    return out


def key_shape(binding):
    import json

    return json.dumps(
        {
            "sparse_shape": binding["sparse_shape"],
            "nnz": binding["nnz"],
            "sparse_dim": binding["sparse_dim"],
            "dim": binding["dim"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    shape = tuple(binding["sparse_shape"])
    nnz = binding["nnz"]
    sparse_dim = binding["sparse_dim"]
    dim = binding["dim"]
    grad_output = _coo(shape, sparse_dim, dim, nnz, dtype, device)
    output = _coo(shape, sparse_dim, dim, nnz, dtype, device)
    self_ = _coo(shape, sparse_dim, dim, nnz, dtype, device)
    return (grad_output, output, dim, self_), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    torch_op is an OpOverloadPacket, which exposes only (*args, **kwargs) to
    inspect, so the envelope form is what baseline.py matches on.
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
