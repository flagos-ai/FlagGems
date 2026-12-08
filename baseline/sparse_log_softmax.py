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

"""NVIDIA native baseline for `sparse_log_softmax`.

Mirrors benchmark/test__sparse_log_softmax.py:
    op_name  = "sparse_log_softmax"
    torch_op = torch.ops.aten._sparse_log_softmax.default
    dtypes   = float32, and float64 where the device supports it
    cases    = each shape crossed with its (sparse_dim, dim) pairs

The generated shell refused on "external import: import flag_gems", which the
benchmark reads for the fp64 capability flag.

Both kernel paths are represented, which is the point of the pair list: with
`dim < sparse_dim` the kernel pools over a sparse axis, and with
`dim >= sparse_dim` it works inside the dense value block.  So dim is part of
the key, and so is sparse_dim, which decides how the shape splits.

The coordinates are the benchmark's own construction, kept verbatim: entries
are emitted in groups along the axis being pooled so that axis carries ties,
then the row-major rank is sorted, which is the lexicographic order coalescing
requires -- that is what makes is_coalesced=True truthful, and the operator
reads that flag.  nnz is capped at the sparse extent so no coordinate repeats.

half_to_float travels as a keyword: positionally, False would bind the
ScalarType parameter of the .int overload instead.
"""

import json

import torch

OP_NAME = "sparse_log_softmax"
IS_INPLACE = False
DTYPES = [torch.float32, torch.float64]
SCHEMA = "aten::_sparse_log_softmax(Tensor self, int dim, bool half_to_float) -> Tensor"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_NNZ_CAP = 8192

# SPARSE_SHAPES with _PAIRS: shape -> [(sparse_dim, dim), ...]
_CASES = [
    [[1024, 1024], [[1, 0], [1, 1]]],
    [[20, 320, 15], [[2, 0], [2, 2]]],
    [[16, 128, 64, 60], [[3, 0], [3, 2], [3, 3]]],
    [[16, 7, 57, 32, 29], [[4, 0], [4, 4]]],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_log_softmax.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"shape": shape, "sparse_dim": sparse_dim, "dim": dim}
        for shape, pairs in _CASES
        for sparse_dim, dim in pairs
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "sparse_dim": binding["sparse_dim"],
            "dim": binding["dim"],
        },
        sort_keys=True,
    )


def _sparse_extent(shape, sparse_dim):
    extent = 1
    for size in shape[:sparse_dim]:
        extent *= int(size)
    return extent


def _nnz(shape, sparse_dim):
    """Stored entries, capped by the sparse extent so no coordinate repeats."""
    if 0 in shape:
        return 0
    if sparse_dim == 0:
        return 1  # hybrid tensor: a single dense value block
    return max(1, min(_sparse_extent(shape, sparse_dim), _NNZ_CAP))


def _reduced_axis(shape, sparse_dim, dim):
    """Sparse axis the kernel pools over (the last one if dim is dense)."""
    axis = dim + len(shape) if dim < 0 else dim
    return axis if 0 <= axis < sparse_dim else sparse_dim - 1


def _strides(sizes):
    strides, run = [], 1
    for size in reversed(sizes):
        strides.append(run)
        run *= size
    return strides[::-1]


def _coo_indices(shape, sparse_dim, nnz, group_axis, device):
    """benchmark/test__sparse_log_softmax.py::_coo_indices, verbatim.

    Unique sorted COO coordinates of shape (sparse_dim, nnz), built in O(nnz)
    with torch.arange.
    """
    if nnz == 0:
        return torch.zeros((sparse_dim, 0), dtype=torch.long, device=device)
    if sparse_dim == 0:
        return torch.zeros((0, nnz), dtype=torch.long, device=device)
    sizes = [int(size) for size in shape[:sparse_dim]]
    axis = sparse_dim - 1 if group_axis is None else group_axis
    others = [index for index in range(sparse_dim) if index != axis]
    other_extent = 1
    for index in others:
        other_extent *= sizes[index]
    group = min(sizes[axis], max(2, -(-nnz // other_extent)))
    order = torch.arange(nnz, device=device, dtype=torch.long)
    base = order // group
    coords = [None] * sparse_dim
    coords[axis] = order % group
    for index in reversed(others):
        coords[index] = base % sizes[index]
        base = base // sizes[index]
    strides = _strides(sizes)
    rank = torch.zeros(nnz, device=device, dtype=torch.long)
    for index in range(sparse_dim):
        rank = rank + coords[index] * strides[index]
    rank = rank.sort().values
    return torch.stack(
        [(rank // strides[index]) % sizes[index] for index in range(sparse_dim)]
    ).contiguous()


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    sparse_dim = binding["sparse_dim"]
    dim = binding["dim"]
    stored = _nnz(shape, sparse_dim)
    indices = _coo_indices(
        shape, sparse_dim, stored, _reduced_axis(shape, sparse_dim, dim), device
    )
    values = torch.randn((stored,) + shape[sparse_dim:], dtype=dtype, device=device)
    inp = torch.sparse_coo_tensor(
        indices,
        values,
        shape,
        device=device,
        dtype=dtype,
        is_coalesced=True,
        check_invariants=True,
    )
    return (inp, dim), {"half_to_float": False}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
