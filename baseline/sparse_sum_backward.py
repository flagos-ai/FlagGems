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

"""NVIDIA native baseline for `sparse_sum_backward`.

Mirrors benchmark/test__sparse_sum_backward.py:
    op_name  = "sparse_sum_backward"
    torch_op = torch.ops.aten._sparse_sum_backward
    dtypes   = float16, float32, bfloat16, float64
    cases    = (shape, sparse_dim, dim, nnz) descriptors

The generated shell refused on "repository/external import: from
.generated_operator_utils import OperatorBenchmark"; that class supplies the
shape fallback, and core_shapes.yaml has no entry here, so the descriptors
below are the grid.

`nnz` is a REQUESTED PRE-COALESCE count.  The coordinates are drawn with one
seeded torch.randint per sparse axis and then resolved by the real .coalesce()
kernel, so the support actually stored is smaller than nnz and is not known
while the case list is written.  That is why the key publishes nnz_requested
and claims no actual stored count.

What `dim` covers decides the shape of the gradient and which kernel branch
runs: when it covers every sparse dim the gradient is dense, and otherwise it
is sparse over the retained sparse dims plus every dense tail axis dim did not
sum.  That second case is the regather branch, which dispatches float16,
float32 and float64 only, so bfloat16 is reported unsupported for exactly those
descriptors -- as the benchmark skips them.

Two layout flags come from set membership of the descriptor key, not from the
shape: a strided gradient (every other entry of a buffer twice as long, logical
shape unchanged, because the operator sizes the gradient from the reduced shape
and rejects a transposed one) and stored values that are a suffix of a larger
buffer.  Both are re-applied AFTER .coalesce(), which rewrites the values and
would otherwise discard them.  One descriptor appears in both layout tables --
((4, 5, 6), 1, (), 3) -- and carries both flags, exactly as the benchmark's
_unique_rows leaves it.

Two of the benchmark's descriptors are deliberately not collected:
((20, 320, 15), 2, (0, 1), 262144) and ((20, 320, 15), 2, (0, 1), 8).  They
differ only in nnz, and nnz is invisible in the recorded call -- a sparse tensor
describes as shape, dtype and requires_grad, with no stride and no stored count
-- so the two would describe identically while measuring workloads four orders
of magnitude apart.  baseline.py calls two records matching one call ambiguous
and reports nothing, and publishing just one of them would report a
262144-entry latency for an 8-entry call.  Leaving both out costs those two
descriptors their baseline and keeps every other one correct.
"""

import json

import torch

OP_NAME = "sparse_sum_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
SCHEMA = "aten::_sparse_sum_backward(Tensor grad, Tensor self, int[] dim) -> Tensor"
NATIVE_UNAVAILABLE_REASON = None

_SEED = 20260924
_FLOAT_ONLY_DTYPES = (torch.float16, torch.float32, torch.float64)

# _BENCH_ROWS
_BENCH_ROWS = [
    [[], 0, [], 1],
    [[256], 1, [], 65536],
    [[1024, 1024], 1, [1], 1048576],
    [[1024, 1024], 1, [0], 1048576],
    [[20, 320, 15], 2, [0, 1], 262144],
    [[16, 128, 64, 60], 2, [0, 1], 2048],
    [[16, 7, 57, 32, 29], 3, [0, 1, 2], 2048],
    [[256], 1, [0], 65536],
    [[1024, 1024], 1, [], 1024],
    [[20, 320, 15], 2, [], 8],
    [[20, 320, 15], 2, [0, 1], 8],
    [[20, 320, 15], 2, [0], 1048576],
    [[16, 128, 64, 60], 2, [], 16],
    [[16, 128, 64, 60], 2, [2, 3], 16],
    [[16, 7, 57, 32, 29], 3, [], 16],
]

# _BENCH_ZERO_ROWS: zero nnz and zero-size sparse axes
_BENCH_ZERO_ROWS = [
    [[8], 1, [0], 0],
    [[4, 0], 2, [], 0],
    [[0, 5], 2, [], 0],
]

# _BENCH_NONCONTIG_ROWS: non-contiguous dense grad / dense tail
_BENCH_NONCONTIG_ROWS = [
    [[4, 5, 6], 1, [0], 3],
    [[4, 5, 6], 1, [], 3],
    [[4, 5, 6, 7], 1, [], 3],
]

# _BENCH_OFFSET_ROWS: stored values are a suffix of a larger buffer
_BENCH_OFFSET_ROWS = [
    [[4, 5, 6], 1, [], 3],
    [[4, 5, 6], 2, [0, 1], 3],
]

# The pair that cannot be told apart in a recorded call (see the module
# docstring); left out so no record is ambiguous or wrong.
_UNDISTINGUISHABLE = frozenset(
    {
        ((20, 320, 15), 2, (0, 1), 262144),
        ((20, 320, 15), 2, (0, 1), 8),
    }
)


def _key(row):
    shape, sparse_dim, dims, nnz = row
    return tuple(shape), sparse_dim, tuple(dims), nnz


def _unique_rows(rows):
    """benchmark: _unique_rows -- exact duplicates kept once, in first-seen order.

    A row in two layout tables is one workload carrying both flags, not two.
    """
    seen, unique = set(), []
    for row in rows:
        if _key(row) in seen:
            continue
        seen.add(_key(row))
        unique.append(row)
    return unique


_ALL_ROWS = _unique_rows(
    _BENCH_ROWS + _BENCH_ZERO_ROWS + _BENCH_NONCONTIG_ROWS + _BENCH_OFFSET_ROWS
)
_NONCONTIG_SET = frozenset(_key(row) for row in _BENCH_NONCONTIG_ROWS)
_OFFSET_SET = frozenset(_key(row) for row in _BENCH_OFFSET_ROWS)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_sum_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def _summed_dims(shape, dims):
    rank = len(shape)
    return {dim % rank for dim in dims} if rank else set()


def _grad_shape(shape, dims):
    summed = _summed_dims(shape, dims)
    return tuple(shape[d] for d in range(len(shape)) if d not in summed)


def _kept_sparse_dims(shape, sparse_dim, dims):
    summed = _summed_dims(shape, dims)
    return [d for d in range(sparse_dim) if d not in summed]


def _needs_float_dispatch(shape, sparse_dim, dims):
    """True when the native kernel regathers values and needs a float dtype."""
    kept = _kept_sparse_dims(shape, sparse_dim, dims)
    return bool(kept) and len(kept) != sparse_dim


def grid():
    return [
        {
            "shape": list(shape),
            "sparse_dim": sparse_dim,
            "dim": list(dims),
            "nnz_requested": nnz,
        }
        for shape, sparse_dim, dims, nnz in (_key(row) for row in _ALL_ROWS)
        if (tuple(shape), sparse_dim, tuple(dims), nnz) not in _UNDISTINGUISHABLE
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "sparse_dim": binding["sparse_dim"],
            "dim": binding["dim"],
            "nnz_requested": binding["nnz_requested"],
        },
        sort_keys=True,
    )


def unsupported_reason(binding, dtype):
    shape = tuple(binding["shape"])
    if dtype is torch.bfloat16 and _needs_float_dispatch(
        shape, binding["sparse_dim"], tuple(binding["dim"])
    ):
        return (
            "the benchmark skips this case: the native regather branch "
            "dispatches half and floating types only, not bfloat16"
        )
    return None


def _strided(tensor):
    """benchmark: _strided -- same logical shape, non-contiguous last axis."""
    if tensor.dim() < 1 or tensor.shape[-1] == 0:
        return tensor
    padded = tensor.new_zeros(tensor.shape[:-1] + (tensor.shape[-1] * 2,))
    out = padded[..., ::2]
    out.copy_(tensor)
    return out


def _with_layout(source, storage_offset=False, strided=False):
    """benchmark: _with_layout -- both layouts composed in one buffer."""
    if source.dim() < 1:
        return source
    if source.dim() == 1:
        count = source.shape[0]
        span = count * (2 if strided else 1)
        start = span if storage_offset else 0
        buffer = source.new_empty((start + span,))
        view = buffer[start::2] if strided else buffer[start:]
        view.copy_(source)
        return view
    rows = source.shape[0] * (2 if storage_offset else 1)
    last = source.shape[-1] * (2 if strided else 1)
    buffer = source.new_empty((rows,) + tuple(source.shape[1:-1]) + (last,))
    view = buffer[source.shape[0] :] if storage_offset else buffer
    if strided:
        view = view[..., ::2]
    view.copy_(source)
    return view


def _values_tensor(shape, dtype, device, storage_offset=False, strided=False):
    values = torch.randn(shape, dtype=dtype, device=device)
    if storage_offset or strided:
        values = _with_layout(values, storage_offset=storage_offset, strided=strided)
    return values


def _relayout(sparse, storage_offset=False, strided=False):
    """Re-apply a layout to the values .coalesce() rewrote."""
    values = _with_layout(
        sparse._values(), storage_offset=storage_offset, strided=strided
    )
    return torch.sparse_coo_tensor(
        sparse._indices(),
        values,
        sparse.shape,
        device=sparse.device,
        is_coalesced=True,
    )


def _indices(shape, sparse_dim, nnz, device):
    """One seeded torch.randint per sparse axis, so coordinates reproduce."""
    if sparse_dim == 0:
        return torch.empty((0, nnz), dtype=torch.long, device=device)
    generator = torch.Generator("cpu").manual_seed(_SEED)
    return torch.stack(
        [
            torch.randint(
                0, max(shape[d], 1), (nnz,), dtype=torch.long, generator=generator
            )
            for d in range(sparse_dim)
        ]
    ).to(device)


def _sparse_self(shape, sparse_dim, dtype, device, nnz, storage_offset=False):
    indices = _indices(shape, sparse_dim, nnz, device)
    values = _values_tensor((nnz,) + tuple(shape[sparse_dim:]), dtype, device)
    self_ = torch.sparse_coo_tensor(indices, values, shape, device=device).coalesce()
    if storage_offset:
        self_ = _relayout(self_, storage_offset=True)
    return self_


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    sparse_dim = binding["sparse_dim"]
    dims = tuple(binding["dim"])
    nnz = binding["nnz_requested"]
    key = (shape, sparse_dim, dims, nnz)
    offset = key in _OFFSET_SET
    strided = key in _NONCONTIG_SET

    inp = _sparse_self(shape, sparse_dim, dtype, device, nnz, storage_offset=offset)
    grad_shape = _grad_shape(shape, dims)
    kept = _kept_sparse_dims(shape, sparse_dim, dims)
    if not kept:
        # dim covered every sparse dim: a dense gradient, whose only legal
        # layout change is the last-axis stride.
        grad = torch.randn(grad_shape, dtype=dtype, device=device)
        if strided:
            grad = _strided(grad)
    else:
        # The projected coordinates can repeat, so coalesce explicitly and
        # re-apply any requested layout to the merged values.
        indices = inp._indices()[kept]
        tail = grad_shape[len(kept) :]
        values = _values_tensor((indices.shape[1],) + tail, dtype, device)
        grad = torch.sparse_coo_tensor(
            indices, values, grad_shape, device=device
        ).coalesce()
        if offset or strided:
            grad = _relayout(grad, storage_offset=offset, strided=strided)
    return (grad, inp, list(dims)), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
