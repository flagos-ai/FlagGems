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

"""NVIDIA native baseline for `sparse_softmax_backward_data`.

Mirrors benchmark/test__sparse_softmax_backward_data.py:
    op_name  = "sparse_softmax_backward_data"
    torch_op = torch.ops.aten._sparse_softmax_backward_data
    dtypes   = float32, and float64 where the device supports it
    cases    = (shape, nnz, sparse_dim, dim)

The generated shell refused on "repository/external import: from
.generated_operator_utils import OperatorBenchmark".  That class is a thin
GenericBenchmark subclass; what matters here is its set_shapes, which falls
back to the descriptors below because core_shapes.yaml has no entry for this
operator or its benchmark class -- the shared dense shapes cannot express a
sparse operand.

A descriptor is not just a shape.  `nnz` is the number of stored entries,
`sparse_dim` splits the shape into sparse axes and a dense value tail, and
`dim` is the axis the softmax was taken over; together they decide the work.
The coordinates are drawn per sparse axis with torch.randint and are left
uncoalesced, as the benchmark leaves them.

grad_output and output are independent tensors over the same coordinates: the
index storage is cloned for the second one because torch.sparse_coo_tensor
keeps the tensor it is handed.  The fourth argument is the `self` the operator
takes for its dtype only, a single element, which is what the benchmark passes.
"""

import json

import torch

OP_NAME = "sparse_softmax_backward_data"
IS_INPLACE = False
DTYPES = [torch.float32, torch.float64]
SCHEMA = "aten::_sparse_softmax_backward_data(Tensor grad_output, Tensor output, int dim, Tensor self) -> Tensor"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# _SSBD_SHAPES: (shape, nnz, sparse_dim, dim)
_CASES = [
    [[1024, 1024], 65536, 2, 0],
    [[2048, 2048], 1048576, 2, 1],
    [[256, 256, 256], 262144, 3, 0],
    [[4096, 4096, 64], 65536, 2, 2],
    [[1048576, 128], 65536, 1, 1],
    [[16, 7, 57, 32, 29], 6, 5, 4],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_softmax_backward_data
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"shape": shape, "nnz": nnz, "sparse_dim": sparse_dim, "dim": dim}
        for shape, nnz, sparse_dim, dim in _CASES
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "nnz": binding["nnz"],
            "sparse_dim": binding["sparse_dim"],
            "dim": binding["dim"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    nnz = binding["nnz"]
    sparse_dim = binding["sparse_dim"]
    if sparse_dim == 0:
        # A valid descriptor whose index tensor has no rows.
        indices = torch.empty(0, nnz, dtype=torch.long, device=device)
    else:
        indices = torch.stack(
            [
                torch.randint(0, extent, (nnz,), dtype=torch.long, device=device)
                for extent in shape[:sparse_dim]
            ]
        )
    value_shape = (nnz,) + shape[sparse_dim:]
    grad = torch.sparse_coo_tensor(
        indices,
        torch.randn(value_shape, dtype=dtype, device=device),
        shape,
        device=device,
    )
    output = torch.sparse_coo_tensor(
        indices.clone(),
        torch.randn(value_shape, dtype=dtype, device=device),
        shape,
        device=device,
    )
    self_tensor = torch.randn(1, dtype=dtype, device=device)
    return (grad, output, binding["dim"], self_tensor), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.  A sparse tensor describes as
    shape, dtype and requires_grad with no stride, so `dim` and the shape are
    what separate one record from another -- which they do here, every
    descriptor having its own shape.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
