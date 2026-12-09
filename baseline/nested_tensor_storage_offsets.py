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

"""NVIDIA native baseline for `nested_tensor_storage_offsets`.

Mirrors benchmark/test_nested_tensor_storage_offsets.py:
    op_name  = "nested_tensor_storage_offsets"
    torch_op = torch.ops.aten._nested_tensor_storage_offsets
    dtypes   = consts.FLOAT_DTYPES + consts.INT_DTYPES + consts.BOOL_DTYPES
    shapes   = NT_INNER_SHAPES -- per-constituent shapes, not a plain shape
    inputs   = get_input_iter: a single non-jagged nested tensor built with
               torch.nested.nested_tensor(parts, device=device)

The operator reads only the nested tensor's metadata and returns its
per-constituent storage offsets.  The generated shell could not express the input at
all: `_recon` has no nested branch, and the describe helpers used to raise
`NestedTensorImpl doesn't support sizes` because they call `list(value.shape)`
on every tensor.  Both describe helpers now emit `{"nested": [...]}` for a
nested tensor -- mirroring the benchmark's own `record_shapes` override
(test_nested_tensor_storage_offsets.py), which unbinds the constituents for the same reason -- so the
matcher can compare these records.

The constituent data is never read, so the dtype sweep only varies the
itemsize in the metadata; the benchmark sweeps it anyway, and the records
follow it one for one.  Inputs are built exactly as get_input_iter builds
them: randn for floating dtypes, zeros for bool, randint(0, 100) otherwise.
"""

import torch

OP_NAME = "nested_tensor_storage_offsets"
DTYPES = [
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int16,
    torch.int32,
    torch.bool,
]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# NT_INNER_SHAPES: 1-D inner, 2-D inner, many constituents.
_INNER_SHAPES = [
    ((3,), (4,), (2,)),
    ((2, 3), (4, 5), (1, 3)),
    ((2, 3), (2, 3), (2, 3), (2, 3), (2, 3), (2, 3)),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._nested_tensor_storage_offsets
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::_nested_tensor_storage_offsets is unavailable on this torch build"
        )
        return None
    return op


def grid():
    return [{"inner_shapes": [list(s) for s in case]} for case in _INNER_SHAPES]


def key_shape(binding):
    """Every inner dimension, flattened: the three cases stay distinct."""
    return [int(d) for shape in binding["inner_shapes"] for d in shape]


def build_inputs(binding, dtype, device):
    parts = []
    for shape in binding["inner_shapes"]:
        shape = tuple(int(d) for d in shape)
        if dtype.is_floating_point:
            parts.append(torch.randn(shape, dtype=dtype, device=device))
        elif dtype == torch.bool:
            parts.append(torch.zeros(shape, dtype=dtype, device=device))
        else:
            parts.append(torch.randint(0, 100, shape, dtype=dtype, device=device))
    return (torch.nested.nested_tensor(parts, device=device),), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"inner_shapes": [list(s) for s in binding["inner_shapes"]]},
    }
