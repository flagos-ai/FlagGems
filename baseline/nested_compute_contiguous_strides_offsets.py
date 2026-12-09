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

"""NVIDIA native baseline for `nested_compute_contiguous_strides_offsets`.

Mirrors benchmark/test_nested_compute_contiguous_strides_offsets.py:
    op_name  = "nested_compute_contiguous_strides_offsets"
    torch_op = torch.ops.aten._nested_compute_contiguous_strides_offsets
    dtypes   = [torch.int64]   -- the op accepts no other sizes dtype
    shapes   = SIZES_SHAPES, the (ntensors, dim) sizes matrix
    inputs   = get_input_iter: torch.randint(1, 6, shape, dtype=torch.int64,
               device="cpu")

The generated shell crashed the collector with a SIGSEGV, because it built the
sizes matrix on `"cuda"` like every other operator's input.  This operator
dereferences raw host pointers, so a CUDA sizes tensor faults inside it -- the
benchmark builds the matrix on CPU for exactly that reason, and says so in
`get_input_iter`, and torch.nested itself always keeps these sizes on CPU.
This module therefore ignores the requested device and builds on CPU, which
is the only input the operator accepts.

Consequence for collection: the timed work is host arithmetic, so this
operator may launch no device kernel at all.  If the round reports no kernels
rather than an error, that is the operator's nature and not a shell defect.
"""

import torch

OP_NAME = "nested_compute_contiguous_strides_offsets"
DTYPES = [torch.int64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# SIZES_SHAPES: (ntensors, dim).
_SHAPES = [(2, 2), (4, 3), (16, 4), (64, 3), (256, 3), (1024, 3)]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._nested_compute_contiguous_strides_offsets
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::_nested_compute_contiguous_strides_offsets is unavailable "
            "on this torch build"
        )
        return None
    return op


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    # `device` is deliberately ignored: see the module docstring.  A CUDA
    # sizes tensor faults inside the operator.
    del device
    shape = tuple(int(d) for d in binding["shape"])
    sizes = torch.randint(1, 6, shape, dtype=torch.int64, device="cpu")
    return (sizes,), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cpu")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
