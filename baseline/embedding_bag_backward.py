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

"""NVIDIA native baseline for `embedding_bag_backward`.

Mirrors benchmark/test_embedding_bag_backward.py:
    op_name  = "embedding_bag_backward"
    torch_op = torch.ops.aten._embedding_bag_backward.default
    dtypes   = float16, float32, bfloat16, float64
    cases    = six shapes x nine (mode, weighted, frequency, sparse) settings

The generated shell refused with "parameterized benchmark constructor": the
nine settings come from pytest.mark.parametrize, and each parametrization is a
separate benchmark under one op_name.  The grid below is the cross product, so
every parametrization has a record.

Four of the arguments are not the shape and are not optional to get right.
`mode` is the pooling kind (0 sum, 1 mean, 2 max) and decides which kernel
runs; `sparse` switches the whole output between a dense gradient and a sparse
one; `scale_grad_by_freq` adds a per-index division; `per_sample_weights`
exists only for the weighted sum case.  All four are in the key.

Two more follow from the case's position in the shape list, which is how the
benchmark varies them: the index dtype alternates int64, int32, and
include_last_offset alternates False, True.  That is why `case` is part of the
binding and not just the shape.

offset2bag, bag_size and maximum_indices can only come from the forward, which
runs in build_inputs and so stays outside the timed call.  The benchmark builds
them with the FlagGems forward, since on its side that is the implementation
under test; this module uses aten::_embedding_bag, whose returns are the same
three tensors with the same shapes and dtypes.

bfloat16 is skipped for dense max pooling, as the benchmark skips it: native
dense max embedding-bag backward does not dispatch bfloat16.
"""

import json

import torch

OP_NAME = "embedding_bag_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
SCHEMA = "aten::_embedding_bag_backward(Tensor grad, Tensor indices, Tensor offsets, Tensor offset2bag, Tensor bag_size, Tensor maximum_indices, SymInt num_weights, bool scale_grad_by_freq, int mode, bool sparse, Tensor? per_sample_weights, int padding_idx=-1) -> Tensor"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# test_embedding_bag.py: SHAPES (num_bags, embedding_dim, num_weights,
# samples_per_bag)
_SHAPES = [
    [8, 16, 128, 4],
    [32, 64, 1024, 8],
    [128, 128, 4096, 16],
    [256, 256, 4096, 32],
    [1024, 64, 16384, 64],
    [128, 512, 4096, 8],
]

# BACKWARD_CASES: (mode, weighted, frequency, sparse)
_SETTINGS = [
    [0, False, False, False],
    [1, False, False, False],
    [2, False, False, False],
    [0, True, False, False],
    [0, False, True, False],
    [1, False, True, False],
    [0, False, False, True],
    [1, False, False, True],
    [2, False, False, True],
]

_PADDING_IDX = 0
_MAX_MODE = 2


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._embedding_bag_backward.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    bindings = []
    for case, shape in enumerate(_SHAPES):
        for mode, weighted, frequency, sparse in _SETTINGS:
            bindings.append(
                {
                    "case": case,
                    "shape": shape,
                    "mode": mode,
                    "weighted": weighted,
                    "frequency": frequency,
                    "sparse": sparse,
                }
            )
    return bindings


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "mode": binding["mode"],
            "weighted": binding["weighted"],
            "frequency": binding["frequency"],
            "sparse": binding["sparse"],
        },
        sort_keys=True,
    )


def unsupported_reason(binding, dtype):
    if (
        dtype is torch.bfloat16
        and binding["mode"] == _MAX_MODE
        and not binding["sparse"]
    ):
        return (
            "the benchmark skips this case: native dense MAX embedding bag "
            "backward does not dispatch bfloat16"
        )
    return None


def build_inputs(binding, dtype, device):
    num_bags, dim, num_weights, bag_length = binding["shape"]
    case = binding["case"]
    num_indices = num_bags * bag_length
    # Both follow the case's position in the shape list, as the benchmark
    # varies them.
    index_dtype = torch.int32 if case % 2 else torch.int64
    include_last = bool(case % 2)

    weight = torch.randn((num_weights, dim), dtype=dtype, device=device)
    indices = torch.randint(
        0, num_weights, (num_indices,), dtype=index_dtype, device=device
    )
    offsets = torch.arange(
        0,
        num_indices + int(include_last),
        bag_length,
        dtype=index_dtype,
        device=device,
    )
    per_sample_weights = (
        torch.rand((num_indices,), dtype=dtype, device=device)
        if binding["weighted"]
        else None
    )
    # Input preparation: the saved forward state the backward needs.
    output, offset2bag, bag_size, maximum_indices = torch.ops.aten._embedding_bag(
        weight,
        indices,
        offsets,
        binding["frequency"],
        binding["mode"],
        binding["sparse"],
        per_sample_weights,
        include_last,
        _PADDING_IDX,
    )
    grad = torch.randn_like(output)
    return (
        grad,
        indices,
        offsets,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        binding["frequency"],
        binding["mode"],
        binding["sparse"],
        per_sample_weights,
        _PADDING_IDX,
    ), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
