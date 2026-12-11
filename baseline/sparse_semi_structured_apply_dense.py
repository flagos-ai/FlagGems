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

"""NVIDIA native baseline for `sparse_semi_structured_apply_dense`.

Mirrors benchmark/test__sparse_semi_structured_apply_dense.py:
    op_name  = "sparse_semi_structured_apply_dense"
    torch_op = torch.ops.aten._sparse_semi_structured_apply_dense
    dtypes   = float16, bfloat16  (the operator accepts no others)
    cases    = five shapes x {rowmajor, colmajor}

The generated shell refused on "repository/external import: from
.generated_operator_utils import OperatorBenchmark"; that class only supplies
the shape fallback, and core_shapes.yaml has no entry for this operator, so the
descriptors below are the grid.

The LAYOUT is half the grid and is not visible in the shape: a colmajor case is
the same extents reached through a transposed-contiguous-transposed view, so it
arrives with swapped strides.  describe_call records stride, so the two records
stay distinct.

Shapes must be tile aligned -- rows a multiple of 32, cols of 64 -- because the
launch grid is derived from the extents while the output is allocated at the
exact input size; the benchmark rejects anything else rather than testing it,
and so does this module.

threads_masks is the operator's second operand and has a shape fixed by the
tiling, (4 * ceil(rows/32), 8 * ceil(cols/64), 8) of uint8.  It is drawn from a
seeded generator, as the benchmark draws it, so the mask is the same on both
sides of the comparison.
"""

import json

import torch

OP_NAME = "sparse_semi_structured_apply_dense"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
SCHEMA = "aten::_sparse_semi_structured_apply_dense(Tensor input, Tensor thread_masks) -> Tensor"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_ROWS_MAJOR = "rowmajor"
_COLS_MAJOR = "colmajor"
_TILE_ROWS = 32
_TILE_COLS = 64
_MASK_SEED = 0

# _BENCH_SHAPES x _LAYOUTS
_BENCH_SHAPES = [[32, 64], [256, 256], [2048, 64], [1024, 1024], [128, 3840]]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_semi_structured_apply_dense
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    bindings = []
    for rows, cols in _BENCH_SHAPES:
        # The benchmark's own precondition: the launch grid comes from the
        # extents, so an unaligned shape is a planning error, not a case.
        assert rows % _TILE_ROWS == 0 and cols % _TILE_COLS == 0
        for layout in (_ROWS_MAJOR, _COLS_MAJOR):
            bindings.append({"shape": [rows, cols], "layout": layout})
    return bindings


def key_shape(binding):
    return json.dumps(
        {"shape": binding["shape"], "layout": binding["layout"]}, sort_keys=True
    )


def _make_mask(rows, cols, device):
    """A contract-valid threads_masks tensor, from the benchmark's seed."""
    shape = (4 * ((rows + 31) // 32), 8 * ((cols + 63) // 64), 8)
    generator = torch.Generator(device=device)
    generator.manual_seed(_MASK_SEED)
    return torch.randint(
        0, 256, shape, dtype=torch.uint8, device=device, generator=generator
    )


def build_inputs(binding, dtype, device):
    rows, cols = binding["shape"]
    inp = torch.randn((rows, cols), dtype=dtype, device=device)
    if binding["layout"] == _COLS_MAJOR:
        # Same extents, column-major strides.
        inp = inp.t().contiguous().t()
    return (inp, _make_mask(rows, cols, device)), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
