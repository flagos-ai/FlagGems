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


"""NVIDIA native baseline for `jagged_to_padded_dense_forward`.

Mirrors benchmark/test_jagged_to_padded_dense_forward.py
(JaggedToPaddedDenseForwardBenchmark):
    op_name  = "jagged_to_padded_dense_forward"
    torch_op = torch.ops.aten._jagged_to_padded_dense_forward
    dtypes   = consts.FLOAT_DTYPES
    shapes   = JAGGED_TO_PADDED_SHAPES, (batch_size, max_length)
    inputs   = get_input_iter (`:36`): values, [offsets], [max_length], 0.0

The generated shell failed twice for two different reasons, neither of them
the operator's.  First `"jagged_indices" not implemented for 'Half'`, because
_recon materialized the `offsets` TensorList in the case dtype -- `offsets`
was missing from _recon._INDEX_NAMES, so a float tensor reached an index
kernel.  With that fixed the shell got as far as a shape error: its offsets
were random index values, and this operator needs them **cumulative**, with
offsets[-1] equal to the number of rows in `values`.

So the inputs have to come from the benchmark's own generator, which is what
this module does.  It needs numpy: the sequence lengths are
`np.random.seed(42)` then `np.random.randint(1, max_length + 1,
size=batch_size)`, and `values` is sized by their sum, so reproducing the
recorded shape means reproducing that draw exactly.  numpy is already a
benchmark dependency (test_jagged_to_padded_dense_forward.py imports it at
module scope), so the collection host has it; native() reports it as the
blocker if it ever does not.

Verified on CPU with the real draw: all seven shapes x three float dtypes
accept it, producing (batch_size, max_length) outputs.  The lint environment
has torch without numpy, so the draw was computed in a second interpreter and
the offsets fed in by hand; the totals are 44, 138, 522, 2331, 4400, 16564 and
69373 rows.
"""

import torch

OP_NAME = "jagged_to_padded_dense_forward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# JAGGED_TO_PADDED_SHAPES, (batch_size, max_length).
_SHAPES = [
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 64),
    (256, 128),
    (512, 256),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        NATIVE_UNAVAILABLE_REASON = (
            "numpy is required to reproduce the benchmark's sequence lengths "
            "(np.random.seed(42) + np.random.randint), and the collection "
            "environment does not have it: %s" % exc
        )
        return None
    try:
        op = torch.ops.aten._jagged_to_padded_dense_forward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::_jagged_to_padded_dense_forward is unavailable on this torch build"
        )
        return None
    return op


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def _seq_lengths(batch_size, max_length):
    """get_input_iter's draw, reproduced exactly."""
    import numpy as np

    np.random.seed(42)
    return np.random.randint(1, max_length + 1, size=batch_size).tolist()


def build_inputs(binding, dtype, device):
    import numpy as np

    batch_size, max_length = binding["shape"]
    seq_lengths = _seq_lengths(batch_size, max_length)
    offsets = [0] + list(np.cumsum(seq_lengths).astype(int).tolist())
    offsets = torch.tensor(offsets, device=device, dtype=torch.int64)
    total_length = sum(seq_lengths)
    values = torch.randn(total_length, dtype=dtype, device=device)
    return (values, [offsets], [max_length], 0.0), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
