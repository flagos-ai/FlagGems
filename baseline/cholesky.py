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

"""NVIDIA native baseline for `cholesky`.

Mirrors benchmark/test_cholesky.py:
    op_name  = "cholesky"
    torch_op = torch.cholesky
    dtypes   = float32, float64
    shapes   = square, 2x2 up to 256x256
    inputs   = (A,)

A is positive-definite by construction -- B @ B.T + 0.1 I -- which is the whole
point: the generated module this replaces fed aten a plain randn matrix, and
the factorization refused it with _LinAlgError (not positive-definite).
"""

import torch

OP_NAME = "cholesky"
DTYPES = [torch.float32, torch.float64]
IS_INPLACE = False

# The ridge the benchmark adds to keep the matrix comfortably positive-definite.
_RIDGE = 0.1

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [2, 2],
    [4, 4],
    [8, 8],
    [16, 16],
    [32, 32],
    [64, 64],
    [128, 128],
    [256, 256],
]


def native():
    """The benchmark's declared entry point, else its standard replacement.

    torch.cholesky is what the benchmark declares and what the collection host
    (torch 2.11) still provides.  Newer builds removed it outright -- calling it
    raises "deprecated ... and is now removed" -- and name torch.linalg.cholesky
    as the replacement.  Both are documented torch interfaces computing the same
    lower-triangular factor, so resolving in that order keeps this module
    faithful on the collection host and working on a newer one.
    """
    for path in ("cholesky", "linalg.cholesky"):
        op = torch
        for part in path.split("."):
            op = getattr(op, part, None)
            if op is None:
                break
        if callable(op):
            try:
                # torch.cholesky is present but raises on removal; probe it.
                op(torch.eye(2))
            except Exception:
                continue
            return op
    return None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    n = shape[-1]
    # The benchmark's own expression for a positive-definite A.
    b = torch.randn(shape, dtype=dtype, device=device)
    a = b @ b.transpose(-2, -1) + torch.eye(n, dtype=dtype, device=device) * _RIDGE
    return (a,), {}


def config(binding, dtype):
    # The call the benchmark records: one positional matrix, no keywords.
    return {
        "inputs": {
            "args": [{"shape": list(binding["shape"]), "dtype": str(dtype)}],
            "kwargs": {},
        },
    }
