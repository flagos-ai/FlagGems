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


"""NVIDIA native baseline for `lu_solve_out`.

Mirrors test_lu_solve_out in benchmark/test_lu_solve.py:
    torch_op = torch.ops.aten.lu_solve.out
    cases    = six (n, nrhs) pairs
    dtypes   = float32, float64

The generated module refused with "Unproven case-planner call:
super().get_input_iter" -- the snapshot could not follow the subclass that adds
`out`.

`LU` and `pivots` come from a real factorisation, run in build_inputs and so
outside the timed call: pivots is an int32 permutation this operator applies,
and the matrix is made symmetric positive definite first (M @ M.T + I) so the
factorisation is well conditioned, as the benchmark does.
"""

import torch

OP_NAME = "lu_solve_out"
ATEN_OVERLOAD = "lu_solve.out"
SCHEMA = "aten::lu_solve.out(Tensor self, Tensor LU_data, Tensor LU_pivots, *, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float32, torch.float64]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_lu_solve.py: LU_SOLVE_SHAPES, as (n, nrhs)
_SHAPES = [
    [16, 1],
    [32, 4],
    [64, 8],
    [128, 16],
    [256, 32],
    [512, 64],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.lu_solve.out".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    n, nrhs = binding["shape"]
    m = torch.randn(n, n, dtype=dtype, device=device)
    a = m @ m.transpose(-2, -1) + torch.eye(n, dtype=dtype, device=device)
    # Input preparation only: a real factorisation, for a real pivot permutation.
    lu, pivots = torch.linalg.lu_factor(a)
    b = torch.randn(n, nrhs, dtype=dtype, device=device)
    out = torch.empty_like(b)
    return (b, lu, pivots), {"out": out}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    baseline.py matches either by real parameter names (path B) or by the
    args/kwargs envelope (path A). C-implemented operators expose only
    (*args, **kwargs) to inspect, so binding yields the envelope itself; in
    that case emit path A rather than a dict with literal "args"/"kwargs" keys
    nested one level too deep.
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
