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


"""NVIDIA native baseline for `lu_unpack`.

Mirrors benchmark/test_lu_unpack.py:
    torch_op = torch.ops.aten.lu_unpack
    inputs   = LU, pivots = torch.linalg.lu_factor(randn(m, n))

`pivots` is an int32 tensor produced by the factorisation, and lu_unpack
checks it: the generated module materialized it from the recorded shape with
the loop dtype and was refused ("torch.lu_unpack: LU_pivots is expected to be a
contiguous tensor of torch.int32 dtype").  Its VALUES matter too -- they are a
permutation the operator applies -- so the factorisation is run in
build_inputs, outside the timed call, rather than faked.
"""

import json

import torch

OP_NAME = "lu_unpack"
ATEN_OVERLOAD = "lu_unpack.default"
SCHEMA = "aten::lu_unpack(Tensor LU_data, Tensor LU_pivots, bool unpack_data=True, bool unpack_pivots=True) -> (Tensor P, Tensor L, Tensor U)"  # noqa: E501
DTYPES = [torch.float32, torch.float64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[64, 64], [64]], "dtypes": ["torch.float32", "torch.float64"]}, {"detail": [[256, 256], [256]], "dtypes": ["torch.float32", "torch.float64"]}, {"detail": [[1024, 1024], [1024]], "dtypes": ["torch.float32", "torch.float64"]}, {"detail": [[4096, 4096], [4096]], "dtypes": ["torch.float32", "torch.float64"]}, {"detail": [[1024, 65536], [1024]], "dtypes": ["torch.float32", "torch.float64"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.lu_unpack".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def unsupported_reason(binding, dtype):
    # Only the (shape, dtype) pairs the benchmark actually ran are valid.
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def build_inputs(binding, dtype, device):
    shape = tuple(binding["detail"][0])
    a = torch.randn(shape, dtype=dtype, device=device)
    # Input preparation only: the factorisation yields the packed LU and the
    # int32 pivot permutation that lu_unpack is defined over.
    lu, pivots = torch.linalg.lu_factor(a)
    return (lu, pivots), {}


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
    if not named or set(named) == {"args", "kwargs"}:
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
