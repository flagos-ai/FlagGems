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


"""NVIDIA native baseline for `sparse_csc_tensor_unsafe`.

Mirrors benchmark/test_sparse_csc_tensor_unsafe.py, whose reference is a thin
wrapper rather than the bare overload:

    def native_csc(ccol, row, values, size):
        return torch.ops.aten._sparse_csc_tensor_unsafe(
            ccol, row, values, size, device=values.device)

The explicit `device=` is not decoration.  Without it the unsafe constructor
fails its own values/instance device check -- which is exactly how the
generated module this replaces failed ("Values and compressed tensor instance
need to be on the same device"), since it called the overload with the four
recorded arguments and nothing else.

native() reproduces that wrapper, with the same parameter names, so the
signature the matcher binds against on both sides is identical.  The indices
are rebuilt the way the benchmark builds them instead of being materialized
from the recorded shapes: this constructor stores the index tensors it is
handed, so their values are part of the workload.
"""

import json

import torch

OP_NAME = "sparse_csc_tensor_unsafe"
ATEN_OVERLOAD = "_sparse_csc_tensor_unsafe"
SCHEMA = "aten::_sparse_csc_tensor_unsafe(Tensor ccol_indices, Tensor row_indices, Tensor values, int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor"  # noqa: E501
DTYPES = [torch.float32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# The 4x4 matrix the benchmark pins; only nnz varies across shapes.
_CCOL = [0, 1, 2, 3, 4]
_SIZE = (4, 4)
_NROWS = 4

_BINDINGS = json.loads(
    '[{"detail": [[5], [1], [1], [4, 4]], "dtypes": ["torch.float32"]}, {"detail": [[5], [64], [64], [4, 4]], "dtypes": ["torch.float32"]}, {"detail": [[5], [4096], [4096], [4, 4]], "dtypes": ["torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._sparse_csc_tensor_unsafe
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def native_csc(ccol, row, values, size):
        return op(ccol, row, values, size, device=values.device)

    return native_csc


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def build_inputs(binding, dtype, device):
    nnz = binding["detail"][1][0]
    ccol = torch.tensor(_CCOL, dtype=torch.int64, device=device)
    row = torch.randint(0, _NROWS, (nnz,), device=device).to(torch.int64)
    values = torch.randn((nnz,), dtype=dtype, device=device)
    return (ccol, row, values, _SIZE), {}


def unsupported_reason(binding, dtype):
    # Only the (shape, dtype) pairs the benchmark actually ran are valid.
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    baseline.py matches either by real parameter names (path B) or by the
    args/kwargs envelope (path A). C-implemented overloads expose only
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
