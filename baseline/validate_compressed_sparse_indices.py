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


"""NVIDIA native baseline for `validate_compressed_sparse_indices`.

Mirrors benchmark/test_validate_compressed_sparse_indices.py:
    torch_op = torch.ops.aten._validate_compressed_sparse_indices.default
    dtypes   = int32, int64   (the INDEX dtype -- there is no value tensor)

This operator validates the index pair it is given, so random indices are not
an input distribution but an error: the generated module this replaces
materialized `compressed_idx` and `plain_idx` from the recorded shapes with
randint and was rejected by the validator.  The indices are therefore rebuilt
with the benchmark's own construction, which is the only part of _make_inputs
that reaches this call:

    per_segment = min(dim, 2)
    comp  = arange(cdim + 1) * per_segment   -> expand(*batch, cdim + 1)
    plain = arange(per_segment).repeat(cdim) -> expand(*batch, nnz)

`batch` is read back off the recorded compressed_idx shape, and nnz off the
record, so the ten (layout x shape) cases keep their recorded keys.
"""

import json

import torch

OP_NAME = "validate_compressed_sparse_indices"
ATEN_OVERLOAD = "_validate_compressed_sparse_indices.default"
SCHEMA = "aten::_validate_compressed_sparse_indices(bool is_crow, Tensor compressed_idx, Tensor plain_idx, int cdim, int dim, int nnz) -> ()"  # noqa: E501
DTYPES = [torch.int32, torch.int64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [true, [4], [6], 3, 5, 6], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [true, [257], [512], 256, 256, 512], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [true, [4097], [8192], 4096, 4096, 8192], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [true, [8, 65], [8, 128], 64, 64, 128], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [true, [256, 256, 2], [256, 256, 2], 1, 3, 2], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [false, [4], [6], 3, 5, 6], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [false, [257], [512], 256, 256, 512], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [false, [4097], [8192], 4096, 4096, 8192], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [false, [8, 65], [8, 128], 64, 64, 128], "dtypes": ["torch.int32", "torch.int64"]}, {"detail": [false, [256, 256, 2], [256, 256, 2], 1, 3, 2], "dtypes": ["torch.int32", "torch.int64"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._validate_compressed_sparse_indices.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def build_inputs(binding, dtype, device):
    is_crow, comp_shape, _plain_shape, cdim, dim, nnz = binding["detail"]
    batch = tuple(comp_shape[:-1])
    per_segment = min(dim, 2)
    comp = torch.arange(cdim + 1, dtype=dtype, device=device) * per_segment
    plain = torch.arange(per_segment, dtype=dtype, device=device).repeat(cdim)
    comp = comp.expand(*batch, cdim + 1).clone()
    plain = plain.expand(*batch, cdim * per_segment).clone()
    return (is_crow, comp, plain, cdim, dim, nnz), {}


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
