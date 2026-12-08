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


"""NVIDIA native baseline for `validate_sparse_bsr_tensor_args`.

Mirrors benchmark/test_validate_sparse_bsr_tensor_args.py:
    torch_op = torch.ops.aten._validate_sparse_bsr_tensor_args.default
    dtypes   = float16, float32, bfloat16   (the VALUES dtype)

Two things the generated module got wrong, both of which this operator checks
rather than merely reads:

  * the index dtype.  crow/col indices are int32 or int64 -- the benchmark
    iterates both, independently of the values dtype -- and materializing them
    as float16 was refused ("crow_indices and col_indices dtype must be Int or
    Long, but got Half").
  * the index values.  They are built with the benchmark's arange
    construction, since a validator rejects random ones.

Because the index dtype is iterated INSIDE the benchmark's case loop, it is not
the loop dtype and two cases can otherwise share one shape key.  It is part of
the binding and of key_shape here, so the int32 and int64 cases keep separate
records instead of one overwriting the other.
"""

import json

import torch

OP_NAME = "validate_sparse_bsr_tensor_args"
ATEN_OVERLOAD = "_validate_sparse_bsr_tensor_args.default"
SCHEMA = "aten::_validate_sparse_bsr_tensor_args(Tensor crow_indices, Tensor col_indices, Tensor values, int[] size) -> ()"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_INDEX_DTYPES = ("torch.int32", "torch.int64")

_BINDINGS = json.loads(
    '[{"detail": [[4], [6], [6, 2, 3], [6, 15]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[257], [512], [512, 2, 3], [512, 768]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[4097], [8192], [8192, 2, 3], [8192, 12288]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[8, 65], [8, 128], [8, 128, 2, 3], [8, 128, 192]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[257], [32768], [32768, 2, 3], [512, 1536]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[257], [65792], [65792, 2, 3], [512, 1536]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[2, 3, 65], [2, 3, 2048], [2, 3, 2048, 2, 3, 2], [2, 3, 128, 192, 2]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten._validate_sparse_bsr_tensor_args.default".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"detail": b["detail"], "dtypes": b["dtypes"], "index_dtype": index_dtype}
        for b in _BINDINGS
        for index_dtype in _INDEX_DTYPES
    ]


def key_shape(binding):
    return json.dumps(
        {"detail": binding["detail"], "index_dtype": binding["index_dtype"]},
        sort_keys=True,
    )


def unsupported_reason(binding, dtype):
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def build_inputs(binding, dtype, device):
    comp_shape, plain_shape, values_shape, size = binding["detail"]
    index_dtype = getattr(torch, binding["index_dtype"].split(".")[-1])
    batch = tuple(comp_shape[:-1])
    cdim = comp_shape[-1] - 1
    nnz = plain_shape[-1]
    per_segment = nnz // cdim
    comp = torch.arange(cdim + 1, dtype=index_dtype, device=device) * per_segment
    plain = torch.arange(per_segment, dtype=index_dtype, device=device).repeat(cdim)
    comp = comp.expand(*batch, cdim + 1).clone()
    plain = plain.expand(*batch, nnz).clone()
    values = torch.zeros(tuple(values_shape), dtype=dtype, device=device)
    return (comp, plain, values, tuple(size)), {}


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
