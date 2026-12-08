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


"""NVIDIA native baseline for `convert_indices_from_coo_to_csr_out`.

Mirrors the `.out` benchmark in benchmark/test_convert_indices_from_coo_to_csr.py:
    torch_op = torch.ops.aten._convert_indices_from_coo_to_csr.out
    dtypes   = the integer dtypes, which apply to the INDEX VECTOR only

The out buffer is always int64 there -- `torch.empty(size + 1,
dtype=torch.int64)` -- while the generated module this replaces materialized
every tensor in the record with the loop dtype, so the int16 pass handed the
operator an int16 buffer and it refused ("Expected out tensor to have dtype
long int, but got short int instead").

The index vector is rebuilt the benchmark's way rather than materialized from
the recorded shape: this operator reads the indices, so they have to be sorted
and in range for the row count, and the seeded CPU generator keeps them
reproducible.
"""

import json

import torch

OP_NAME = "convert_indices_from_coo_to_csr_out"
ATEN_OVERLOAD = "_convert_indices_from_coo_to_csr.out"
SCHEMA = "aten::_convert_indices_from_coo_to_csr.out(Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.int16, torch.int32, torch.int64, torch.int8, torch.uint8]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

_SEED = 0

_BINDINGS = json.loads(
    '[{"detail": [[[1]], {"out": [2], "size": 1}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[1024]], {"out": [1025], "size": 1024}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[65536]], {"out": [4097], "size": 4096}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[1048576]], {"out": [16385], "size": 16384}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[16777216]], {"out": [65537], "size": 65536}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[0]], {"out": [4097], "size": 4096}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}, {"detail": [[[4096]], {"out": [4097], "size": 4096}], "dtypes": ["torch.int16", "torch.int32", "torch.int64", "torch.int8", "torch.uint8"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten._convert_indices_from_coo_to_csr.out".split("."):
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
    (shape,), kwargs = binding["detail"]
    nnz = shape[0]
    size = kwargs["size"]
    if nnz == 0:
        inp = torch.empty(0, dtype=dtype, device=device)
    else:
        # Clamp to what the narrow index dtypes can hold, as the benchmark does.
        bound = min(size, int(torch.iinfo(dtype).max) + 1)
        gen = torch.Generator(device="cpu").manual_seed(_SEED)
        inp = torch.randint(0, bound, (nnz,), generator=gen, dtype=torch.int64)
        inp = inp.sort().values.to(dtype).to(device)
    # Always int64, whatever the index dtype is.
    out = torch.empty(size + 1, dtype=torch.int64, device=device)
    return (inp,), {"size": size, "out": out}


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
