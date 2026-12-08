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


"""NVIDIA native baseline for `linalg_multi_dot_out`.

Mirrors test_linalg_multi_dot_out_benchmark in benchmark/test_linalg_multi_dot.py:
    torch_op = torch.ops.aten.linalg_multi_dot.out
    cases    = six matrix chains, given as the chain's dimensions
    dtypes   = consts.FLOAT_DTYPES

The case is a CHAIN, not a shape: dimensions (d0, d1, ..., dn) mean n matrices
of d0xd1, d1xd2, ... and the operator picks the multiplication order, so the
chain itself is the workload and is what the key records.  The generated module
refused with "Unproven case-planner call: super().get_input_iter", the
snapshot's way of saying it could not follow the subclass that adds `out`.

`out` is d0 x dn, the chain's product shape.
"""

import json

import torch

OP_NAME = "linalg_multi_dot_out"
ATEN_OVERLOAD = "linalg_multi_dot.out"
SCHEMA = "aten::linalg_multi_dot.out(Tensor[] tensors, *, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_linalg_multi_dot.py: CORE_CHAINS
_CHAINS = [
    [64, 256, 128],
    [256, 64, 512],
    [128, 512, 64, 256],
    [512, 64, 256, 128],
    [128, 256, 64, 512, 128],
    [256, 128, 512, 64, 256],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.linalg_multi_dot.out".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"chain": chain} for chain in _CHAINS]


def key_shape(binding):
    return json.dumps({"chain": binding["chain"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    chain = binding["chain"]
    tensors = [
        torch.randn(chain[i], chain[i + 1], dtype=dtype, device=device)
        for i in range(len(chain) - 1)
    ]
    out = torch.empty(chain[0], chain[-1], dtype=dtype, device=device)
    return (tensors,), {"out": out}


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
