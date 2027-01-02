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


"""NVIDIA native baseline for `_fused_dropout`.

Mirrors benchmark/test_fused_dropout.py:
    torch_op = torch.ops.aten._fused_dropout.default
    cases    = (shape, layout, keep probability), eleven of them
    dtypes   = consts.FLOAT_DTYPES plus float64

This replaces a generated shell -- `install(globals(), '_fused_dropout')`.  The
KernelGen snapshot in tools/_common_generator_data.json records this
benchmark only as "external import: import flag_gems" and synthesizes no
contract, so nothing was ever collected and there are no recorded bindings to
reuse.  That refusal lives in the snapshot, not in tools/_common_generator.py,
so the grid is rebuilt from the benchmark instead.

The layout is the interesting part and the reason it is in the key: five of the
eleven cases hand the operator a non-contiguous view -- a transpose, a strided
slice, an expanded row, a channels-last tensor -- and a dropout kernel's
traffic depends on that, not only on the element count.  A shape alone cannot
describe these cases, which is why they are rebuilt the benchmark's way.

`p` here is the KEEP probability, and three of the cases vary it (0.2, 0.5,
0.8) at one shape, so it is part of the key too.
"""

import json

import torch

OP_NAME = "_fused_dropout"
ATEN_OVERLOAD = "_fused_dropout.default"
SCHEMA = "aten::_fused_dropout(Tensor self, float p, Generator? generator=None) -> (Tensor, Tensor)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_fused_dropout.py: FUSED_DROPOUT_CASES
_CASES = [
    [[1], "contiguous", 0.5],
    [[4097], "contiguous", 0.5],
    [[96000], "contiguous", 0.2],
    [[96000], "contiguous", 0.5],
    [[96000], "contiguous", 0.8],
    [[1048576], "contiguous", 0.5],
    [[16777216], "contiguous", 0.5],
    [[64, 257], "transpose", 0.5],
    [[4, 16, 32, 33], "channels_last", 0.5],
    [[128, 129], "slice", 0.5],
    [[33, 65], "expanded", 0.5],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten._fused_dropout.default".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": shape, "layout": layout, "p": p} for shape, layout, p in _CASES]


def key_shape(binding):
    return json.dumps(
        {"shape": binding["shape"], "layout": binding["layout"], "p": binding["p"]},
        sort_keys=True,
    )


def _input(shape, layout, dtype, device):
    """The benchmark's layouts; each produces a different memory access pattern."""
    if layout == "transpose":
        return torch.randn(tuple(reversed(shape)), dtype=dtype, device=device).T
    if layout == "slice":
        full = torch.randn((shape[0], shape[1] * 2), dtype=dtype, device=device)
        return full[:, 1::2]
    if layout == "expanded":
        return torch.randn((1, shape[1]), dtype=dtype, device=device).expand(shape)
    inp = torch.randn(tuple(shape), dtype=dtype, device=device)
    if layout == "channels_last":
        inp = inp.to(memory_format=torch.channels_last)
    return inp


def build_inputs(binding, dtype, device):
    inp = _input(binding["shape"], binding["layout"], dtype, device)
    return (inp, binding["p"]), {}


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
