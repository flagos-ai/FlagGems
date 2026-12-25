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


"""NVIDIA native baseline for `adaptive_max_pool1d`.

Mirrors benchmark/test_adaptive_max_pool1d.py:
    torch_op    = torch.ops.aten.adaptive_max_pool1d
    shapes      = four (N, C, L) shapes
    output_size = L // 2, derived per shape
    dtypes      = the Benchmark default, consts.FLOAT_DTYPES (the benchmark
                  passes none)

This replaces a generated shell -- `install(globals(), 'adaptive_max_pool1d')`.  The
KernelGen snapshot in tools/_common_generator_data.json records this
benchmark only as "custom timing/run contract requires a dedicated adapter" and synthesizes no
contract, so nothing was ever collected and there are no recorded bindings to
reuse.  That refusal lives in the snapshot, not in tools/_common_generator.py,
so the grid is rebuilt from the benchmark instead.
"""

import torch

OP_NAME = "adaptive_max_pool1d"
ATEN_OVERLOAD = "adaptive_max_pool1d.default"
SCHEMA = "aten::adaptive_max_pool1d(Tensor self, int[1] output_size) -> (Tensor, Tensor)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_adaptive_max_pool1d.py: set_default_shapes
_SHAPES = [
    [8, 64, 128],
    [16, 128, 256],
    [32, 256, 512],
    [64, 512, 1024],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.adaptive_max_pool1d".split("."):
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
    shape = tuple(binding["shape"])
    inp = torch.randn(shape, dtype=dtype, device=device)
    # The benchmark halves the length; it passes a bare int, which the
    # int[1] schema accepts.
    output_size = shape[-1] // 2
    return (inp,), {"output_size": output_size}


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
