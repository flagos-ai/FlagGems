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


"""NVIDIA native baseline for `convert_weight_to_int4pack`.

Mirrors benchmark/test_convert_weight_to_int4pack.py (ConvertWeightBenchmark):
    op_name  = "convert_weight_to_int4pack"
    torch_op = torch._convert_weight_to_int4pack
    gems_op  = flag_gems._convert_weight_to_int4pack
    dtypes   = [torch.uint8]
    shapes   = CONVERT_WEIGHT_SHAPES x INNER_K_TILES

The generated shell refused on "custom timing/run contract requires a
dedicated adapter".  That is about the benchmark's `run()`, not the operator:
`torch_op` here is already the native aten op, so the timed native unit and
this module's `native()` are the same single interface.

What the override costs is only the consumption side.  The benchmark's
`run()` (`:140` onward) calls self._run_metric directly and never reaches
base.Benchmark._measure_input, so _capture_external_baseline /
_apply_external_baseline (base.py:1005, base.py:1053) never fire and the
record stays inert until that override is removed.  No other change is needed
when it is: `torch_op` is already correct.

The native and gems legs deliberately take different input formats
(_convert_weight_input_fn, `:27`): aten takes uint8 [n, k/2] with two int4
values per byte, FlagGems takes int32 [n, k] with one per element.  Only the
native leg is collected here, so build_inputs produces the uint8 form, which
is also why DTYPES is [uint8] and not a float list.
"""

import torch

OP_NAME = "convert_weight_to_int4pack"
DTYPES = [torch.uint8]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# CONVERT_WEIGHT_SHAPES, (n, k_half).  aten requires n % 8 == 0 and
# k = k_half * 2 divisible by innerKTiles * 16; every pair below satisfies it
# for innerKTiles in {2, 4, 8}.
_SHAPES = [
    (16, 64),
    (16, 128),
    (32, 128),
    (64, 256),
]

_INNER_K_TILES = (2, 4, 8)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = getattr(torch, "_convert_weight_to_int4pack", None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch._convert_weight_to_int4pack is unavailable on this torch build"
        )
        return None

    def torch_convert_weight_to_int4pack(weight, innerKTiles):
        return op(weight, innerKTiles)

    return torch_convert_weight_to_int4pack


def grid():
    return [
        {"shape": list(shape), "innerKTiles": tiles}
        for shape in _SHAPES
        for tiles in _INNER_K_TILES
    ]


def key_shape(binding):
    import json

    return json.dumps(
        {"shape": binding["shape"], "innerKTiles": binding["innerKTiles"]},
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    """The native half of _convert_weight_input_fn.

    One logical int4 weight [n, k] packed into uint8 [n, k/2], low nibble
    first.  dtype is uint8 for every binding; it is an argument only because
    the contract requires the signature.
    """
    n, k_half = binding["shape"]
    k = k_half * 2
    int4 = torch.randint(0, 16, (n, k), dtype=torch.int32, device=device)
    weight = ((int4[:, 1::2] << 4) | int4[:, 0::2]).to(dtype)
    return (weight, binding["innerKTiles"]), {}


def config(binding, dtype):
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
