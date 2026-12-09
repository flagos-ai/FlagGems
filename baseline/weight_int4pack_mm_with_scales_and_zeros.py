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


"""NVIDIA native baseline for `weight_int4pack_mm_with_scales_and_zeros`.

Mirrors benchmark/test_weight_int4pack_mm_with_scales_and_zeros.py
(WeightInt4packMmWithScalesAndZerosBenchmark):
    op_name  = "weight_int4pack_mm_with_scales_and_zeros"
    torch_op = _naive_dequant_mm
    gems_op  = aten::_weight_int4pack_mm_with_scales_and_zeros under use_gems
    dtypes   = consts.FLOAT_DTYPES
    shapes   = MM_SHAPES x QGROUP_SIZES, keeping K % qGroupSize == 0

The generated shell refused on "custom timing/run contract requires a
dedicated adapter", which describes the benchmark, not the operator.  The
operator exists: conf/operators.yaml declares `for:
['_weight_int4pack_mm_with_scales_and_zeros']` and the benchmark itself calls
torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros at
test_weight_int4pack_mm_with_scales_and_zeros.py:52.  So there is a single
standard interface to time, and this module times it.

Run 48254122255 settled what the benchmark could only hint at: the operator
has no CUDA kernel in this torch build.  The pre-check failed with

    Could not run 'aten::_weight_int4pack_mm_with_scales_and_zeros' with
    arguments from the 'CUDA' backend

That is why the benchmark's `torch_op` is _naive_dequant_mm, a Python loop
that unpacks the int4 bytes row by row, dequantizes to fp32 and calls
torch.mm: there is no native kernel to compare against, so the author wrote a
reference by hand.  FlagGems supplies the kernel; stock torch registers only
the schema.  conf/operators.yaml labels it KernelGen for the same reason.

So this operator belongs with linear_backward and quantized_batch_norm: the
name resolves, the schema exists, and the host still has nothing to time.
native() returns None.

The grid and inputs below are kept so that only native() has to change if a
later torch build ships the CUDA kernel.  They are the benchmark's own
(_input_fn, `:125`), with the int4 packing loop replaced by strided indexing
-- that loop is pure input construction.

The benchmark also overrides run() (`:70`) and calls self.get_latency
directly, so it never reaches base.Benchmark._measure_input and never calls
_capture_external_baseline / _apply_external_baseline (base.py:1005,
base.py:1053).  Both things would have to change before a record here could
be read: the override removed, and `torch_op` pointed at the aten operator
instead of the Python loop.
"""

import torch

OP_NAME = "weight_int4pack_mm_with_scales_and_zeros"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::_weight_int4pack_mm_with_scales_and_zeros has no CUDA kernel in this "
    "torch build -- run 48254122255 pre-check: Could not run it with arguments "
    "from the 'CUDA' backend. FlagGems supplies the kernel; stock torch registers "
    "only the schema, which is why the benchmark compares against a hand-written "
    "Python dequantize-then-mm reference rather than a native call."
)

# MM_SHAPES, (M, K, N) with K even and K % qGroupSize == 0.
_SHAPES = [
    (4, 16, 8),
    (8, 32, 16),
    (4, 64, 16),
    (8, 128, 32),
]

_QGROUP_SIZES = (2, 4, 8, 16)


def native():
    # The schema resolves but the CUDA backend has no kernel; see
    # NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    out = []
    for shape in _SHAPES:
        for q in _QGROUP_SIZES:
            if shape[1] % q != 0:
                continue
            out.append({"shape": list(shape), "qGroupSize": q})
    return out


def key_shape(binding):
    import json

    return json.dumps(
        {"shape": binding["shape"], "qGroupSize": binding["qGroupSize"]},
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    """_input_fn for one (shape, qGroupSize) pair."""
    M, K, N = binding["shape"]
    q = binding["qGroupSize"]
    k_half = K // 2

    A = torch.randn((M, K), dtype=dtype, device=device) * 0.1

    # The benchmark packs two int4 nibbles per byte with a Python loop over K;
    # this is the same layout built with strided indexing.
    w_int32 = torch.randint(0, 16, (K, N), dtype=torch.int32, device=device)
    low = w_int32[0::2, :] & 0xF
    high = w_int32[1::2, :] & 0xF
    mat2 = ((high << 4) | low).to(torch.uint8).t().contiguous()
    assert mat2.shape == (N, k_half)

    groups = K // q
    qScale = torch.randn((groups, N), dtype=dtype, device=device).abs() + 0.01
    qZeros = torch.randn((groups, N), dtype=dtype, device=device) * 2.0
    return (A, mat2, q, qScale, qZeros), {}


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
