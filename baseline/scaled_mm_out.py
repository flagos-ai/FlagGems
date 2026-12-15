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


"""NVIDIA native baseline for `scaled_mm_out`.

Mirrors benchmark/test_scaled_mm.py (ScaledMMBenchmark):
    op_name  = "scaled_mm_out"
    torch_op = torch.ops.aten._scaled_mm.out
    dtypes   = the FP8 dtypes appearing as the first element of a case
    shapes   = CORE_SHAPES, (M, N, K)
    inputs   = make_inputs(case, shape) from tests/test_scaled_mm.py, plus
               out=empty((M, N), dtype=out_dtype or a_dtype)

The generated shell refused with "No exact benchmark entry found": the class
computes its own name in __init__ --

    op_name = "scaled_mm_out" if use_out else "scaled_mm"
    op = torch.ops.aten._scaled_mm.out if use_out else torch._scaled_mm

-- so there is no op_name literal for the AST scan to find.  The operator
itself is a single standard interface, and ScaledMMBenchmark measures through
base.Benchmark._measure_input, which does consult a published baseline, so the
data is used.

A case is (a_dtype, b_dtype, out_dtype, scaling_mode, has_bias), the product of
the FP8 dtypes with the five CONFIGS entries.  a_dtype is the collector's dtype
axis and the remaining four fields are in the grid.

Only float8_e4m3fn and float8_e5m2 are collected.  cases() also pairs
float8_e4m3fnuz and float8_e5m2fnuz, but those are the ROCm FP8 encodings:
tests/test_scaled_mm.py gates every case behind a dtype_reason device probe and
_scaled_mm rejects them on CUDA, so the benchmark skips those rows on this host
and no baseline of them would ever be looked up.

cuBLAS will not multiply two float8_e5m2 matrices -- at least one operand has
to be e4m3.  The benchmark never hits this because tests/test_scaled_mm.py
probes every case with native_reason before running it, and skips the rows the
device rejects.  A collector module has no such probe, so the pair is gated in
unsupported_reason instead: without it the whole operator aborts on the first
e5m2 x e5m2 case ("Multiplication of two Float8_e5m2 matrices is not
supported", run 48219196084) and every record collected before it is lost.

make_inputs is reproduced below rather than imported, because the collector
blocks the repository import it lives behind.  Its details matter to the
measurement and to the key:
  - the operands are drawn from a local CPU generator seeded at 2026, so the
    numbers do not depend on the global RNG state;
  - layout="column" makes b column-major via .t().contiguous().t(), which the
    recorded stride carries, and which is the layout cuBLAS wants;
  - "scalar" scaling passes one-element scales, "rowwise" passes [M, 1] and
    [1, N], so the scaling mode is visible in the record;
  - out_dtype distinguishes the two bias-free cases from each other -- it is
    torch.float32 in one and None in the other, and nothing else about those
    two calls differs.
"""

import torch

OP_NAME = "scaled_mm_out"
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
USE_OUT = True

# tests/test_scaled_mm.py FP8_NAMES, less the two ROCm encodings; see docstring.
_FP8_NAMES = ("float8_e4m3fn", "float8_e5m2")
_FP8_DTYPES = [getattr(torch, name) for name in _FP8_NAMES if hasattr(torch, name)]

# tests/test_scaled_mm.py CONFIGS: (output dtype, scaling scheme, bias).
_CONFIGS = (
    (torch.float16, "scalar", True),
    (torch.bfloat16, "scalar", True),
    (torch.float32, "scalar", False),
    (torch.bfloat16, "rowwise", True),
    (None, "scalar", False),
)

# benchmark/test_scaled_mm.py CORE_SHAPES, (M, N, K).
_SHAPES = [(16, 16, 16), (128, 128, 128), (512, 512, 512)]

DTYPES = list(_FP8_DTYPES)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._scaled_mm.out
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    out = []
    for b_dtype in _FP8_DTYPES:
        for out_dtype, mode, has_bias in _CONFIGS:
            for shape in _SHAPES:
                out.append(
                    {
                        "shape": list(shape),
                        "b_dtype": str(b_dtype),
                        "out_dtype": None if out_dtype is None else str(out_dtype),
                        "mode": mode,
                        "has_bias": has_bias,
                    }
                )
    return out


def key_shape(binding):
    import json

    return json.dumps(
        {
            "shape": binding["shape"],
            "b_dtype": binding["b_dtype"],
            "out_dtype": binding["out_dtype"],
            "mode": binding["mode"],
            "has_bias": binding["has_bias"],
        },
        sort_keys=True,
    )


def _dtype_of(name):
    return None if name is None else getattr(torch, name.split(".")[-1])


def build_inputs(binding, dtype, device):
    """tests/test_scaled_mm.py::make_inputs with layout="column", fast=False
    and scale_result=None, which is how the benchmark calls it."""
    a_dtype = dtype
    b_dtype = _dtype_of(binding["b_dtype"])
    out_dtype = _dtype_of(binding["out_dtype"])
    mode = binding["mode"]
    m, n, k = binding["shape"]

    # Seed locally, without changing the application's global RNG state.
    gen = torch.Generator().manual_seed(2026)
    a = (torch.randn((m, k), generator=gen) * 0.25).to(a_dtype).to(device)
    b = (torch.randn((k, n), generator=gen) * 0.25).to(b_dtype)
    b = b.t().contiguous().t()
    b = b.to(device)
    if mode == "scalar":
        scale_a = torch.tensor([0.75], device=device)
        scale_b = torch.tensor([1.25], device=device)
    else:
        scale_a = torch.linspace(0.5, 1.0, m).reshape(m, 1).to(device)
        scale_b = torch.linspace(1.0, 1.5, n).reshape(1, n).to(device)
    bias = None
    if binding["has_bias"]:
        bias = (torch.randn((n,), generator=gen) * 0.1).to(out_dtype).to(device)

    kwargs = {
        "bias": bias,
        "scale_result": None,
        "out_dtype": out_dtype,
        "use_fast_accum": False,
    }
    if USE_OUT:
        kwargs["out"] = torch.empty((m, n), dtype=out_dtype or a_dtype, device=device)
    return (a, b, scale_a, scale_b), kwargs


def unsupported_reason(binding, dtype):
    """cuBLAS FP8 matmul needs at least one e4m3 operand.

    e5m2 x e5m2 raises "Multiplication of two Float8_e5m2 matrices is not
    supported", which would abort the whole operator rather than one record.
    The benchmark skips these rows through its own native_reason probe, so no
    lookup of them is ever made.
    """
    e5m2 = getattr(torch, "float8_e5m2", None)
    if e5m2 is None:
        return None
    if dtype is e5m2 and binding["b_dtype"] == str(e5m2):
        return (
            "cuBLAS does not support multiplying two float8_e5m2 matrices; at "
            "least one operand must be e4m3, and the benchmark's native_reason "
            "probe skips this case on every device."
        )
    return None


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    Both overloads are C-implemented and expose only (*args, **kwargs) to
    inspect, so the envelope form is what baseline.py matches on.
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
