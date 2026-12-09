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

"""NVIDIA native baseline for `transpose_copy`.

Mirrors benchmark/test_transpose_copy.py (TransposeCopyBenchmark):
    op_name  = "transpose_copy"
    torch_op = torch.ops.aten.transpose_copy.int
    shapes   = TRANSPOSE_COPY_CASES, (shape, dim0, dim1, non_contiguous)
    dtypes   = consts.FLOAT_DTYPES + consts.FP8_DTYPES (test_transpose_copy)
               plus complex32/complex64/complex128, which
               test_transpose_copy_complex sweeps under the SAME op_name

The generated shell failed with `"random_update_from_to" not implemented for
'Float8_e4m3fn'`: it filled its input with `random_`, which has no fp8 kernel.
The benchmark never fills the input -- `get_input_iter` uses
`torch.empty(...)`, because a copy's timing does not depend on the values --
so this module does the same and the fp8 cases go through.

`non_contiguous` is the sixth case: the benchmark allocates twice the leading
dimension and slices `[::2]`, so the input is a stride-2 view.  That stride is
part of the recorded identity, so it is reproduced exactly rather than
materialized.

Both tests share `op_name="transpose_copy"`, so the complex dtypes belong to
the same operator and are swept here.  complex32 `transpose_copy` is probed
per dtype the way `_complex_benchmark_params` probes it, and a host without
the kernel reports it as unsupported instead of failing the whole operator.
"""

import json

import torch

OP_NAME = "transpose_copy"
ATEN_OVERLOAD = "transpose_copy.int"
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# FLOAT_DTYPES, then the fp8 dtype consts.get_fp8_dtype() picks on sm90+
# (float8_e4m3fn; sm80 gets float8_e5m2, which this list also covers), then the
# three complex dtypes from test_transpose_copy_complex.  float32 is first so
# the collector's single-dtype pre-flight probe uses a dtype every host has.
DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.complex32,
    torch.complex64,
    torch.complex128,
]

# TRANSPOSE_COPY_CASES: (shape, dim0, dim1, non_contiguous).
_CASES = [
    ((64, 128), 0, 1, False),
    ((256, 512), 0, -1, False),
    ((64, 128, 256), 0, 2, False),
    ((8, 16, 32, 64), 1, -1, False),
    ((256, 512), 0, 0, False),
    ((128, 256, 64), 0, -1, True),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.transpose_copy.int
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op


def grid():
    return [
        {
            "shape": list(shape),
            "dim0": dim0,
            "dim1": dim1,
            "non_contiguous": non_contiguous,
        }
        for shape, dim0, dim1, non_contiguous in _CASES
    ]


def key_shape(binding):
    """Two cases share the shape (256, 512), so the key carries the dims too."""
    return json.dumps(
        {
            "shape": list(binding["shape"]),
            "dim0": binding["dim0"],
            "dim1": binding["dim1"],
            "non_contiguous": binding["non_contiguous"],
        },
        sort_keys=True,
    )


def unsupported_reason(binding, dtype):
    """Probe the dtype the way `_complex_benchmark_params` probes it.

    `torch.empty` accepts every dtype in DTYPES, but a given host need not have
    a `transpose_copy` kernel for all of them (complex32 is the usual gap, and
    only one of the two fp8 dtypes matches a given compute capability).  Report
    the gap for that dtype instead of failing the operator.
    """
    try:
        probe = torch.empty((2, 3), dtype=dtype, device="cuda")
        torch.ops.aten.transpose_copy.int(probe, 0, 1)
    except (NotImplementedError, RuntimeError, TypeError) as error:
        return "native aten::transpose_copy.int rejects %s: %s" % (dtype, error)
    return None


def build_inputs(binding, dtype, device):
    shape = tuple(int(d) for d in binding["shape"])
    if binding["non_contiguous"]:
        # get_input_iter: twice the leading dimension, then a [::2] view.
        base_shape = (shape[0] * 2, *shape[1:])
        inp = torch.empty(base_shape, dtype=dtype, device=device)[::2]
    else:
        inp = torch.empty(shape, dtype=dtype, device=device)
    return (inp, binding["dim0"], binding["dim1"]), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {
            "shape": list(binding["shape"]),
            "dim0": binding["dim0"],
            "dim1": binding["dim1"],
            "non_contiguous": binding["non_contiguous"],
        },
    }
