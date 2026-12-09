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


"""NVIDIA native baseline for `sparse_semi_structured_mm`.

Mirrors benchmark/test_sparse_semi_structured_mm.py
(SparseSemiStructuredMMBenchmark):
    op_name  = "sparse_semi_structured_mm"
    torch_op = _AtenSparseMMAdapter(), which calls
               torch.ops.aten._sparse_semi_structured_mm(packed, meta,
               permuted_mat2)
    dtypes   = consts.FLOAT_DTYPES
    shapes   = SPARSE_SEMI_STRUCTURED_MM_SHAPES, (M, N) with K fixed at 128

The adapter is a single aten call -- the CUTLASS packing happens in
get_input_iter, outside the timed section -- so the no-stitching rule is not
what blocks this one.  The host is.

The benchmark skips itself unless the device's compute capability major version
is exactly 8:

    _ATEN_CC_SUPPORTED = (
        flag_gems.device == "cuda"
        and torch.cuda.is_available()
        and get_device_capability()[0] == 8
    )

with the reason "aten::_sparse_semi_structured_mm CUDA kernel only supports
compute capability 8.x".  The collection host is an H800, sm90, so the aten
kernel does not exist there: there is nothing to profile, and the benchmark
would not look up a baseline either because it never runs.  Collecting this
needs an sm80-class host (A100, A10), not a change to this module.

The shapes and inputs are kept so that only native() has to change if the
baseline is ever collected on such a host.
"""

import torch

OP_NAME = "sparse_semi_structured_mm"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::_sparse_semi_structured_mm has a CUDA kernel only for compute "
    "capability 8.x, and the benchmark skips itself on anything else; the "
    "collection host is sm90, so the operator cannot be timed there."
)

# SPARSE_SEMI_STRUCTURED_MM_SHAPES, (M, N); K is 4 * K4 with K4 = 32.
_SHAPES = [(64, 64), (128, 128), (256, 128), (512, 512)]
_K4 = 32


def native():
    # sm8.x-only aten kernel; see NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    raise RuntimeError(NATIVE_UNAVAILABLE_REASON)


def config(binding, dtype):
    m, n = binding["shape"]
    k = 4 * _K4
    dt = str(dtype)
    return {
        "inputs": {
            "args": [
                {"shape": [m, k], "dtype": dt},
                {"shape": [m, _K4], "dtype": "torch.bool"},
                {"shape": [k, n], "dtype": dt},
            ],
            "kwargs": {},
        },
        "dims": {"M": m, "N": n, "K": k},
    }
