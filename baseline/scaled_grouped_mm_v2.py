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


"""NVIDIA native baseline for `scaled_grouped_mm_v2`.

Mirrors benchmark/test_scaled_grouped_mm_v2.py (ScaledGroupedMMV2Benchmark):
    op_name  = "scaled_grouped_mm_v2"   (set in __init__, `:71`)
    torch_op = torch._scaled_grouped_mm_v2
    dtypes   = [torch.float8_e4m3fn]
    shapes   = (groups, M_per_group, N, K), three at the default bench level
               plus two more under COMPREHENSIVE

The generated shell refused with "No exact benchmark entry found", which is a
parser artifact: op_name is assigned inside __init__ rather than at the
test_* call site, so the literal scan never sees it.  The entry exists
(`test_scaled_grouped_mm_v2_benchmark`, `:154`) and `torch_op` is already the
native operator, so there is a single standard interface to time.

All five shapes are collected.  A record for a shape the run never benchmarks
is simply never looked up -- baseline.py matches on config.inputs, not on the
shape key -- so covering COMPREHENSIVE costs two extra records and removes a
guess about which level the collection host runs at.

The m-varying (jagged-token) layout is what a MoE forward actually produces.
mat_b is built contiguous and then transposed, so its stride is not the
row-major one for its shape; build_inputs reproduces the transpose rather
than allocating the final shape directly, because describe() records stride
and the matcher compares it.

The benchmark gates itself on fp8 support (`_fp8_available`, `:44`): CUDA
compute capability 8.9 or newer.  The collection host is H800 (sm90), so the
gate passes and no unsupported_reason is needed.  On an older device the
benchmark skips itself and never looks the record up.
"""

import torch

OP_NAME = "scaled_grouped_mm_v2"
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_E4M3 = getattr(torch, "float8_e4m3fn", None)
DTYPES = [] if _E4M3 is None else [_E4M3]

# set_shapes + set_more_shapes: (groups, M_per_group, N_per_group, K).
_SHAPES = [
    (4, 64, 128, 128),
    (8, 128, 256, 256),
    (16, 256, 512, 512),
    (16, 512, 1024, 1024),
    (32, 256, 2048, 1024),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = getattr(torch, "_scaled_grouped_mm_v2", None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch._scaled_grouped_mm_v2 is unavailable on this torch build; the "
            "benchmark's own _native_benchmark_available probe tests the same name"
        )
        return None
    return op


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    """get_input_iter for one shape (`:96`)."""
    groups, m_per_group, n_per_group, k_size = binding["shape"]

    mat_a = torch.randn(groups * m_per_group, k_size, device=device)
    mat_a = (mat_a * 0.25).to(dtype)

    mat_b = torch.randn(groups, n_per_group, k_size, device=device)
    mat_b = (mat_b * 0.25).to(dtype).transpose(-2, -1)

    offs = torch.arange(1, groups + 1, dtype=torch.int32, device=device) * m_per_group

    scale_a = torch.linspace(0.75, 1.25, groups * m_per_group, device=device)
    scale_b = torch.linspace(1.25, 0.75, groups * n_per_group, device=device).reshape(
        groups, n_per_group
    )

    args = (
        mat_a,
        mat_b,
        [scale_a],
        [1],
        [0],
        [scale_b],
        [1],
        [0],
        offs,
        None,
        torch.bfloat16,
        [],
        False,
    )
    return args, {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
