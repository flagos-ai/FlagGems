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

"""NVIDIA native baseline for `fused_adam`.

Mirrors benchmark/test_fused_adam.py:
    op_name  = "fused_adam"
    dtypes   = float32 only (the fused kernel's optimizer-state precision)
    inputs   = (param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step)

NOTE ON WHAT THIS MEASURES.  The benchmark's own reference is not the fused
operator: `torch_op` there hand-writes the Adam update out of plain pointwise
ops, so that its gems kernel is compared against an UNFUSED baseline.  This
module deliberately records `aten::_fused_adam` instead, as the native
baseline, which is the faster fused kernel.  The number here is therefore not
the number the benchmark compares against -- read it as "what the native fused
kernel costs", not as the benchmark's reference latency.

aten takes tensor lists; the benchmark passes bare tensors, one parameter each.
native() keeps the benchmark's signature -- base.py binds it to key the
lookup -- and wraps each tensor in a single-element list from inside.  The
hyperparameters are the ones the benchmark's own gems_op passes.
"""

import torch

OP_NAME = "fused_adam"
DTYPES = [torch.float32]
IS_INPLACE = False

# The hyperparameters benchmark/test_fused_adam.py passes to flag_gems._fused_adam.
_LR = 0.001
_BETA1 = 0.9
_BETA2 = 0.999
_WEIGHT_DECAY = 0.0
_EPS = 1e-8
_AMSGRAD = False
_MAXIMIZE = False

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [256, 256],
    [512, 512],
    [1024, 256],
    [2048, 512],
    [4096, 256],
    [65536],
]


def _fused_adam(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step):
    """The benchmark's signature, calling aten::_fused_adam directly."""
    return torch.ops.aten._fused_adam.default(
        [param],
        [grad],
        [exp_avg],
        [exp_avg_sq],
        # aten asserts max_exp_avg_sqs is empty unless amsgrad is set, so the
        # recorded tensor is deliberately not forwarded: the fused kernel does
        # not read it at amsgrad=False.  It stays in the signature because the
        # benchmark passes it, and the lookup key is built from that call.
        [max_exp_avg_sq] if _AMSGRAD else [],
        [state_step],
        lr=_LR,
        beta1=_BETA1,
        beta2=_BETA2,
        weight_decay=_WEIGHT_DECAY,
        eps=_EPS,
        amsgrad=_AMSGRAD,
        maximize=_MAXIMIZE,
    )


def native():
    if getattr(torch.ops.aten, "_fused_adam", None) is None:
        return None
    return _fused_adam


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # The benchmark's own input expressions, including the zeroed optimizer
    # state and the long step counter.
    param = torch.randn(shape, dtype=dtype, device=device)
    grad = torch.randn(shape, dtype=dtype, device=device)
    exp_avg = torch.zeros(shape, dtype=dtype, device=device)
    exp_avg_sq = torch.zeros(shape, dtype=dtype, device=device)
    max_exp_avg_sq = torch.zeros(shape, dtype=dtype, device=device)
    state_step = torch.tensor([1], dtype=torch.long, device=device)
    return (param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step), {}


def config(binding, dtype):
    # The call the benchmark records: five same-shape tensors and the step.
    shape = list(binding["shape"])
    same = {"shape": shape, "dtype": str(dtype)}
    return {
        "inputs": {
            "args": [
                dict(same),
                dict(same),
                dict(same),
                dict(same),
                dict(same),
                {"shape": [1], "dtype": "torch.int64"},
            ],
            "kwargs": {},
        },
    }
