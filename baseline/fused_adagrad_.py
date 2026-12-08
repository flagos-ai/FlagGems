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

"""NVIDIA native baseline for `fused_adagrad_`.

Mirrors benchmark/test_fused_adagrad_.py:
    op_name  = "fused_adagrad_"
    torch_op = torch_op(param, grad, state_sum, state_step)
    dtypes   = float32 only (the fused kernel's optimizer-state precision)
    inputs   = (param, grad, state_sum, state_step)

Unlike fused_adam, the benchmark's reference here already IS the native fused
operator: its `torch_op` calls `torch._fused_adagrad_` and returns param.  So
this module measures the same thing the benchmark compares against.

aten takes tensor lists; the benchmark passes bare tensors, one parameter each.
native() keeps the benchmark's signature -- base.py binds it to key the
lookup -- and wraps each tensor in a single-element list from inside.  The
hyperparameters are the benchmark's own module-level constants.
"""

import torch

OP_NAME = "fused_adagrad_"
DTYPES = [torch.float32]
# The overload updates param, grad, state_sum and state_step in place.
IS_INPLACE = True

# The constants benchmark/test_fused_adagrad_.py defines.
_LR = 0.01
_LR_DECAY = 0.0
_WEIGHT_DECAY = 0.0
_EPS = 1e-10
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


def _fused_adagrad_(param, grad, state_sum, state_step):
    """The benchmark's signature, calling aten::_fused_adagrad_ directly."""
    torch.ops.aten._fused_adagrad_.default(
        [param],
        [grad],
        [state_sum],
        [state_step],
        lr=_LR,
        lr_decay=_LR_DECAY,
        weight_decay=_WEIGHT_DECAY,
        eps=_EPS,
        maximize=_MAXIMIZE,
    )
    return param


def native():
    if getattr(torch.ops.aten, "_fused_adagrad_", None) is None:
        return None
    return _fused_adagrad_


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # The benchmark's own input expressions; the step counter is float32 here,
    # not the long one fused_adam uses.
    param = torch.randn(shape, dtype=dtype, device=device)
    grad = torch.randn(shape, dtype=dtype, device=device)
    state_sum = torch.zeros(shape, dtype=dtype, device=device)
    state_step = torch.tensor([3.0], dtype=torch.float32, device=device)
    return (param, grad, state_sum, state_step), {}


def config(binding, dtype):
    # The call the benchmark records: three same-shape tensors and the step.
    shape = list(binding["shape"])
    same = {"shape": shape, "dtype": str(dtype)}
    return {
        "inputs": {
            "args": [
                dict(same),
                dict(same),
                dict(same),
                {"shape": [1], "dtype": "torch.float32"},
            ],
            "kwargs": {},
        },
    }
