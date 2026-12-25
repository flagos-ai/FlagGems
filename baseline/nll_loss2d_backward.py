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


"""NVIDIA native baseline for `nll_loss2d_backward`.

Mirrors benchmark/test_nll_loss2d.py:
    op_name  = "nll_loss2d_backward"
    torch_op = torch.nn.functional.nll_loss   (the FORWARD, is_backward=True)
    dtypes   = consts.FLOAT_DTYPES

The benchmark records the forward call and times the backward, so the operator
to measure is the one autograd dispatches to.  A dispatch trace settles which
one that is: a 2-D input goes to aten::nll_loss_backward, and every higher rank
goes to aten::nll_loss2d_backward, after a view that costs nothing.

Every shape in this grid is 4-D, so the whole grid is one operator.

nll_loss2d_backward needs `total_weight`, which only the forward produces, and
a grad_output shaped like the forward's output.  Both are built in build_inputs
and so stay outside the timed call and outside the NCU profile.  `reduction` is
the integer enum (1 = Mean), which is what the functional default "mean" means
at the aten boundary, and `ignore_index` is its -100 default.

The grid is the one its published forward twin, `nll_loss2d_forward`, uses:
the two benchmarks share nll_loss_input_fn, so a record keyed by one of these
shapes describes the same call on both sides.

The target is drawn from randint(0, shape[-1]) -- the benchmark bounds it by
the last dimension rather than by the class count, which is legal here only
because shape[-1] (8) is smaller than C.
"""

import math

import torch

OP_NAME = "nll_loss2d_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
SCHEMA = "aten::nll_loss2d_backward(Tensor grad_output, Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index, Tensor total_weight) -> Tensor"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_REDUCTION_MEAN = 1
_IGNORE_INDEX = -100

_SHAPES = [
    [64, 64, 4, 8],
    [256, 256, 4, 8],
    [1024, 1024, 4, 8],
    [4096, 4096, 4, 8],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.nll_loss2d_backward.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def _target_shape(shape):
    target_shape = list(shape)
    del target_shape[1]
    return target_shape


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = torch.randn(shape, dtype=dtype, device=device)
    target = torch.randint(
        0, shape[-1], tuple(_target_shape(shape)), dtype=torch.long, device=device
    )
    # aten::nll_loss_nd reshapes anything that is not already 4-D before it
    # reaches this kernel; reproduce that view so the kernel sees what autograd
    # would hand it.
    if inp.dim() != 4:
        batch, channels = shape[0], shape[1]
        inp = inp.contiguous().view(batch, channels, 1, -1)
        target = target.contiguous().view(batch, 1, -1)
    output, total_weight = torch.ops.aten.nll_loss2d_forward(
        inp, target, None, _REDUCTION_MEAN, _IGNORE_INDEX
    )
    grad_output = torch.randn_like(output)
    return (
        grad_output,
        inp,
        target,
        None,
        _REDUCTION_MEAN,
        _IGNORE_INDEX,
        total_weight,
    ), {}


def config(binding, dtype):
    # The call the benchmark records: the forward arguments, with requires_grad
    # set on the input by base.py and the target left as int64.
    shape = list(binding["shape"])
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": str(dtype), "requires_grad": True},
                {"shape": _target_shape(shape), "dtype": "torch.int64"},
            ],
            "kwargs": {},
        },
        "dims": {
            "shape": shape,
            "C": shape[1],
            "target_shape": _target_shape(shape),
            "numel": math.prod(shape),
            "reduction": "mean",
        },
    }
