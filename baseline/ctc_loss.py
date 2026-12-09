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


"""NVIDIA native baseline for `ctc_loss`.

Mirrors benchmark/test_ctc_loss.py (CtcLossBenchmark, a GenericBenchmark):
    op_name  = "ctc_loss"
    torch_op = _ctc_loss_reference (`:26`)
    dtypes   = CTC_DTYPES = [torch.float32, torch.float16]
    shapes   = DEFAULT_SHAPES, (T, N, C, S)
    inputs   = ctc_loss_input_fn (`:71`), two cases per shape at the default
               bench level and three under COMPREHENSIVE

The generated shell resolved the wrong overload.  It took ATEN_OVERLOAD =
"ctc_loss.IntList", whose `input_lengths` / `target_lengths` are `int[]`, and
_recon then materialized the recorded length as a one-element list, so the
call died on `input_lengths must be of size batch_size`.  The benchmark passes
both lengths as int64 **tensors**, which dispatches aten::ctc_loss.Tensor.

float16 is gated, and not because of a missing kernel: _ctc_loss_reference
upcasts a half log_probs with .float(), calls F.ctc_loss and casts the result
back, because "ctc_loss_cuda" has no Half implementation.  Its float16 timing
is cast + fp32 operator + cast, so there is no single operator to publish for
that dtype.  On float32 the reference passes straight through and is one call.

native() is a Python wrapper carrying _ctc_loss_reference's parameter names,
including `reduction` as the string the benchmark passes, so baseline.py can
match this call by name.

The three cases per shape differ in ways describe() can see: the padded
targets are (N, S) and the concatenated ones are 1-D, and the two
concatenated cases differ in the `reduction` string.  So no two records of one
dtype collide.
"""

import json

import torch

OP_NAME = "ctc_loss"
DTYPES = [torch.float32, torch.float16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# CtcLossBenchmark.DEFAULT_SHAPES, (T, N, C, S).
_SHAPES = [
    (64, 4, 32, 16),
    (256, 16, 64, 48),
    (512, 32, 64, 48),
    (1024, 32, 128, 96),
]

# (target layout, reduction).  The third is COMPREHENSIVE-only; collecting it
# costs one record and removes a guess about the host's bench level.
_CASES = [
    ("padded", "mean"),
    ("concatenated", "mean"),
    ("concatenated", "sum"),
]

_REDUCTION = {"none": 0, "mean": 1, "sum": 2}


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.ctc_loss.Tensor
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::ctc_loss.Tensor is unavailable on this torch build"
        )
        return None

    def torch_ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction="mean",
        zero_infinity=False,
    ):
        return op(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            blank,
            _REDUCTION[reduction],
            zero_infinity,
        )

    return torch_ctc_loss


def grid():
    return [
        {"shape": list(shape), "layout": layout, "reduction": reduction}
        for shape in _SHAPES
        for layout, reduction in _CASES
    ]


def key_shape(binding):
    return json.dumps(binding, sort_keys=True)


def _make_targets(batch, max_target, classes, device, target_layout):
    """_make_targets (`:50`), verbatim in effect."""
    target_lengths = torch.empty(batch, device=device, dtype=torch.long)
    padded = torch.zeros(batch, max_target, device=device, dtype=torch.long)
    pieces = []
    for row in range(batch):
        length = max(1, max_target - (row % 5))
        target_lengths[row] = length
        values = (torch.arange(length, device=device, dtype=torch.long) + row) % (
            classes - 1
        )
        values = values + 1
        padded[row, :length] = values
        pieces.append(values)
    targets = padded if target_layout == "padded" else torch.cat(pieces)
    return targets, target_lengths


def build_inputs(binding, dtype, device):
    """ctc_loss_input_fn for one (shape, layout) pair."""
    t_steps, batch, classes, max_target = binding["shape"]
    raw = torch.randn(t_steps, batch, classes, dtype=torch.float32, device=device)
    log_probs = raw.log_softmax(-1).to(dtype)
    input_lengths = torch.full((batch,), t_steps, dtype=torch.long, device=device)
    targets, target_lengths = _make_targets(
        batch, max_target, classes, device, binding["layout"]
    )
    return (log_probs, targets, input_lengths, target_lengths), {
        "blank": 0,
        "reduction": binding["reduction"],
        "zero_infinity": False,
    }


def unsupported_reason(binding, dtype):
    if str(dtype) == "torch.float16":
        return (
            "the benchmark does not time one operator on float16: "
            "_ctc_loss_reference (test_ctc_loss.py:26) upcasts a half "
            "log_probs with .float(), calls F.ctc_loss and casts the result "
            'back, because "ctc_loss_cuda" has no Half implementation. Its '
            "float16 measurement is cast + fp32 operator + cast."
        )
    return None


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
