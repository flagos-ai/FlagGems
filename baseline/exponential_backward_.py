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


"""NVIDIA native baseline for `exponential_backward_`.

Mirrors benchmark/test_exponential_.py (base.GenericBenchmark,
test_exponential_backward_):
    op_name     = "exponential_backward_"
    torch_op    = lambda x: x.clone().exponential_()
    gems_op     = lambda x: flag_gems.exponential_(x.clone())
    dtypes      = consts.FLOAT_DTYPES
    is_backward = True
    inputs      = _backward_input_fn, one empty(shape).clone() per shape

The generated shell refused with "No exact benchmark entry found", which is
not the real reason: the entry exists and so does the operator.
conf/operators.yaml declares `for: ['exponential_']` and aten::exponential_
is registered, so unlike amin_ or scaled_softmax_forward next to it there is
a single standard interface here.

What is worth recording is that the benchmark's timed closure is not just the
operator.  Both legs clone inside it:

    torch_op = lambda x: x.clone().exponential_()
    gems_op  = lambda x: flag_gems.exponential_(x.clone())

The clone is deliberate -- exponential_ writes in place and base.py reuses one
`args` for both legs, so without it the second leg would sample from an
operand the first had overwritten.

The collector does not need the clone and does not include it.
_build_profile_script_ops rebuilds inputs from build_inputs before the
sampled call and wraps exactly one call in the "kiro_target" NVTX range, so
each measured call gets a freshly allocated tensor and ncu attributes only
the kernels inside the range.  The published number is therefore
aten::exponential_ alone, narrower than the benchmark's own native leg, which
charges itself a device-to-device copy as well.

native() calls `detach()` before the operator.  base.py sets
requires_grad_(True) in place on floating arguments of an is_backward
benchmark, and an in-place write to a leaf that requires grad raises; detach
returns a view and launches no kernel, so it does not enter the measurement.
config() still records requires_grad=True, because that is what the benchmark
passes and what the matcher compares.

The shapes come from core_shapes.yaml's generic `Benchmark:` list -- op_name
"exponential_backward_" has no key of its own and GenericBenchmark's MRO
falls through to it -- after the is_backward filter drops everything above
MAX_BACKWARD_ELEMENTS (2**27), which removes the two billion-element entries.
base.py leaves op_name alone because it already contains "_backward".
"""

import torch

OP_NAME = "exponential_backward_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
# False although aten::exponential_ writes in place: with IS_INPLACE the
# collector's _measure_latency snapshots the inputs and restores them
# between repeats with tensor.copy_(initial), which raises on this
# operand -- base.py gives the is_backward float argument
# requires_grad=True and it is a leaf. Nothing needs restoring anyway:
# _build_profile_script_ops rebuilds inputs before the sampled call, and
# the operator refills the tensor with fresh samples every time, so a
# repeat costs the same whatever the previous contents were.
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# core_shapes.yaml `Benchmark:` after the is_backward MAX_BACKWARD_ELEMENTS
# (2**27) filter drops [1073741824] and [1024, 1024, 1024].
_SHAPES = [
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.exponential_.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "aten::exponential_ is unavailable on this torch build"
        )
        return None

    def torch_exponential_(x):
        # detach() is a view and launches no kernel; it is here only because
        # the argument arrives with requires_grad=True and an in-place write
        # to a leaf requiring grad raises.
        return op(x.detach())

    return torch_exponential_


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # _backward_input_fn, then base.py's in-place requires_grad_ for a
    # floating argument of an is_backward benchmark.
    inp = torch.empty(shape, dtype=dtype, device=device).clone()
    inp.requires_grad_(True)
    return (inp,), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
