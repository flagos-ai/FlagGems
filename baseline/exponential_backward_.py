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
not the real reason: this entry does exist, and the operator behind it exists
too.  conf/operators.yaml declares `for: ['exponential_']`, and
aten::exponential_ is registered.  So unlike amin_ or scaled_softmax_forward
next to it, there is nothing missing from torch here.

What blocks it is the timed unit.  Both legs clone inside the closure that is
being timed, so neither measures one operator:

    torch_op = lambda x: x.clone().exponential_()
    gems_op  = lambda x: flag_gems.exponential_(x.clone())

The clone is not incidental.  exponential_ writes in place, and base.py reuses
the same args for the baseline and the candidate, so without it the second leg
would sample from an operand the first leg had already overwritten.  This is
the same shape of problem as cudnn_rnn_flatten_weight, which clones its
weights every iteration to keep the operator off its no-op fast path: the
number is clone + operator, not operator.

Timing bare aten::exponential_ here would publish a number smaller than what
the benchmark measures on its own native leg, and comparing it against a
gems number that does include the clone would bias every speedup.  Putting the
clone inside native() instead would make the baseline faithful but would be
input construction inside the timed call, which the collection flow excludes
for the same reason.  Either way it is not a single-operator baseline, so
native() returns None.

The shapes and inputs are kept so that only native() has to change if the
benchmark ever moves the clone out of the timed section.  They come from
core_shapes.yaml's generic `Benchmark:` list -- op_name "exponential_backward_"
has no key of its own and GenericBenchmark's MRO falls through to it -- after
the is_backward filter drops everything above MAX_BACKWARD_ELEMENTS (2**27),
which removes the two billion-element entries.  base.py leaves op_name alone
because it already contains "_backward".
"""

import torch

OP_NAME = "exponential_backward_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::exponential_ exists, but the benchmark times x.clone().exponential_() "
    "on the native leg and flag_gems.exponential_(x.clone()) on the candidate "
    "leg: the clone is inside both timed closures because exponential_ writes "
    "in place over args that base.py shares between the two legs. The number is "
    "clone + operator, not a single operator, so there is nothing here that can "
    "be published as this operator's baseline."
)

# core_shapes.yaml `Benchmark:` after the is_backward MAX_BACKWARD_ELEMENTS
# (2**27) filter drops [1073741824] and [1024, 1024, 1024].
_SHAPES = [
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
]


def native():
    # The operator exists; the benchmark's timed unit is not the operator.
    # See NATIVE_UNAVAILABLE_REASON.
    return None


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
    shape = list(binding["shape"])
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": str(dtype), "requires_grad": True},
            ],
            "kwargs": {},
        },
        "dims": {"shape": shape},
    }
