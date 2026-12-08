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


"""NVIDIA native baseline for `binary_cross_entropy_out`.

Mirrors the `.out` case of benchmark/test_binary_cross_entropy.py, whose
reference is a wrapper:

    def torch_binary_cross_entropy_out(inp, target, **kwargs):
        out = kwargs.pop("out")
        result = torch.nn.functional.binary_cross_entropy(inp, target, **kwargs)
        out.copy_(result)
        return out

native() keeps that wrapper's signature, which is what the matcher binds
against on the consumer side, but its body is the single standard operator the
wrapper emulates -- `aten::binary_cross_entropy.out` -- rather than a loss
followed by a copy.  One operator is what a baseline is allowed to measure.

`target` is a 0/1 tensor cast to the input dtype.  _recon keeps a set of
parameter names it treats as indices and `target` is in it, so the generated
module passed an int64 target and the operator refused it ("Found dtype Long
but expected Half").  `inp` goes through a sigmoid, as the benchmark does,
because binary cross entropy is only defined on [0, 1].
"""

import json

import torch

from _common import randn_like_dtype

OP_NAME = "binary_cross_entropy_out"
ATEN_OVERLOAD = "binary_cross_entropy.out"
SCHEMA = "aten::binary_cross_entropy.out(Tensor self, Tensor target, Tensor? weight=None, int reduction=1, *, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[[64, 64], [64, 64]], {"out": []}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[256, 256], [256, 256]], {"out": []}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024, 1024], [1024, 1024]], {"out": []}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[4096, 4096], [4096, 4096]], {"out": []}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024, 65536], [1024, 65536]], {"out": []}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.binary_cross_entropy.out
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def torch_binary_cross_entropy_out(inp, target, **kwargs):
        # The benchmark's wrapper writes the loss and then copies it into out;
        # this overload is the one operator that does both.
        return op(inp, target, **kwargs)

    return torch_binary_cross_entropy_out


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def unsupported_reason(binding, dtype):
    # Only the (shape, dtype) pairs the benchmark actually ran are valid.
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def build_inputs(binding, dtype, device):
    (inp_shape, target_shape), kwargs = binding["detail"]
    inp = torch.sigmoid(randn_like_dtype(tuple(inp_shape), dtype, device))
    target = torch.randint(0, 2, tuple(target_shape), device=device).to(dtype)
    out = torch.empty(tuple(kwargs["out"]), dtype=dtype, device=device)
    return (inp, target), {"out": out}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call, as the envelope.

    The benchmark's reference takes `(inp, target, **kwargs)`, so binding it
    yields a dict whose keys are `inp`, `target` and -- literally -- `kwargs`.
    _matches_inputs picks its comparison path with
    `if "args" in inputs or "kwargs" in inputs`, so that named form is forced
    down the args/kwargs path and then fails its own `set(inputs) == set(call)`
    test.  The envelope is the only form this operator can be matched by.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
