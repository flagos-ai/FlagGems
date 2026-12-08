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

"""NVIDIA native baseline for `amin_`.

Mirrors benchmark/test_amin.py (base.UnaryReductionBenchmark):
    op_name     = "amin_"
    torch_op    = lambda *a: a[0].copy_(torch.amin(*a, keepdim=True))
    dtypes      = consts.FLOAT_DTYPES, one per parametrize case
    is_inplace  = True
    shapes      = yaml:Benchmark
    inputs      = (operand, 1) for a multi-dimensional operand, (operand,) for
                  a 1-D one, following UnaryReductionBenchmark.get_input_iter

There is no aten amin_ operator. The in-place form torch itself offers is the
benchmark's own composition: reduce with keepdim and copy the result back over
the operand, which broadcasts along the reduced axis. native() returns that
composition so the recorded latency is what native torch achieves.
"""

import torch

OP_NAME = "amin_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = (
    "torch has no in-place amin: aten exposes amin.default and amin.out "
    "only, and no amin_ at all. The benchmark's reference composes amin "
    "with copy_, and a stitched baseline is not permitted."
)

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (1073741824,),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1024, 1024, 1024),
]

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_INT_DTYPES = (torch.int16, torch.int32)
_BOOL_DTYPES = (torch.bool,)
_COMPLEX_DTYPES = (torch.complex64,)


def _generate_tensor_input(shape, dtype, device):
    """benchmark/utils.py::generate_tensor_input, verbatim semantics."""
    if dtype in _FLOAT_DTYPES or dtype in _COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype in _INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)
    if dtype in _BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)
    raise TypeError(f"unsupported dtype: {dtype}")


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent.

    torch.ops.aten.<name> raises instead of returning None for an operator the
    build does not carry, so the lookup is guarded.
    """
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    # No standard torch interface for this operator; see
    # NATIVE_UNAVAILABLE_REASON.  Returning None makes the collector
    # skip it rather than time a composition of other operators.
    return None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = _generate_tensor_input(shape, dtype, device)
    if len(shape) > 1:
        return (inp, 1), {}
    return (inp,), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    args = [{"shape": shape, "dtype": dt}]
    if len(shape) > 1:
        args.append(1)
    return {
        "inputs": {"args": args, "kwargs": {}},
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
