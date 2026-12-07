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


"""NVIDIA native baseline for `expand_copy`.

Mirrors benchmark/test_expand_copy.py (base.UnaryPointwiseBenchmark):
    op_name  = "expand_copy"
    torch_op = lambda a: torch.ops.aten.expand_copy(
                   a, tuple(a.shape[:-1]) + (2,) if a.shape[-1] == 1 else a.shape)
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:UnaryPointwiseBenchmark (benchmark/core_shapes.yaml)

The generator could not take this entry: tools/generate_baseline.py maps a
benchmark found under an alias back to its base name, and because "expand" is
itself selected it took this entry, leaving expand_copy with none. "expand"
then failed its own name check (Effective operator name differs: expand_copy),
so neither operator collected.

The size argument is computed from the operand rather than passed in, so the
benchmark hands the operator exactly one tensor; config() records that single
argument, which is what describe_call() sees for --base-data matching. None of
the five shapes ends in a 1, so the conditional always yields a.shape, but it
is reproduced here so a future shape list cannot silently change meaning.
"""

import torch

OP_NAME = "expand_copy"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.expand_copy is unavailable on this torch build"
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
    if dtype in _FLOAT_DTYPES:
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
    if dtype in _COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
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


def _expand_size(shape):
    """The benchmark's own size expression, kept in one place."""
    return tuple(shape[:-1]) + (2,) if shape[-1] == 1 else tuple(shape)


def _expand_copy(a):
    return torch.ops.aten.expand_copy(a, _expand_size(a.shape))


def native():
    if _resolve("torch.ops.aten.expand_copy") is None:
        return None
    return _expand_copy


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    return (_generate_tensor_input(shape, dtype, device),), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    return {
        "inputs": {"args": [{"shape": shape, "dtype": dt}], "kwargs": {}},
        "outputs": {"out": {"shape": list(_expand_size(shape)), "dtype": dt}},
        "dims": {"shape": shape},
    }
