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


"""NVIDIA native baseline for `fft_irfftn`.

Mirrors benchmark/test_fft_irfftn.py:
    torch_op = torch.fft.irfftn
    shapes   = twelve 1-D to 3-D shapes
    dtypes   = consts.COMPLEX_DTYPES, i.e. complex64 alone

This replaces a generated shell -- `install(globals(), 'fft_irfftn')`.  The
KernelGen snapshot in tools/_common_generator_data.json records this
benchmark only as "repository/external import: from benchmark.consts import COMPLEX_DTYPES" and synthesizes no
contract, so nothing was ever collected and there are no recorded bindings to
reuse.  That refusal lives in the snapshot, not in tools/_common_generator.py,
so the grid is rebuilt from the benchmark instead.

The input is not a tensor of the named shape: it is the half-Hermitian output
of `torch.fft.rfftn` over a real float32 tensor of that shape, so its last axis
holds only n // 2 + 1 bins.  The shape in the key is the REAL shape the
benchmark names, and build_inputs runs the forward transform to obtain the
spectrum, outside the timed call.  Handing this operator a plain complex tensor
of the named shape would be a different transform length.
"""

import torch

OP_NAME = "fft_irfftn"
ATEN_OVERLOAD = "fft_irfftn.default"
SCHEMA = "aten::fft_irfftn(Tensor self, SymInt[1]? s=None, int[1]? dim=None, str? norm=None) -> Tensor"  # noqa: E501
DTYPES = [torch.complex64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_fft_irfftn.py: FFT_IRFFTN_SHAPES -- the REAL shapes.
_SHAPES = [
    [8],
    [16],
    [32],
    [64],
    [128],
    [256],
    [512],
    [1024],
    [4, 64],
    [8, 128],
    [2, 4, 32],
    [4, 8, 64],
]

# The benchmark always builds the spectrum from a float32 real tensor.
_REAL_DTYPE = torch.float32


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "fft.irfftn".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # Input preparation only: the half-Hermitian spectrum of a real tensor.
    real_input = torch.randn(shape, dtype=_REAL_DTYPE, device=device)
    complex_input = torch.fft.rfftn(real_input)
    return (complex_input,), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    baseline.py matches either by real parameter names (path B) or by the
    args/kwargs envelope (path A). C-implemented operators expose only
    (*args, **kwargs) to inspect, so binding yields the envelope itself; in
    that case emit path A rather than a dict with literal "args"/"kwargs" keys
    nested one level too deep.
    """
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
