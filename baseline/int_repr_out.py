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


"""NVIDIA native baseline for `int_repr_out`.

Mirrors benchmark/test_int_repr.py:
    op_name  = "int_repr_out"
    torch_op = torch.ops.aten.int_repr.out
    dtypes   = quint8, qint8, qint32
    cases    = each shape crossed with the memory layouts that apply to it

The generated shell refused on "external import: import flag_gems"; the
benchmark imports it for vendor_name and the fp64/int64 capability flags.

int_repr materializes the raw integer storage of an affine-quantized tensor --
quint8 to uint8, qint8 to int8, qint32 to int32 -- so the timed work is a read
plus an equally sized write, and the benchmark dtype is the quantized input
dtype.  The quantizer only accepts a float32 source, so it runs in
build_inputs, outside the timed call.

This is the `.out` overload: it writes into a plain integer buffer of the
storage dtype, which build_inputs allocates so the allocation is not timed.

The LAYOUT is the point of this grid, not the shape: a transposed, sliced,
stepped or expanded view of a quantized tensor reaches the kernel with
strides that defeat a contiguous copy, and each of those views is a separate
case.  _layout_shape and _view below are the benchmark's own, kept verbatim so
the described call is the one it makes.

One layout is deliberately absent.  describe_call records shape, dtype, stride
and requires_grad, and nothing about the quantization scheme, so a
per_channel_affine case is indistinguishable from the contiguous
per_tensor_affine case on the same shape.  baseline.py treats two records
matching one call as ambiguous and reports no baseline at all, so keeping both
would cost the operator its data on every shape.  The contiguous case is the
one kept; int_repr's work is the same copy either way, so the per-channel call
matches a number measured with per-tensor parameters.

The scale and zero point are the benchmark's cycles, indexed by sum(shape) plus
the layout's position in the applicable list -- which is why that list is built
here including per_channel even though no case is emitted for it: dropping it
from the enumeration would shift every index.
"""

import json
import math

import torch

OP_NAME = "int_repr_out"
DTYPES = [torch.quint8, torch.qint8, torch.qint32]
IS_INPLACE = False
SCHEMA = "aten::int_repr.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)"
NATIVE_UNAVAILABLE_REASON = None

_QUANTIZED_TO_INT_DTYPE = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}

# INT_REPR_MAIN_SHAPES + INT_REPR_EXTRA_SHAPES
_SHAPES = [
    [2**24],
    [1024, 1024],
    [4096, 4096],
    [20, 320, 15],
    [64, 512, 512],
    [16, 128, 64, 128],
    [],
    [0],
]

_SCALE_CYCLE = (1.0, 2.0**20, 2.0**-20, 0.5, 255.0 / 150.0, 1e-3)
_FRACTION_CYCLE = (0.0, 1.0, 0.5)


def _int_dtype(dtype):
    return _QUANTIZED_TO_INT_DTYPE[dtype]


def _per_tensor_qparams(dtype, index):
    """benchmark/test_int_repr.py::_per_tensor_qparams, verbatim."""
    info = torch.iinfo(_int_dtype(dtype))
    span = info.max - info.min
    scale = _SCALE_CYCLE[index % len(_SCALE_CYCLE)]
    fraction = _FRACTION_CYCLE[index % len(_FRACTION_CYCLE)]
    return scale, int(info.min + round(fraction * span))


def _layout_shape(shape, layout):
    if layout in ("contiguous", "channels_last", "per_channel"):
        return tuple(shape)
    if layout == "transposed":
        return (shape[1], shape[0], *shape[2:])
    if layout == "offset_slice":
        return (shape[0] - 1, *shape[1:])
    if layout == "strided_last":
        return (*shape[:-1], (shape[-1] + 1) // 2)
    if layout == "expanded":
        return (4, *shape[1:])
    raise ValueError(f"unknown layout {layout!r}")


def _view(inp, layout):
    if layout in ("contiguous", "per_channel"):
        return inp
    if layout == "transposed":
        return inp.transpose(0, 1)
    if layout == "offset_slice":
        return inp[1:]
    if layout == "strided_last":
        return inp[..., ::2]
    if layout == "expanded":
        return inp[:1].expand(4, *inp.shape[1:])
    if layout == "channels_last":
        return inp.to(memory_format=torch.channels_last)
    raise ValueError(f"unknown layout {layout!r}")


def _applicable_layouts(shape):
    """The benchmark's list, with per_channel left in so the indices match."""
    layouts = ["contiguous"]
    if len(shape) >= 2 and shape[0] >= 1:
        layouts.extend(("transposed", "expanded"))
    if len(shape) >= 1 and shape[0] >= 1:
        layouts.append("offset_slice")
    if len(shape) >= 1:
        layouts.append("strided_last")
    if len(shape) == 4 and all(dim > 0 for dim in shape):
        layouts.append("channels_last")
    if len(shape) >= 1 and all(dim > 0 for dim in shape):
        layouts.append("per_channel")
    return layouts


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.int_repr.out
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    bindings = []
    for shape in _SHAPES:
        for index, layout in enumerate(_applicable_layouts(shape)):
            if layout == "per_channel":
                continue
            bindings.append({"shape": shape, "layout": layout, "index": index})
    return bindings


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "layout": binding["layout"],
            "view": list(_layout_shape(binding["shape"], binding["layout"])),
        },
        sort_keys=True,
    )


def _quantized_input(binding, dtype, device):
    shape = tuple(binding["shape"])
    scale, zero_point = _per_tensor_qparams(dtype, sum(shape) + binding["index"])
    assert math.isfinite(scale) and scale > 0
    payload = torch.empty(shape, dtype=torch.float32, device=device).uniform_(-1.0, 1.0)
    inp = torch.quantize_per_tensor(payload, scale, zero_point, dtype)
    return _view(inp, binding["layout"])


def build_inputs(binding, dtype, device):
    inp = _quantized_input(binding, dtype, device)
    out = torch.empty(
        _layout_shape(tuple(binding["shape"]), binding["layout"]),
        dtype=_int_dtype(dtype),
        device=device,
    )
    return (inp,), {"out": out}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    torch.ops.aten.int_repr is C-implemented, so the benchmark side records the
    args/kwargs envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
