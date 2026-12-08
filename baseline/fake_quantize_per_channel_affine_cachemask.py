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


"""NVIDIA native baseline for `fake_quantize_per_channel_affine_cachemask`.

Mirrors benchmark/test_fake_quantize_per_channel_affine_cachemask.py:
    torch_op = torch.ops.aten.fake_quantize_per_channel_affine_cachemask
    dtypes   = float16, float32, bfloat16   (the INPUT tensor's dtype)

`scale` and `zero_point` have dtypes of their own that do not follow the loop:
    scale      = rand(channels, float32) + 0.1
    zero_point = zeros(channels, int32)
The generated module this replaces materialized all three tensors with the loop
dtype, so the float16 pass was refused ("Scale must be Float or BFloat16, found Half").
"""

import json

import torch

OP_NAME = "fake_quantize_per_channel_affine_cachemask"
ATEN_OVERLOAD = "fake_quantize_per_channel_affine_cachemask.default"
SCHEMA = "aten::fake_quantize_per_channel_affine_cachemask(Tensor self, Tensor scale, Tensor zero_point, int axis, int quant_min, int quant_max) -> (Tensor output, Tensor mask)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[4, 4], [4], [4], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[4, 4], [4], [4], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[64, 64], [64], [64], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[64, 64], [64], [64], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[128, 256], [128], [128], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[128, 256], [256], [256], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[512, 512], [512], [512], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[512, 512], [512], [512], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[1024, 1024], [1024], [1024], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[1024, 1024], [1024], [1024], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[2, 3, 128, 128], [2], [2], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[2, 3, 128, 128], [3], [3], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[8, 16, 64, 64], [8], [8], 0, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[8, 16, 64, 64], [16], [16], 1, 0, 255], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.fake_quantize_per_channel_affine_cachemask".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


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
    shape, scale_shape, _zp_shape, axis, quant_min, quant_max = binding["detail"]
    channels = scale_shape[0]
    inp = torch.randn(tuple(shape), dtype=dtype, device=device)
    scale = torch.rand(channels, dtype=torch.float32, device=device) + 0.1
    zero_point = torch.zeros(channels, dtype=torch.int32, device=device)
    return (inp, scale, zero_point, axis, quant_min, quant_max), {}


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
    if not named or set(named) == {"args", "kwargs"}:
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
