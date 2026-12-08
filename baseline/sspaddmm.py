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


"""`sspaddmm` has no NVIDIA baseline to collect.

benchmark/test_sspaddmm.py says so itself: "torch.sspaddmm has no CUDA kernel,
so the reference path runs a sparse COO matmul on CPU".  Its `_torch_sspaddmm`
moves the inputs to the host, rebuilds them as sparse COO tensors with dtype
casts, multiplies there, and copies the result back.

There is nothing faithful to time here.  Timing that reference would publish a
host round trip plus a composition of other operators under this operator's
name, and composed baselines are not permitted; timing `aten::sspaddmm` on the
accelerator is not possible because no kernel is registered for it.  native()
therefore returns None and the collector records the reason instead of a
number.

grid(), build_inputs() and config() are kept as provenance for the cases the
benchmark runs, in case a CUDA kernel is registered later.
"""

import json

import torch

import _recon

OP_NAME = "sspaddmm"
ATEN_OVERLOAD = "sspaddmm"
SCHEMA = "aten::sspaddmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::sspaddmm has no CUDA kernel; the benchmark's reference moves the "
    "inputs to the CPU, rebuilds them as sparse COO tensors and composes a "
    "sparse matmul there, so there is no single native operator on this "
    "device to time."
)

_BINDINGS = json.loads(
    '[{"detail": [[128, 128], [128, 128], [128, 128]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[256, 256], [256, 256], [256, 256]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[384, 384], [384, 384], [384, 384]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[512, 512], [512, 512], [512, 512]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[1024, 1024], [1024, 1024], [1024, 1024]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    # See NATIVE_UNAVAILABLE_REASON: no CUDA kernel exists and the reference
    # path is a CPU round trip composed of other operators.
    return None


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def build_inputs(binding, dtype, device):
    return _recon.materialize(SCHEMA, binding["detail"], dtype, device)


def unsupported_reason(binding, dtype):
    # Only the (shape, dtype) pairs the benchmark actually ran are valid.
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
