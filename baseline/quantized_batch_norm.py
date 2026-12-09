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


"""NVIDIA native baseline for `quantized_batch_norm`.

Mirrors benchmark/test_quantized_batch_norm.py (QuantizedBatchNormBenchmark):
    op_name  = "quantized_batch_norm"
    torch_op = torch.quantized_batch_norm
    dtypes   = quint8, qint8
    shapes   = QBN_SHAPES, 4D NCHW
    inputs   = (qx, weight, bias, mean, var, eps, out_scale, out_zero_point)

Two independent reasons this operator cannot be collected, either of which is
enough on its own.

First, aten::quantized_batch_norm is registered on QuantizedCPU only.  The
benchmark says so in its header and acts on it: it builds a separate set of CPU
inputs for the baseline and times them with its own wall-clock timer, because
"the CPU baseline is not a device kernel, so triton.testing.do_bench cannot
time it".  There is no CUDA kernel on this host for NCU to profile.

Second, the benchmark overrides run() wholesale.  It never calls
_capture_external_baseline or _apply_external_baseline, so it would not read a
published baseline even if one existed -- it always measures its own CPU
reference inline.  Collecting data for it would produce a number nothing
consumes.

The same applies to quantized_batch_norm_out, the .out overload driven by the
same class with is_out=True.
"""

import torch

OP_NAME = "quantized_batch_norm"
DTYPES = [torch.quint8, torch.qint8]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::quantized_batch_norm is registered on QuantizedCPU only, so there "
    "is no CUDA kernel to profile on this host; and the benchmark overrides "
    "run() with its own wall-clock CPU baseline, so it never reads a "
    "published baseline."
)

# QuantizedBatchNormBenchmark QBN_SHAPES, 4D NCHW.
_SHAPES = [
    (1, 3, 16, 16),
    (2, 8, 32, 32),
    (4, 16, 64, 64),
    (8, 32, 128, 128),
    (16, 64, 128, 128),
    (8, 64, 256, 256),
]


def native():
    # QuantizedCPU-only operator and a benchmark that ignores published
    # baselines; see NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    channels = shape[1]
    fp = torch.randn(shape, device="cpu")
    qx = torch.quantize_per_tensor(fp, scale=0.1, zero_point=0, dtype=dtype)
    weight = torch.randn(channels, dtype=torch.float32, device="cpu")
    bias = torch.randn(channels, dtype=torch.float32, device="cpu")
    mean = torch.randn(channels, dtype=torch.float32, device="cpu")
    var = torch.rand(channels, dtype=torch.float32, device="cpu") + 0.5
    if device != "cpu":
        qx = qx.to(device)
        weight = weight.to(device)
        bias = bias.to(device)
        mean = mean.to(device)
        var = var.to(device)
    return (qx, weight, bias, mean, var, 1e-5, 0.1, 0), {}


def config(binding, dtype):
    shape = list(binding["shape"])
    channels = shape[1]
    dt = str(dtype)
    fp32 = {"shape": [channels], "dtype": "torch.float32"}
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": dt},
                fp32,
                fp32,
                fp32,
                fp32,
                1e-5,
                0.1,
                0,
            ],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
