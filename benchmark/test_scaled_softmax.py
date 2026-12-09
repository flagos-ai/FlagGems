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

from typing import Generator

import pytest
import torch

import flag_gems

from . import base, utils

# Vendors whose reference is the plain torch formulation instead of NVIDIA
# TransformerEngine, which is unusable on these backends.
TORCH_REFERENCE_VENDORS = ("enflame", "kunlunxin")

try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_AVAILABLE = True
    TE_SCALED_SOFTMAX_FORWARD = getattr(tex, "scaled_softmax_forward", None)
    TE_SCALED_SOFTMAX_BACKWARD = getattr(tex, "scaled_softmax_backward", None)
except ImportError:
    TE_AVAILABLE = False
    TE_SCALED_SOFTMAX_FORWARD = None
    TE_SCALED_SOFTMAX_BACKWARD = None
except RuntimeError:
    # An empty transformer-engine meta package raises RuntimeError at import
    # time. Only enflame replaces the TransformerEngine reference with the plain
    # torch formulation, so keep the hard failure for every other vendor.
    if flag_gems.vendor_name != "enflame":
        raise
    TE_AVAILABLE = False
    TE_SCALED_SOFTMAX_FORWARD = None
    TE_SCALED_SOFTMAX_BACKWARD = None


@base.torch_reference
def _torch_scaled_softmax_forward(S, scale_factor):
    return torch.softmax(S * scale_factor, dim=-1)


@base.torch_reference
def _torch_scaled_softmax_backward(P, dP, scale_factor):
    return (dP - (dP * P).sum(dim=-1, keepdim=True)) * P * scale_factor


class ScaledSoftmaxBenchmark(base.GenericBenchmark):
    def get_input_iter(self, dtype) -> Generator:
        # shape: [batch, heads, query_len, key_len]
        shapes_small = [
            (1, 4, 64, 64),
            (2, 8, 128, 128),
            (4, 8, 256, 256),
        ]
        shapes_medium = [
            (8, 12, 512, 512),
            (16, 16, 1024, 1024),
            (32, 16, 512, 512),
        ]
        shapes_large = [
            (1, 32, 2048, 2048),
            (2, 40, 4096, 4096),
            # (4, 32, 8192, 8192),  # too big shape, out of memory
        ]
        shapes_4d = shapes_small + shapes_medium + shapes_large
        for shape in shapes_4d:
            yield from self.input_fn(shape, dtype, self.device)


def scaled_softmax_forward_input_fn(shape, dtype, device):
    S = utils.generate_tensor_input(shape, dtype, device)
    scale_factor = 1 / S.shape[-1] ** 0.5
    yield S, scale_factor


@pytest.mark.scaled_softmax_forward
@pytest.mark.skipif(
    TE_AVAILABLE is False and flag_gems.vendor_name not in TORCH_REFERENCE_VENDORS,
    reason="TransformerEngine is not available",
)
@pytest.mark.skipif(
    TE_SCALED_SOFTMAX_FORWARD is None
    and flag_gems.vendor_name not in TORCH_REFERENCE_VENDORS,
    reason="'scaled_softmax_forward' not found in TransformerEngine",
)
def test_scaled_softmax_forward():
    if flag_gems.vendor_name in TORCH_REFERENCE_VENDORS:
        torch_op = _torch_scaled_softmax_forward
    else:
        torch_op = TE_SCALED_SOFTMAX_FORWARD
    bench = ScaledSoftmaxBenchmark(
        input_fn=scaled_softmax_forward_input_fn,
        op_name="scaled_softmax_forward",
        torch_op=torch_op,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(flag_gems.scaled_softmax_forward)
    bench.run()


def scaled_softmax_backward_input_fn(shape, dtype, device):
    S = utils.generate_tensor_input(shape, dtype, device)
    scale_factor = 1 / S.shape[-1] ** 0.5
    P = torch.softmax(S / scale_factor, dim=-1)
    dP = utils.generate_tensor_input(shape, dtype, device)
    yield P, dP, scale_factor


@pytest.mark.scaled_softmax_backward
@pytest.mark.skipif(
    TE_AVAILABLE is False and flag_gems.vendor_name not in TORCH_REFERENCE_VENDORS,
    reason="TransformerEngine is not available",
)
@pytest.mark.skipif(
    TE_SCALED_SOFTMAX_BACKWARD is None
    and flag_gems.vendor_name not in TORCH_REFERENCE_VENDORS,
    reason="'scaled_softmax_backward' not found in TransformerEngine",
)
def test_perf_scaled_softmax_backward():
    if flag_gems.vendor_name in TORCH_REFERENCE_VENDORS:
        torch_op = _torch_scaled_softmax_backward
    else:
        torch_op = TE_SCALED_SOFTMAX_BACKWARD
    bench = ScaledSoftmaxBenchmark(
        input_fn=scaled_softmax_backward_input_fn,
        op_name="scaled_softmax_backward",
        torch_op=torch_op,
        dtypes=[torch.float16, torch.bfloat16],
    )

    bench.set_gems(flag_gems.scaled_softmax_backward)

    bench.run()
