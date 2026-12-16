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

import pytest
import torch
import triton
import triton.language as tl

import flag_gems

from .base import GenericBenchmark


class Int8ScalingBenchmark(GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        # M, N, K
        self.shapes = [(32, 128, 256), (128, 4096, 4096), (512, 4096, 4096)]


@triton.jit
def _dequantize(acc, scale_a, scale_b, out, size, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    values = tl.load(acc + offsets, mask, other=0).to(tl.float32)
    values *= tl.load(scale_a + offsets // N, mask, other=0.0)
    values *= tl.load(scale_b + offsets % N, mask, other=0.0)
    tl.store(out + offsets, values, mask)


def _native_int8_scaled(a, b, sa, sb):
    acc = torch._int_mm(a, b)
    out = torch.empty_like(acc, dtype=torch.bfloat16)
    _dequantize[(triton.cdiv(acc.numel(), 1024),)](
        acc, sa, sb, out, acc.numel(), b.shape[1], 1024
    )
    return out


@pytest.mark.parametrize(
    "op_name",
    [
        pytest.param("mm_w8a8", marks=pytest.mark.mm_w8a8),
        pytest.param("scaled_mm", marks=pytest.mark.scaled_mm),
    ],
)
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA _int_mm baseline")
@pytest.mark.parametrize("layout", ["row_major", "column_major"])
def test_mm_w8a8_int8_scaling(layout, op_name):
    def inputs(shape, dtype, device):
        m, n, k = shape
        a = torch.randint(-128, 128, (m, k), device=device, dtype=torch.int8)
        b = torch.randint(-128, 128, (k, n), device=device, dtype=torch.int8)
        if layout == "column_major":
            b = b.t().contiguous().t()
        sa = torch.rand(m, 1, device=device) * 0.01
        sb = torch.rand(n, 1, device=device) * 0.01
        yield a, b, sa, sb if op_name == "scaled_mm" else sb.t()

    bench = Int8ScalingBenchmark(
        op_name=op_name,
        input_fn=inputs,
        torch_op=_native_int8_scaled,
        gems_op=(
            flag_gems.scaled_mm if op_name == "scaled_mm" else flag_gems.mm_w8a8_int8
        ),
        dtypes=[torch.bfloat16],
    )
    bench.run()
