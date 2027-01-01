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

import flag_gems

from . import base


@pytest.mark.rms_norm
def test_rms_norm():
    def rms_norm_input_fn(shape, dtype, device):
        _, N = shape
        inp = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(N, dtype=dtype, device=device)
        yield inp, (N,), weight

    bench = base.GenericBenchmark2DOnly(
        op_name="rms_norm",
        input_fn=rms_norm_input_fn,
        torch_op=torch.nn.functional.rms_norm,
    )
    bench.run()


class RmsNormPitchedBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "rows, width, pitch"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (64, 512, 576),
            (256, 512, 576),
            (2048, 512, 576),
            (4096, 128, 144),
            (16384, 256, 288),
            (2048, 1024, 1152),
        ]

    def get_input_iter(self, dtype):
        for rows, width, pitch in self.shapes:
            x = torch.randn((rows, pitch), dtype=dtype, device=self.device)[:, :width]
            weight = torch.randn(width, dtype=dtype, device=self.device)
            yield x, (width,), weight


@pytest.mark.rms_norm
def test_rms_norm_pitched_rows():
    # Baseline intentionally reproduces the old FlagGems path, including the
    # compact copy. Using the same operator isolates the cost of that copy.
    def compact_then_normalize(x, normalized_shape, weight):
        return flag_gems.rms_norm(x.contiguous(), normalized_shape, weight)

    bench = RmsNormPitchedBenchmark(
        op_name="rms_norm",
        torch_op=compact_then_normalize,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flag_gems.rms_norm)
    bench.run()


GROUP_SIZE = 128


def _quantize_int8_grouped(w, group_size=GROUP_SIZE):
    if w.ndim == 1:
        n = w.shape[0]
        assert n % group_size == 0
        wg = w.reshape(n // group_size, group_size).float()
        scale = (wg.abs().amax(dim=-1, keepdim=True) / 127).clamp(min=1e-8)
        q = (wg / scale).round().clamp(-128, 127).to(torch.int8)
        return q.reshape(n).contiguous(), scale.squeeze(-1).to(w.dtype).contiguous()
    m, n = w.shape
    assert n % group_size == 0
    wg = w.reshape(m, n // group_size, group_size).float()
    scale = (wg.abs().amax(dim=-1, keepdim=True) / 127).clamp(min=1e-8)
    q = (wg / scale).round().clamp(-128, 127).to(torch.int8)
    return q.reshape(m, n).contiguous(), scale.squeeze(-1).to(w.dtype).contiguous()


def _torch_rms_norm_w8a16(x, normalized_shape, weight_q, weight_scale, weight_ref):
    return torch.nn.functional.rms_norm(x, normalized_shape, weight_ref)


def _gems_rms_norm_w8a16_int8(
    x, normalized_shape, weight_int8, weight_scale, weight_ref
):
    return flag_gems.rms_norm_w8a16_int8(x, normalized_shape, weight_int8, weight_scale)


class RmsNormW8A16Benchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "M, N"
    quantize_weight = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 4096),
            (16, 4096),
            (64, 4096),
            (256, 4096),
            (1024, 4096),
            (1, 8192),
            (64, 8192),
            (256, 8192),
            (1, 16384),
            (64, 16384),
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            _, n = shape
            x = torch.randn(shape, dtype=dtype, device=self.device)
            weight = torch.randn(n, dtype=dtype, device=self.device)
            weight_q, weight_scale = self.quantize_weight(weight)
            yield x, (n,), weight_q, weight_scale, weight


class RmsNormInt8W8A16Benchmark(RmsNormW8A16Benchmark):
    quantize_weight = staticmethod(_quantize_int8_grouped)


@pytest.mark.rms_norm_w8a16
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="RMSNorm W8A16 INT8 is only available on Ascend",
)
def test_rms_norm_w8a16_int8():
    bench = RmsNormInt8W8A16Benchmark(
        op_name="rms_norm_w8a16",
        torch_op=_torch_rms_norm_w8a16,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_rms_norm_w8a16_int8)
    bench.run()
