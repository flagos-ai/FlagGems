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

from . import base


@base.torch_reference
def _torch_reference(
    weights, scales_zeros, bias, block_size, in_features, out_features
):
    """Timing reference matching the portable packed representation.

    The XPU ATen reference kernel does not support bias and raises
    ``Bias is unsupported in reference implementation``. The portable layout is
    ``[weights.flatten().float(), scales_zeros.flatten().float(), bias]``, so the
    reference packs without bias and appends the bias segment manually.
    """
    packed = torch.ops.aten._dyn_quant_pack_4bit_weight.default(
        weights, scales_zeros, None, block_size, in_features, out_features
    )
    if bias is None:
        return packed
    return torch.cat([packed, bias.flatten().float()])


class DynQuantPack4BitWeightBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        # Representative linear-layer widths with full-width and grouped quantization.
        self.shapes = [(64, 64, 32), (256, 256, 64), (1024, 1024, 128)]
        self.shape_desc = "OUT_FEATURES, IN_FEATURES, BLOCK_SIZE"

    def get_input_iter(self, cur_dtype) -> Generator:
        for out_features, in_features, block_size in self.shapes:
            weights = torch.randint(
                0,
                256,
                (out_features, in_features // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            groups = in_features // block_size
            scales = torch.randn(
                (out_features, groups), dtype=cur_dtype, device=self.device
            )
            bias = torch.randn(out_features, dtype=cur_dtype, device=self.device)
            yield weights, scales, bias, block_size, in_features, out_features


@pytest.mark.dyn_quant_pack_4bit_weight
@pytest.mark.skipif(
    flag_gems.vendor_name
    in ("nvidia", "hygon", "iluvatar", "ascend", "mthreads", "metax"),
    reason="aten::_dyn_quant_pack_4bit_weight has no native device kernel; CPU fallback is not a performance baseline",
)
def test_dyn_quant_pack_4bit_weight():
    bench = DynQuantPack4BitWeightBenchmark(
        op_name="dyn_quant_pack_4bit_weight",
        torch_op=_torch_reference,
        gems_op=flag_gems._dyn_quant_pack_4bit_weight,
        # The portable packed representation stores float32 scales and bias values.
        dtypes=[torch.float32],
    )
    bench.run()
