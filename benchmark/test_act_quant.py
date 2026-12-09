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

from typing import Optional, Tuple

import pytest
import torch

import flag_gems
from flag_gems.utils.device_info import get_device_capability

from . import base

fp8_is_supported = flag_gems.runtime.device.support_fp8

FP8_DTYPES = [torch.float8_e4m3fn] if fp8_is_supported else []

pytestmark = pytest.mark.skipif(
    not FP8_DTYPES,
    reason="kunlunxin does not support FP8 (no FP8 hardware)",
)

M = [1, 40, 164, 512, 3454, 12027, 38594]
N = [128, 896, 2048, 8192]
# Test parameters
SHAPES = [(m, n) for m in M for n in N]
BLOCK_SIZES = [64, 128]
SCALE_FMTS = [None, "ue8m0"]


def is_support_fp8e4nv():
    major, minor = get_device_capability()
    return major * 10 + minor >= 89


@base.torch_reference
def torch_act_quant(
    x: torch.Tensor, block_size: int = 128, scale_fmt: Optional[str] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    PyTorch reference implementation for act_quant.
    Performs block-wise FP8 quantization.
    """
    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert x.size(-1) % block_size == 0, "Last dim must be divisible by block_size"

    FP8_MAX = 448.0
    FP8_MAX_INV = 1.0 / 448.0

    N = x.size(-1)
    x_2d = x.view(-1, N)
    M = x_2d.size(0)
    n_blocks = N // block_size

    # Reshape to (M, n_blocks, block_size) for block-wise processing
    x_blocked = x_2d.view(M, n_blocks, block_size).float()

    # Compute amax per block (M, n_blocks)
    amax = x_blocked.abs().amax(dim=-1)
    amax = torch.clamp(amax, min=1e-4)

    if scale_fmt is not None:
        # Use fast bit manipulation to match Triton implementation
        scale_raw = amax * FP8_MAX_INV

        # fast_log2_ceil: extract exponent and check mantissa bits
        bits_x = scale_raw.view(torch.int32)
        exp_x = (bits_x >> 23) & 0xFF
        man_bits = bits_x & ((1 << 23) - 1)
        log2_ceil = (exp_x - 127 + (man_bits != 0).int()).int()

        # fast_pow2: reconstruct power of 2 from exponent
        bits_scale = (log2_ceil + 127) << 23
        scale = bits_scale.view(torch.float32)
    else:
        scale = amax * FP8_MAX_INV

    # Quantize: y = clamp(x / scale, -FP8_MAX, FP8_MAX)
    y_blocked = x_blocked * (1.0 / scale.unsqueeze(-1))
    y_blocked = torch.clamp(y_blocked, -FP8_MAX, FP8_MAX)

    # Convert to FP8
    y = y_blocked.view(M, N).to(torch.float8_e4m3fn)
    y = y.view(x.shape)
    s = scale.to(torch.float32).view(*x.shape[:-1], n_blocks)

    return y, s


class ActQuantBenchmark(base.GenericBenchmark):
    # Only 2D shapes make sense for act_quant
    def set_more_shapes(self):
        self.shapes = SHAPES
        return []

    def get_input_iter(self, cur_dtype):
        # The last dim must be divisible by block_size; skip shapes that the
        # current block_size cannot tile (e.g. the (64, 64) core shape with
        # block_size=128).
        for shape in self.shapes:
            if shape[-1] % self._block_size != 0:
                continue
            yield from self.input_fn(shape, cur_dtype, self.device)


@pytest.mark.act_quant_triton
# https://github.com/triton-lang/triton/blob/v3.6.0/third_party/nvidia/backend/compiler.py#L188
@pytest.mark.skipif(
    not is_support_fp8e4nv(), reason="Do not support fp8e4nv when capability < 89"
)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("scale_fmt", SCALE_FMTS)
def test_act_quant_perf(block_size, scale_fmt):
    def input_fn(shape, dtype, device):
        x = torch.randn(shape, dtype=dtype, device=device)
        yield x, {"block_size": block_size, "scale_fmt": scale_fmt}

    bench = ActQuantBenchmark(
        op_name="act_quant_triton",
        torch_op=torch_act_quant,
        input_fn=input_fn,
        gems_op=flag_gems.act_quant_triton,
        dtypes=[torch.bfloat16],
    )
    bench._block_size = block_size
    bench.run()
