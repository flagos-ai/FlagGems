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
from flag_gems import stage_deepseek_v4_mega_moe_inputs

from . import base

fp8_is_supported = flag_gems.runtime.device.support_fp8

# The staging operator only writes float8_e4m3fn *bytes*; it never performs
# fp8 arithmetic. Kunlunxin's backend encodes e4m3 with integer ops (Triton
# has no fp8 dtype there), so the benchmark stays runnable on that platform.
_FP8_STAGING_SUPPORTED = fp8_is_supported or flag_gems.vendor_name == "kunlunxin"

FP8_DTYPES = [torch.float8_e4m3fn] if _FP8_STAGING_SUPPORTED else []

pytestmark = pytest.mark.skipif(
    not FP8_DTYPES,
    reason="backend cannot store float8_e4m3fn staging output",
)


def _supports_fp8_staging():
    if flag_gems.vendor_name == "kunlunxin":
        # No fp8e4nv dtype in Triton; the kunlunxin override encodes the
        # bytes with integer ops, so the fp8e4nv capability check does not
        # apply.
        return True
    if flag_gems.vendor_name == "enflame":
        # Enflame GCU reports a non-Hopper capability from
        # torch.cuda.get_device_capability (major 4), but the backend does compute
        # fp8e4m3 (torch.float8_e4m3fn), so the NVIDIA-only SM90 gate must not hide
        # the fp8e4nv path here. Other vendors keep the original capability check.
        return True
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9


def _fp32_to_e4m3_bytes(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact float32 -> float8_e4m3fn encoding, returned as uint8.

    Kunlunxin's torch runtime has no fp32 -> fp8 cast, so the reference
    expresses the same RNE/underflow/overflow-to-NaN conversion with
    element-wise integer ops and keeps the timing baseline on the device.
    Matches ``x.to(torch.float8_e4m3fn)`` on CPU bit for bit.
    """
    u = x.contiguous().view(torch.int32)
    sign = (u >> 24) & 0x80
    a = u & 0x7FFFFFFF
    exp = (a >> 23) & 0xFF
    mant = a & 0x7FFFFF
    e = exp - 120

    base = mant >> 20
    rem = mant & 0xFFFFF
    base = base + ((rem > 0x80000) | ((rem == 0x80000) & ((base & 1) == 1))).to(
        torch.int32
    )
    e_norm = e + (base >> 3)
    m_norm = base & 7

    y = torch.clamp(x.abs(), max=1.0) * 512.0
    qi = y.to(torch.int32)
    frac = y - qi.to(torch.float32)
    q = qi + ((frac > 0.5) | ((frac == 0.5) & ((qi & 1) == 1))).to(torch.int32)
    q = torch.clamp(q, max=8)

    out = torch.where(
        (a >= 0x7F800000) | (e >= 16) | (e_norm >= 16),
        sign | 0x7F,
        torch.where(e >= 1, sign | (e_norm << 3) | m_norm, sign | q),
    )
    return out.to(torch.uint8)


def _ceil_to_ue8m0(x: torch.Tensor):
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def _pack_ue8m0_to_int(x: torch.Tensor):
    return (x.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)


def _reference_stage_deepseek_v4_mega_moe_inputs(
    hidden_states,
    topk_weights,
    topk_ids,
    x_fp8,
    x_sf,
    topk_idx_out,
    topk_weights_out,
):
    num_tokens, hidden_size = hidden_states.shape
    gran_k = 32
    x_view = hidden_states.view(num_tokens, hidden_size // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).clamp(1e-4)
    scales = _ceil_to_ue8m0(x_amax / 448.0)
    scaled = x_view * (1.0 / scales.unsqueeze(2))
    if flag_gems.vendor_name == "kunlunxin":
        x_fp8.view(torch.uint8).copy_(
            _fp32_to_e4m3_bytes(scaled).view(num_tokens, hidden_size)
        )
    else:
        x_fp8.copy_(scaled.to(torch.float8_e4m3fn).view(num_tokens, hidden_size))
    x_sf.copy_(_pack_ue8m0_to_int(scales))
    topk_idx_out.copy_(topk_ids.to(torch.int64))
    topk_weights_out.copy_(topk_weights)


class StageDeepseekV4MegaMoeInputsBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            "stage_deepseek_v4_mega_moe_inputs",
            _reference_stage_deepseek_v4_mega_moe_inputs,
            [torch.bfloat16],
            gems_op=stage_deepseek_v4_mega_moe_inputs,
        )

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = [
            (7, 256, 8),
        ]
        self.shape_desc = "num_tokens, hidden_size, top_k"

    def get_input_iter(self, dtype):
        for num_tokens, hidden_size, top_k in self.shapes:
            generator = torch.Generator(device="cuda")
            generator.manual_seed(0)
            hidden_states = (
                torch.randn(
                    num_tokens,
                    hidden_size,
                    device="cuda",
                    dtype=torch.float32,
                    generator=generator,
                )
                * 17.0
            ).to(dtype)
            hidden_states[0, :32] = 0
            hidden_states[1, 32:64] = 1.0e-6
            hidden_states[2, 64:96] = -1.0e-6
            topk_ids = torch.randint(
                0,
                256,
                (num_tokens, top_k),
                device="cuda",
                dtype=torch.int32,
                generator=generator,
            )
            topk_weights = torch.randn(
                num_tokens,
                top_k,
                device="cuda",
                dtype=torch.float32,
                generator=generator,
            )
            x_fp8 = torch.empty(
                num_tokens,
                hidden_size,
                device="cuda",
                dtype=torch.float8_e4m3fn,
            )
            x_sf = torch.empty(
                num_tokens,
                hidden_size // 128,
                device="cuda",
                dtype=torch.int32,
            )
            topk_idx_out = torch.empty(
                num_tokens, top_k, device="cuda", dtype=torch.int64
            )
            topk_weights_out = torch.empty_like(topk_weights)
            yield (
                hidden_states,
                topk_weights,
                topk_ids,
                x_fp8,
                x_sf,
                topk_idx_out,
                topk_weights_out,
            )


@pytest.mark.stage_deepseek_v4_mega_moe_inputs
@pytest.mark.skipif(
    not _supports_fp8_staging(), reason="requires cuda with fp8e4nv support"
)
def test_stage_deepseek_v4_mega_moe_inputs_benchmark():
    StageDeepseekV4MegaMoeInputsBenchmark().run()
