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

"""Torch reference for fp8_fp4_mega_moe, shared by tests and benchmarks."""

import torch


def _unpack_fp4_e2m1_torch(packed: torch.Tensor) -> torch.Tensor:
    values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=packed.device,
        dtype=torch.float32,
    )
    p = packed.to(torch.uint8)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    codes = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        device=packed.device,
        dtype=torch.uint8,
    )
    codes[..., 0::2] = lo
    codes[..., 1::2] = hi
    mag = values[(codes & 0x07).long()]
    sign = (codes & 0x08) != 0
    return torch.where(sign & ((codes & 0x07) != 0), -mag, mag)


def _expand_scale_torch(scale: torch.Tensor, width: int) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        scale = torch.exp2(scale.to(torch.float32) - 127.0)
    else:
        scale = scale.to(torch.float32)
    return torch.repeat_interleave(scale, 32, dim=-1)[..., :width]


def fp8_fp4_mega_moe_torch_ref(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: torch.Tensor,
    l1_scales: torch.Tensor,
    l2_weights: torch.Tensor,
    l2_scales: torch.Tensor,
    activation_clamp: float | None = None,
) -> torch.Tensor:
    x = x_fp8.float() * _expand_scale_torch(x_scale, x_fp8.shape[-1])
    l1 = _unpack_fp4_e2m1_torch(l1_weights) * _expand_scale_torch(
        l1_scales, l1_weights.shape[-1] * 2
    )
    l2 = _unpack_fp4_e2m1_torch(l2_weights) * _expand_scale_torch(
        l2_scales, l2_weights.shape[-1] * 2
    )

    num_tokens, hidden = x.shape
    intermediate = l2.shape[-1]
    out = torch.zeros((num_tokens, hidden), device=x.device, dtype=torch.float32)
    for token in range(num_tokens):
        for slot in range(topk_idx.shape[1]):
            expert = int(topk_idx[token, slot].item())
            if expert < 0:
                continue
            l1_out = torch.matmul(l1[expert], x[token])
            gate = l1_out[:intermediate]
            up = l1_out[intermediate:]
            if activation_clamp is not None:
                gate = gate.clamp(-activation_clamp, activation_clamp)
                up = up.clamp(-activation_clamp, activation_clamp)
            act = torch.nn.functional.silu(gate) * up
            out[token] += topk_weights[token, slot].float() * torch.matmul(
                l2[expert], act
            )
    return out
