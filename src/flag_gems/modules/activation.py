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

import logging

import torch
import torch.nn as nn

import flag_gems
from flag_gems.deprecated.silu_and_mul import silu_and_mul_merged

logger = logging.getLogger(__name__)

has_c_extension = False  # Disable C extension for now, as we have not implemented c++ wrapper for silu_and_mul yet.

__all__ = [
    "gems_silu_and_mul",
    "gems_silu_and_mul_merged",
    "GemsSiluAndMul",
]


def gems_silu_and_mul(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:

    # NOTE: Dynamo cannot trace logging.Logger methods
    # (torch._dynamo.exc.Unsupported 'logging.Logger method not supported
    # for non-export cases'), so this entry point must not log.
    # Debug-only removal; numerics/control flow unchanged.
    return flag_gems.silu_and_mul(x, y)


def gems_silu_and_mul_merged(x: torch.Tensor) -> torch.Tensor:
    return silu_and_mul_merged(x)


class GemsSiluAndMul(nn.Module):
    """
    Fused Silu and Mul activation function.
    The function computes torch.mul(torch.nn.functional.silu(x), y) in a fused way.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return gems_silu_and_mul(x, y)
