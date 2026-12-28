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

import importlib.util

from .cross_entropy_loss import cross_entropy_loss
from .matmul_bias_activation import matmul_bias_activation
from .matmuladd import matmuladd
from .moe_load_balance_loss import moe_load_balance_loss
from .sparse_attention import sparse_attn_triton

# Older MUSA Triton releases do not provide tensor descriptor support.
_HAS_TENSOR_DESCRIPTOR = (
    importlib.util.find_spec("triton.tools.tensor_descriptor") is not None
)

__all__ = [
    "cross_entropy_loss",
    "matmul_bias_activation",
    "moe_load_balance_loss",
    "sparse_attn_triton",
    "matmuladd",
]

if _HAS_TENSOR_DESCRIPTOR:
    from .w8a8_block_fp8_matmul import w8a8_block_fp8_matmul  # noqa: F401

    __all__.append("w8a8_block_fp8_matmul")
