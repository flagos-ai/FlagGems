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

from .act_quant import act_quant_triton
from .add_rms_norm import add_rms_norm
from .concat_and_cache_mla import concat_and_cache_mla
from .cross_entropy_loss import cross_entropy_loss
from .fp8_paged_mqa_logits import fp8_paged_mqa_logits
from .fused_add_rms_norm import fused_add_rms_norm
from .geglu import dgeglu, geglu
from .instance_norm import instance_norm
from .per_token_group_quant_fp8 import per_token_group_quant_fp8
from .reglu import dreglu, reglu
from .reshape_and_cache_flash import reshape_and_cache_flash
from .rwkv_mm_sparsity import rwkv_mm_sparsity
from .swiglu import dswiglu, swiglu
from .w8a8_block_fp8_matmul import w8a8_block_fp8_matmul

__all__ = [
    "act_quant_triton",
    "add_rms_norm",
    "concat_and_cache_mla",
    "cross_entropy_loss",
    "dgeglu",
    "dreglu",
    "dswiglu",
    "fp8_paged_mqa_logits",
    "fused_add_rms_norm",
    "geglu",
    "instance_norm",
    "per_token_group_quant_fp8",
    "reglu",
    "reshape_and_cache_flash",
    "rwkv_mm_sparsity",
    "swiglu",
    "w8a8_block_fp8_matmul",
]
