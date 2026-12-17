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

from .add_rms_norm import add_rms_norm
from .beam_search_score import beam_search_score, beam_search_score_
from .bf16_paged_mqa_logits import (  # noqa: F401  (import triggers _install)
    bf16_paged_mqa_logits,
)
from .bin_topk import bucket_sort_topk_xpu  # noqa: F401  (import triggers _install)
from .bincount import bincount
from .concat_and_cache_mla import concat_and_cache_mla
from .cross_entropy_loss import cross_entropy_loss
from .flashmla_sparse import flash_mla_sparse_fwd
from .fused_add_rms_norm import fused_add_rms_norm
from .fused_deepseek_v4_qnorm_rope_kv_rope_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_insert,
)
from .geglu import dgeglu, geglu
from .gelu_and_mul import gelu_and_mul
from .get_paged_mqa_logits_metadata import get_paged_mqa_logits_metadata
from .get_scheduler_metadata import get_scheduler_metadata
from .hc_head_fused_kernel import (  # noqa: F401  (import triggers _install)
    hc_head_fused_kernel,
)
from .hc_split_sinkhorn import hc_split_sinkhorn  # noqa: F401
from .instance_norm import instance_norm
from .matmul_bias_activation import matmul_bias_activation
from .matmuladd import matmuladd
from .mhc_bwd import mhc_bwd  # noqa: F401  (import triggers _install)
from .mhc_post import mhc_post  # noqa: F401  (import triggers _install)
from .mhc_pre import mhc_pre  # noqa: F401  (import triggers _install)
from .moe_align_block_size import moe_align_block_size, moe_align_block_size_triton
from .outer import outer
from .per_token_group_quant_fp8 import (  # noqa: F401
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from .post_layer_norm_residual import post_layer_norm_residual
from .reglu import dreglu, reglu
from .reshape_and_cache import reshape_and_cache
from .reshape_and_cache_flash import reshape_and_cache_flash
from .rotary_embedding import apply_rotary_pos_emb
from .rwkv_ka_fusion import rwkv_ka_fusion
from .rwkv_mm_sparsity import rwkv_mm_sparsity
from .silu_and_mul import silu_and_mul, silu_and_mul_out
from .silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from .skip_layernorm import skip_layer_norm
from .sparse_attention import sparse_attn_triton
from .sparse_mla import (  # noqa: F401  (import triggers _install)
    triton_sparse_mla_fwd_interface,
)
from .swiglu import dswiglu, swiglu
from .topk_softmax import topk_softmax
from .weight_norm import weight_norm

__all__ = [
    "SUPPORTED_FP8_DTYPE",
    "get_paged_mqa_logits_metadata",
    "get_scheduler_metadata",
    "per_token_group_quant_fp8",
    "apply_rotary_pos_emb",
    "beam_search_score",
    "beam_search_score_",
    "bf16_paged_mqa_logits",
    "skip_layer_norm",
    "fused_add_rms_norm",
    "add_rms_norm",
    "silu_and_mul",
    "silu_and_mul_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "geglu",
    "dgeglu",
    "gelu_and_mul",
    "hc_split_sinkhorn",
    "cross_entropy_loss",
    "outer",
    "post_layer_norm_residual",
    "instance_norm",
    "weight_norm",
    "concat_and_cache_mla",
    "reshape_and_cache",
    "moe_align_block_size",
    "moe_align_block_size_triton",
    "reshape_and_cache_flash",
    "flash_mla_sparse_fwd",
    "topk_softmax",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
    "dreglu",
    "reglu",
    "matmul_bias_activation",
    "matmuladd",
    "sparse_attn_triton",
    "swiglu",
    "dswiglu",
    "bincount",
    "fused_deepseek_v4_qnorm_rope_kv_rope_insert",
]
