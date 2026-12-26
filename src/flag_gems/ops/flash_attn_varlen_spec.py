import torch
from torch.library import Library, impl, impl_abstract

# 重点：FRAGMENT，不是 DEF！
lib = Library("flag_gems", "FRAGMENT")

lib.define(
    "flash_attn_varlen_fun("
    "Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor cu_k, "
    "float softmax_scale, int num_heads, int max_seqlen_q, int max_seqlen_k, "
    "bool causal=True) -> Tensor"
)


@impl_abstract("flag_gems::flash_attn_varlen_fun")
def flash_attn_varlen_fun_abstract(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    return torch.empty_like(q)


@impl(lib, "IX")
def flash_attn_varlen_fun_impl(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    out = torch.empty_like(q)
    # TODO: 后续填充FlagTree kernel
    return out


@impl(lib, "CPU")
def flash_attn_varlen_fun_cpu(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    raise NotImplementedError("flash_attn_varlen_fun only support IX backend")
