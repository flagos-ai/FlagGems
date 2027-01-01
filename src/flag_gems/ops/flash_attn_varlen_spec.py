import torch

from flag_gems.utils.varlen_attention_ref import flash_attn_varlen_reference

lib = torch.library.Library("flag_gems", "FRAGMENT")

lib.define(
    "flash_attn_varlen_fun("
    "Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor cu_k, "
    "float softmax_scale, int num_heads, int max_seqlen_q, int max_seqlen_k, "
    "bool causal=True) -> Tensor"
)


@torch.library.register_fake("flag_gems::flash_attn_varlen_fun")
def flash_attn_varlen_fun_fake(
    q,
    k,
    v,
    cu_q,
    cu_k,
    softmax_scale,
    num_heads,
    max_seqlen_q,
    max_seqlen_k,
    causal=True,
):
    return torch.empty_like(q)


@torch.library.impl(lib, "flash_attn_varlen_fun", "CPU")
def flash_attn_varlen_fun_cpu(
    q,
    k,
    v,
    cu_q,
    cu_k,
    softmax_scale,
    num_heads,
    max_seqlen_q,
    max_seqlen_k,
    causal=True,
):
    return flash_attn_varlen_reference(
        q,
        k,
        v,
        cu_q,
        cu_k,
        softmax_scale,
        num_heads,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )


@torch.library.impl(lib, "flash_attn_varlen_fun", "PrivateUse1")
def flash_attn_varlen_fun_impl(
    q,
    k,
    v,
    cu_q,
    cu_k,
    softmax_scale,
    num_heads,
    max_seqlen_q,
    max_seqlen_k,
    causal=True,
):
    # Correctness fallback until the native FlagTree kernel is available.
    return flash_attn_varlen_reference(
        q,
        k,
        v,
        cu_q,
        cu_k,
        softmax_scale,
        num_heads,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )


__all__ = [
    "flash_attn_varlen_fun_cpu",
    "flash_attn_varlen_fun_impl",
]
