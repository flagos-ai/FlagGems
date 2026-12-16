import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    if HAS_ILUVATAR and q.device.type == "iluvatar":
        try:
            out = torch.empty_like(q)
            _iluvatar_ops.flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, out)
            return out
        except Exception:
            pass
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)
