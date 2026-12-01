import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def flash_mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: torch.Tensor,
    softmax_scale: float
) -> torch.Tensor:
    """
    Iluvatar backend flash_mla kernel for LLM inference
    Second largest compute proportion after mm in LLM serving
    """
    return backends.iluvatar.flash_mla_kernel(q, k, v, block_table, seq_len, softmax_scale)
