import torch
from flag_gems.ops.iluvatar import mm, addmm, bmm, conv2d, mm_glu, flash_mla, flash_attn_varlen

def test_all_ops():
    # mm
    a = torch.randn(128, 256)
    b = torch.randn(256, 512)
    torch.testing.assert_close(mm(a,b), torch.matmul(a,b), rtol=1e-4, atol=1e-4)
