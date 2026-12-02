"""
Unified test suite for Iluvatar backend skeleton
All ops fallback to torch native when kernel not implemented
"""
import torch
from flag_gems.ops.iluvatar import mm, addmm, bmm, conv2d, mm_glu, flash_mla, flash_attn_varlen

def test_all_ops():
    # mm
    a = torch.randn(128, 256)
    b = torch.randn(256, 512)
    torch.testing.assert_close(mm(a,b), torch.matmul(a,b), atol=1e-4)

    # addmm
    bias = torch.randn(128,512)
    torch.testing.assert_close(addmm(bias,a,b), torch.addmm(bias,a,b), atol=1e-4)

    # bmm
    a3 = torch.randn(8,32,64)
    b3 = torch.randn(8,64,16)
    torch.testing.assert_close(bmm(a3,b3), torch.bmm(a3,b3), atol=1e-4)

    # conv2d
    x = torch.randn(2,16,16,16)
    w = torch.randn(32,16,3,3)
    bias = torch.randn(32)
    ref_conv = torch.nn.functional.conv2d(x,w,bias,stride=(1,1),padding=(1,1))
    out_conv = conv2d(x,w,bias,stride=(1,1),padding=(1,1))
    torch.testing.assert_close(out_conv, ref_conv, atol=1e-4)

    # mm_glu
    xg = torch.randn(128,256)
    wg = torch.randn(256,1024)
    y = torch.matmul(xg,wg)
    gate,val = y.chunk(2,-1)
    ref_glu = val * torch.nn.functional.silu(gate)
    torch.testing.assert_close(mm_glu(xg,wg), ref_glu, atol=1e-4)

    # flash mla
    q = torch.randn(2,64,8,32)
    k = torch.randn(2,64,8,32)
    v = torch.randn(2,64,8,32)
    ref_attn = torch.nn.functional.scaled_dot_product_attention(q,k,v)
    torch.testing.assert_close(flash_mla(q,k,v), ref_attn, atol=1e-3)

if __name__ == "__main__":
    test_all_ops()
    print("All Iluvatar skeleton tests passed")
