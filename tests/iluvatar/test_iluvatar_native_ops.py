import torch
import pytest
from flag_gems.ops.iluvatar import mm, addmm, bmm, conv2d, mm_glu, flash_mla, flash_attn_varlen_fun

def test_mm():
    a = torch.randn(128, 256, dtype=torch.float16)
    b = torch.randn(256, 512, dtype=torch.float16)
    ref = torch.matmul(a, b)
    res = mm(a,b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_addmm():
    inp = torch.randn(128,512, dtype=torch.float16)
    m1 = torch.randn(128,256, dtype=torch.float16)
    m2 = torch.randn(256,512, dtype=torch.float16)
    ref = torch.addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    res = addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_bmm():
    a = torch.randn(16, 32, 64, dtype=torch.float16)
    b = torch.randn(16, 64, 48, dtype=torch.float16)
    ref = torch.bmm(a,b)
    res = bmm(a,b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_conv2d():
    x = torch.randn(4,16,32,32, dtype=torch.float16)
    w = torch.randn(32,16,3,3, dtype=torch.float16)
    bias = torch.randn(32, dtype=torch.float16)
    ref = torch.nn.functional.conv2d(x,w,bias,stride=[1,1],padding=[1,1])
    res = conv2d(x,w,bias,stride=[1,1],padding=[1,1])
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_mm_glu():
    a = torch.randn(64, 128, dtype=torch.float16)
    b = torch.randn(128, 256, dtype=torch.float16)
    out = torch.matmul(a,b)
    x, gate = out.chunk(2, -1)
    ref = x * torch.nn.functional.silu(gate)
    res = mm_glu(a,b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_flash_mla():
    q = torch.randn(2, 64, 128, dtype=torch.float16)
    k = torch.randn(2, 64, 128, dtype=torch.float16)
    v = torch.randn(2, 64, 128, dtype=torch.float16)
    softmax_scale = 0.125
    attn = torch.softmax(q @ k.transpose(-2,-1) * softmax_scale, dim=-1)
    ref = attn @ v
    res = flash_mla(q,k,v,softmax_scale, causal=False)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

def test_flash_attn_varlen_fun():
    q = torch.randn(512, 128, dtype=torch.float16)
    k = torch.randn(512, 128, dtype=torch.float16)
    v = torch.randn(512, 128, dtype=torch.float16)
    cu_seqlens_q = torch.tensor([0,128,384,512], dtype=torch.int64)
    cu_seqlens_k = torch.tensor([0,128,384,512], dtype=torch.int64)
    softmax_scale = 0.125
    res = flash_attn_varlen_fun(q, k, v, cu_seqlens_q, cu_seqlens_k, 256, 256, softmax_scale, causal=False)
    # 简单校验形状
    assert res.shape == q.shape
