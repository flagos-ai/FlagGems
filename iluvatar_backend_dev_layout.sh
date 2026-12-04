#!/bin/bash
# Iluvatar backend actual development skeleton for FlagGems
# This script creates directory + stub source files under src/flag_gems/ops/iluvatar
set -e

BASE="src/flag_gems/ops/iluvatar"
TEST_BASE="tests/iluvatar"

mkdir -p ${BASE}/kernel
mkdir -p ${TEST_BASE}

# -------------------------- __init__.py --------------------------
cat > ${BASE}/__init__.py <<'PYEOF'
from .mm import mm
from .addmm import addmm
from .bmm import bmm
from .conv2d import conv2d
from .mm_glu import mm_glu
from .flash_mla import flash_mla
from .flash_attn_varlen_fun import flash_attn_varlen_fun

__all__ = [
    "mm",
    "addmm",
    "bmm",
    "conv2d",
    "mm_glu",
    "flash_mla",
    "flash_attn_varlen_fun",
]
PYEOF

# -------------------------- mm.py --------------------------
cat > ${BASE}/mm.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend high-performance mm kernel
    Speedup target: >=0.9 compared with baseline
    """
    assert a.is_contiguous()
    assert b.is_contiguous()
    out = torch.empty((a.size(0), b.size(1)), dtype=a.dtype, device=a.device)
    backends.iluvatar.mm_kernel(a, b, out)
    return out
PYEOF

# -------------------------- addmm.py --------------------------
cat > ${BASE}/addmm.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def addmm(input: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, beta=1.0, alpha=1.0) -> torch.Tensor:
    """
    Iluvatar backend high-performance addmm kernel
    Speedup target: >=0.9 compared with baseline
    """
    assert mat1.is_contiguous()
    assert mat2.is_contiguous()
    out = torch.empty_like(input)
    backends.iluvatar.addmm_kernel(input, mat1, mat2, beta, alpha, out)
    return out
PYEOF

# -------------------------- bmm.py --------------------------
cat > ${BASE}/bmm.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend high-performance bmm kernel
    Speedup target: >=0.9 compared with baseline
    """
    assert a.is_contiguous()
    assert b.is_contiguous()
    out = torch.empty((a.size(0), a.size(1), b.size(2)), dtype=a.dtype, device=a.device)
    backends.iluvatar.bmm_kernel(a, b, out)
    return out
PYEOF

# -------------------------- conv2d.py --------------------------
cat > ${BASE}/conv2d.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: list,
    padding: list,
    dilation: list,
    groups: int
) -> torch.Tensor:
    """
    Iluvatar backend high-performance conv2d kernel
    Speedup target: >=0.9 compared with baseline
    """
    out = backends.iluvatar.conv2d_kernel(x, weight, bias, stride, padding, dilation, groups)
    return out
PYEOF

# -------------------------- mm_glu.py --------------------------
cat > ${BASE}/mm_glu.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def mm_glu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    """
    Iluvatar backend high-performance mm + SwiGLU fused kernel
    Speedup target: >=0.85 compared with baseline
    """
    out = backends.iluvatar.mm_glu_kernel(x, weight, bias)
    return out
PYEOF

# -------------------------- flash_mla.py --------------------------
cat > ${BASE}/flash_mla.py <<'PYEOF'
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
PYEOF

# -------------------------- flash_attn_varlen_fun.py --------------------------
cat > ${BASE}/flash_attn_varlen_fun.py <<'PYEOF'
import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def flash_attn_varlen_fun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = True
) -> torch.Tensor:
    """
    Iluvatar backend varlen flash attention kernel
    Support variable-length sequence for Prefill & Decode
    """
    return backends.iluvatar.flash_attn_varlen_kernel(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal
    )
PYEOF

# -------------------------- C++ kernel: mm_kernel.cc --------------------------
cat > ${BASE}/kernel/mm_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor mm_kernel(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    IluvatarMMImpl(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        a.size(0),
        a.size(1),
        b.size(1),
        a.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm_kernel", &mm_kernel, "Iluvatar high-performance mm kernel");
}
CXXEOF

# -------------------------- C++ kernel: addmm_kernel.cc --------------------------
cat > ${BASE}/kernel/addmm_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor addmm_kernel(torch::Tensor input, torch::Tensor mat1, torch::Tensor mat2, double beta, double alpha, torch::Tensor out) {
    IluvatarAddmmImpl(
        input.data_ptr(),
        mat1.data_ptr(),
        mat2.data_ptr(),
        out.data_ptr(),
        beta,
        alpha,
        mat1.size(0),
        mat1.size(1),
        mat2.size(1),
        input.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("addmm_kernel", &addmm_kernel, "Iluvatar high-performance addmm kernel");
}
CXXEOF

# -------------------------- C++ kernel: bmm_kernel.cc --------------------------
cat > ${BASE}/kernel/bmm_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor bmm_kernel(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    IluvatarBMMImpl(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        a.size(0),
        a.size(1),
        a.size(2),
        b.size(2),
        a.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bmm_kernel", &bmm_kernel, "Iluvatar high-performance bmm kernel");
}
CXXEOF

# -------------------------- C++ kernel: conv2d_kernel.cc --------------------------
cat > ${BASE}/kernel/conv2d_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor conv2d_kernel(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    auto out = IluvatarConv2dImpl(
        x.data_ptr(),
        weight.data_ptr(),
        bias.defined() ? bias.data_ptr() : nullptr,
        stride, padding, dilation, groups,
        x.sizes(), weight.sizes(),
        x.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv2d_kernel", &conv2d_kernel, "Iluvatar high-performance conv2d kernel");
}
CXXEOF

# -------------------------- C++ kernel: mm_glu_kernel.cc --------------------------
cat > ${BASE}/kernel/mm_glu_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor mm_glu_kernel(torch::Tensor x, torch::Tensor weight, torch::optional<torch::Tensor> bias_opt) {
    void* bias_ptr = nullptr;
    if (bias_opt.has_value()) {
        bias_ptr = bias_opt.value().data_ptr();
    }
    auto out = IluvatarMMGluImpl(
        x.data_ptr(),
        weight.data_ptr(),
        bias_ptr,
        x.sizes(),
        weight.sizes(),
        x.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm_glu_kernel", &mm_glu_kernel, "Iluvatar high-performance mm+SwiGLU fused kernel");
}
CXXEOF

# -------------------------- C++ kernel: flash_mla_kernel.cc --------------------------
cat > ${BASE}/kernel/flash_mla_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor flash_mla_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor block_table,
    torch::Tensor seq_len,
    double softmax_scale
) {
    auto out = IluvatarFlashMLAImpl(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        block_table.data_ptr(),
        seq_len.data_ptr(),
        softmax_scale,
        q.sizes(),
        q.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_mla_kernel", &flash_mla_kernel, "Iluvatar flash mla kernel for LLM decode");
}
CXXEOF

# -------------------------- C++ kernel: flash_attn_varlen_kernel.cc --------------------------
cat > ${BASE}/kernel/flash_attn_varlen_kernel.cc <<'CXXEOF'
#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor flash_attn_varlen_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor cu_seqlens_q,
    torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    double softmax_scale,
    bool causal
) {
    auto out = IluvatarFlashAttnVarlenImpl(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        cu_seqlens_q.data_ptr(),
        cu_seqlens_k.data_ptr(),
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        q.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attn_varlen_kernel", &flash_attn_varlen_kernel, "Iluvatar varlen flash attention kernel");
}
CXXEOF

# -------------------------- Test template: test_mm.py --------------------------
cat > ${TEST_BASE}/test_mm.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import mm

@pytest.mark.iluvatar
def test_mm():
    torch.manual_seed(0)
    a = torch.randn(128, 256, device="iluvatar", dtype=torch.float16)
    b = torch.randn(256, 64, device="iluvatar", dtype=torch.float16)
    ref = torch.matmul(a, b)
    res = mm(a, b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
PYEOF

# -------------------------- Test template: test_addmm.py --------------------------
cat > ${TEST_BASE}/test_addmm.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import addmm

@pytest.mark.iluvatar
def test_addmm():
    torch.manual_seed(0)
    inp = torch.randn(128,64, device="iluvatar", dtype=torch.float16)
    m1 = torch.randn(128,256, device="iluvatar", dtype=torch.float16)
    m2 = torch.randn(256,64, device="iluvatar", dtype=torch.float16)
    ref = torch.addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    res = addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
PYEOF

# -------------------------- Test template: test_bmm.py --------------------------
cat > ${TEST_BASE}/test_bmm.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import bmm

@pytest.mark.iluvatar
def test_bmm():
    torch.manual_seed(0)
    a = torch.randn(16, 128, 32, device="iluvatar", dtype=torch.float16)
    b = torch.randn(16, 32, 64, device="iluvatar", dtype=torch.float16)
    ref = torch.bmm(a, b)
    res = bmm(a, b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
PYEOF

# -------------------------- Test template: test_conv2d.py --------------------------
cat > ${TEST_BASE}/test_conv2d.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import conv2d

@pytest.mark.iluvatar
def test_conv2d():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 32, 32, device="iluvatar", dtype=torch.float16)
    w = torch.randn(32, 16, 3, 3, device="iluvatar", dtype=torch.float16)
    bias = torch.randn(32, device="iluvatar", dtype=torch.float16)
    ref = torch.nn.functional.conv2d(x, w, bias, stride=[1,1], padding=[1,1], dilation=[1,1], groups=1)
    res = conv2d(x, w, bias, stride=[1,1], padding=[1,1], dilation=[1,1], groups=1)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
PYEOF

# -------------------------- Test template: test_mm_glu.py --------------------------
cat > ${TEST_BASE}/test_mm_glu.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import mm_glu

@pytest.mark.iluvatar
def test_mm_glu():
    torch.manual_seed(0)
    x = torch.randn(128, 256, device="iluvatar", dtype=torch.float16)
    w = torch.randn(256, 128*2, device="iluvatar", dtype=torch.float16)
    bias = torch.randn(128*2, device="iluvatar", dtype=torch.float16)
    out = mm_glu(x, w, bias)
    raw = x @ w + bias
    gate, val = raw.chunk(2, dim=-1)
    ref = val * torch.nn.functional.silu(gate)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
PYEOF

# -------------------------- Test template: test_flash_mla.py --------------------------
cat > ${TEST_BASE}/test_flash_mla.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import flash_mla

@pytest.mark.iluvatar
def test_flash_mla():
    torch.manual_seed(0)
    q = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    k = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    v = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    block_table = torch.arange(1024, device="iluvatar", dtype=torch.int32)
    seq_len = torch.tensor([1024], device="iluvatar", dtype=torch.int32)
    scale = 1.0 / (128 ** 0.5)
    out = flash_mla(q, k, v, block_table, seq_len, scale)
    assert out.shape == q.shape
PYEOF

# -------------------------- Test template: test_flash_attn_varlen.py --------------------------
cat > ${TEST_BASE}/test_flash_attn_varlen.py <<'PYEOF'
import torch
import pytest
from flag_gems.ops.iluvatar import flash_attn_varlen_fun

@pytest.mark.iluvatar
def test_flash_attn_varlen():
    torch.manual_seed(0)
    q = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    k = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    v = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    cu_q = torch.tensor([0,256,512], device="iluvatar", dtype=torch.int32)
    cu_k = torch.tensor([0,256,512], device="iluvatar", dtype=torch.int32)
    max_q = 256
    max_k = 256
    scale = 1.0 / (64 ** 0.5)
    out = flash_attn_varlen_fun(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal=True)
    assert out.shape == q.shape
PYEOF

echo "===== Iluvatar backend source skeleton created ====="
echo "src/flag_gems/ops/iluvatar/"
echo "tests/iluvatar/"
