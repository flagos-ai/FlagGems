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

import importlib
import json
from types import SimpleNamespace

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def nvidia_w8a8_fp8_available() -> bool:
    return flag_gems.vendor_name == "nvidia" and scaled_mm_backend_available()


def mthreads_w8a8_fp8_available() -> bool:
    return flag_gems.vendor_name == "mthreads" and scaled_mm_backend_available()


def scaled_mm_backend_available() -> bool:
    return {"mm_w8a8_fp8", "mm_w8a8_fp8_out"} <= vars(flag_gems).keys()


def _external_scales(a, b, rowwise=False):
    if rowwise:
        sa = torch.linspace(0.25, 1.0, a.shape[0] * 2, device=a.device)[::2]
        sb = torch.linspace(0.5, 1.5, b.shape[1] * 3, device=b.device)[::3]
        return sa, sb
    return (
        torch.full((), 0.5, device=a.device, dtype=torch.float32),
        torch.full((1, 1), 1.5, device=b.device, dtype=torch.float32),
    )


def _scaled_fp8_reference(a, b, sa, sb):
    return (a.float() @ b.float()) * sa.reshape(-1, 1) * sb.reshape(1, -1)


@pytest.mark.mm_w8a8
@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 16, 16),
        (2, 32, 32),
        (8, 64, 64),
        (16, 128, 64),
        (32, 128, 128),
        (64, 256, 128),
        (128, 256, 256),
        (192, 512, 512),
        (256, 768, 1024),
        (512, 1024, 1024),
        # Qwen3.5-35B-A3B-p32768d1024 families from FlagGems#3821
        (16, 1, 2048),
        (16, 64, 2048),
        (16, 256, 2048),
        (16, 1024, 2048),
        (16, 2048, 512),
        (16, 2048, 4096),
        (16, 9216, 2048),
        (16, 12288, 2048),
        (1, 248320, 2048),
    ],
)
@pytest.mark.skipif(
    not scaled_mm_backend_available(),
    reason="mm_w8a8_fp8 requires a registered FP8 backend",
)
def test_mm_w8a8_fp8(M, N, K):
    dtype = torch.bfloat16
    torch.manual_seed(0)

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    mat1, mat2 = mat1.to(torch.float8_e4m3fn), mat2.to(torch.float8_e4m3fn)
    sa, sb = _external_scales(mat1, mat2)
    args = (mat1, mat2, sa, sb)
    ref_out = utils.to_reference(_scaled_fp8_reference(*args), True)

    res_out = flag_gems.mm_w8a8_fp8(*args, out_dtype=dtype)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    res_out_reused = flag_gems.mm_w8a8_fp8_out(*args, out=out)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)
    utils.gems_assert_close(res_out_reused, ref_out, dtype, reduce_dim=K)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 64, 4096),
        (1, 512, 4096),
        (2, 64, 4096),
        (1, 4096, 1024),
        (2, 4096, 1024),
        (2, 512, 4096),
        (1, 1536, 4096),
        (2, 1536, 4096),
        (56, 256, 2048),
        (16, 16, 2048),
        (24, 16, 2048),
        (32, 16, 2048),
        (33, 16, 2048),
        (96, 16, 2048),
        (128, 16, 2048),
        (64, 64, 4096),
        (1, 8192, 1024),
        (128, 256, 2048),
        (512, 256, 2048),
        (16, 512, 7168),
        (64, 64, 7168),
        (256, 512, 7168),
        (512, 512, 7168),
        (24, 3072, 1536),
        (24, 2048, 1024),
        (64, 2560, 4096),
        (64, 512, 4096),
        (100, 1536, 4096),
        (16384, 16, 4096),
        (4, 62080, 2048),
        (8, 20480, 7168),
        (2048, 1536, 1536),
        (2048, 3072, 2048),
    ],
)
def test_mm_w8a8_fp8_mthreads_repeated_outputs(M, N, K):
    torch.manual_seed(42)
    output = torch.empty((M, N), device=flag_gems.device, dtype=torch.bfloat16)
    for _ in range(3):
        lhs = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
        rhs = torch.randn((N, K), device=lhs.device).to(lhs.dtype).T
        lhs_scale, rhs_scale = _external_scales(lhs, rhs)
        reference = utils.to_reference(
            _scaled_fp8_reference(lhs, rhs, lhs_scale, rhs_scale), True
        )
        actual = flag_gems.mm_w8a8_fp8_out(lhs, rhs, lhs_scale, rhs_scale, out=output)
        utils.gems_assert_close(actual, reference, output.dtype, reduce_dim=K)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 1, 1),
        (7, 33, 15),
        (16, 128, 64),
        (31, 65, 129),
        (32, 64, 7168),
        (64, 256, 7168),
        (128, 256, 4096),
        (256, 768, 1024),
        (512, 1024, 2048),
        (64, 64, 32768),
        (32, 1024, 8192),
        (128, 1024, 16384),
        (256, 256, 32768),
        (512, 1024, 8192),
        (192, 768, 8193),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("column_major", [True, False])
@pytest.mark.parametrize("rowwise", [False, True])
def test_mm_w8a8_fp8_mthreads_prequantized(M, N, K, dtype, column_major, rowwise):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(dtype)
    b = torch.randn((N, K) if column_major else (K, N), device=flag_gems.device).to(
        dtype
    )
    if column_major:
        b = b.T
    sa, sb = _external_scales(a, b, rowwise)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    out_storage = torch.empty((M, N * 2), device=a.device, dtype=torch.bfloat16)
    out = out_storage[:, ::2]
    result = flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    assert result is out
    torch.testing.assert_close(result, ref.to(out.dtype), rtol=0.016, atol=0.01)
    result_fp32 = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.float32)
    torch.testing.assert_close(result_fp32, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("M,N,K", [(256, 256, 8192), (128, 1024, 16384)])
@pytest.mark.parametrize("scalar_a", [False, True])
def test_mm_w8a8_fp8_mthreads_large_k_scales(M, N, K, scalar_a):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=flag_gems.device).to(a.dtype).T
    row_a, row_b = _external_scales(a, b, rowwise=True)
    tensor_a, tensor_b = _external_scales(a, b)
    sa = tensor_a if scalar_a else row_a[:, None]
    sb = row_b[None, :] if scalar_a else tensor_b
    ref = _scaled_fp8_reference(a, b, sa, sb)
    result = flag_gems.mm_w8a8_fp8(
        a, b, scale_a=sa, scale_b=sb, out_dtype=torch.float32
    )
    torch.testing.assert_close(result, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 4096, 1024),
        (1, 1536, 4096),
        (1, 64, 4096),
        (1, 4, 16384),
        (2, 1536, 4096),
        (4, 16160, 7168),
        (512, 1, 2048),
        (64, 4, 16384),
        (64, 1536, 4096),
        (100, 1536, 4096),
    ],
)
@pytest.mark.parametrize("rowwise", [False, True])
def test_mm_w8a8_fp8_mthreads_skinny_epilogue(M, N, K, rowwise):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise)
    sr = torch.linspace(0.75, 1.25, M, device=a.device)
    for dtype in (torch.bfloat16, torch.float32):
        bias = torch.linspace(-0.25, 0.25, N, device=a.device).to(dtype)
        storage = torch.empty((M, N * 2), device=a.device, dtype=dtype)
        out = storage[:, ::2]
        result = flag_gems.mm_w8a8_fp8_out(
            a, b, sa, sb, bias=bias, scale_result=sr, out=out
        )
        assert result is out
        ref = (_scaled_fp8_reference(a, b, sa, sb) + bias.float()) / sr[:, None]
        rtol, atol = (5e-4, 0.003) if dtype == torch.float32 else (0.016, 0.01)
        torch.testing.assert_close(result, ref.to(dtype), rtol=rtol, atol=atol)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("N", [384, 1024, 2048, 4096])
def test_mm_w8a8_fp8_mthreads_dense_reuse(N):
    torch.manual_seed(42)
    a = torch.randn((N, N), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, N), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b)
    out = torch.empty((N, N), device=a.device, dtype=torch.bfloat16)
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            a.copy_(torch.randn(a.shape, device=a.device).to(a.dtype))
            b.copy_(torch.randn(b.shape, device=b.device).to(b.dtype))
            sa.mul_(0.75)
            sb.mul_(1.25)
            result = flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
            assert result is out
            ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
            torch.testing.assert_close(result, ref, rtol=0.016, atol=0.01)
    torch.musa.current_stream().wait_stream(stream)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
@pytest.mark.parametrize("M,N,K", [(32, 64, 128), (256, 256, 8192)])
def test_mm_w8a8_fp8_graph_updates(M, N, K):
    _check_graph_updates(M, N, K, rowwise=True)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (64, 256, 2047),
        (64, 384, 2047),
        (65, 257, 2049),
        (16384, 1, 4096),
        (512, 256, 2048),
        (64, 384, 7168),
        (512, 512, 512),
        (144, 4096, 1024),
        (8192, 1536, 1024),
        (16384, 1536, 1536),
        (16384, 7168, 1024),
        (16384, 2048, 4096),
        (4096, 4096, 4096),
        (100, 16160, 7168),
        (97, 32768, 2048),
        (100, 20480, 7168),
        (96, 33024, 2048),
        (16384, 2048, 512),
    ],
)
def test_mm_w8a8_fp8_mthreads_scalar_graph_updates(M, N, K):
    _check_graph_updates(M, N, K, rowwise=False)


def _check_graph_updates(M, N, K, rowwise):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame exposes no torch.musa/CUDA-graph stream backend for this test"
        )
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=flag_gems.device).to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise=rowwise)
    out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    backend = torch.cuda if flag_gems.device == "cuda" else torch.musa
    graph_cls = backend.CUDAGraph if flag_gems.device == "cuda" else backend.MUSAGraph
    stream = backend.Stream()
    stream.wait_stream(backend.current_stream())
    with backend.stream(stream):
        for _ in range(3):
            flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
        graph = graph_cls()
        with backend.graph(graph):
            flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    backend.current_stream().wait_stream(stream)
    for _ in range(2):
        a.copy_(torch.randn(a.shape, device=a.device).to(a.dtype))
        b.copy_(torch.randn(b.shape, device=b.device).to(b.dtype))
        sa.mul_(1.3)
        sb.mul_(0.7)
        graph.replay()
        ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
        torch.testing.assert_close(out, ref, rtol=0.016, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
def test_mm_w8a8_fp8_empty():
    for m, n, k in [(0, 32, 16), (32, 0, 16), (32, 16, 0)]:
        a = torch.empty((m, k), device=flag_gems.device, dtype=torch.float8_e4m3fn)
        b = torch.empty((k, n), device=flag_gems.device, dtype=a.dtype)
        sa, sb = _external_scales(a, b)
        result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.bfloat16)
        torch.testing.assert_close(
            result, torch.zeros((m, n), device=a.device, dtype=torch.bfloat16)
        )


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
@pytest.mark.parametrize(
    "out_dtype", [torch.float16, torch.float8_e4m3fn, torch.float8_e5m2]
)
def test_mm_w8a8_fp8_output_dtype(out_dtype):
    a = torch.randn((64, 32), device=flag_gems.device).to(torch.float8_e4m3fn).T
    b = torch.randn((64, 32), device=flag_gems.device).to(a.dtype)
    sa, sb = _external_scales(a, b)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=out_dtype)
    assert result.dtype == out_dtype
    torch.testing.assert_close(
        result.float(), ref.to(out_dtype).float(), rtol=0.001, atol=0.002
    )


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
def test_mm_w8a8_fp8_independent_and_invalid_out():
    a = torch.randn((64, 32), device=flag_gems.device).to(torch.float8_e4m3fn).T
    b = torch.randn((64, 32), device=flag_gems.device).to(a.dtype)
    sa, sb = _external_scales(a, b)
    ref = _scaled_fp8_reference(a, b, sa, sb).to(torch.bfloat16)
    first = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.bfloat16)
    second = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.bfloat16)
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, ref, rtol=0.016, atol=0.01)
    out = torch.empty((0,), device=a.device, dtype=torch.bfloat16)
    assert flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out) is out
    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.01)
    with pytest.raises(ValueError, match="out_dtype must match out.dtype"):
        flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out_dtype=torch.float32, out=out)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_mm_w8a8_fp8_mthreads_broadcast(dtype):
    a = torch.randn((1, 64), device=flag_gems.device).to(dtype).expand(32, 64)
    b = torch.randn((64, 1), device=flag_gems.device).to(dtype).expand(64, 32)
    sa = torch.full((1,), 0.5, device=a.device).expand(32)
    sb = torch.full((1,), 1.5, device=b.device).expand(32)
    ref = _scaled_fp8_reference(a, b, sa, sb).to(torch.bfloat16)
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.bfloat16)
    torch.testing.assert_close(result, ref, rtol=0.016, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
@pytest.mark.parametrize("out_variant", [False, True])
def test_mm_w8a8_fp8_invalid_inputs_and_scales(out_variant):
    a = torch.randn((32, 64), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((64, 16), device=flag_gems.device).to(a.dtype)
    sa, sb = _external_scales(a, b)
    if out_variant:
        op = flag_gems.mm_w8a8_fp8_out
        kwargs = {"out": torch.empty((32, 16), device=a.device, dtype=torch.bfloat16)}
    else:
        op = flag_gems.mm_w8a8_fp8
        kwargs = {}

    with pytest.raises(TypeError):
        op(a, b, **kwargs)
    with pytest.raises(TypeError):
        op(a, b, sa, **kwargs)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        with pytest.raises(TypeError, match="requires FP8 inputs"):
            op(a.to(dtype), b, sa, sb, **kwargs)
        with pytest.raises(TypeError, match="requires FP8 inputs"):
            op(a, b.to(dtype), sa, sb, **kwargs)

    for invalid in (None, 1.0, sa.to(torch.float16)):
        with pytest.raises(TypeError, match="scale_a must be a float32 tensor"):
            op(a, b, invalid, sb, **kwargs)
        with pytest.raises(TypeError, match="scale_b must be a float32 tensor"):
            op(a, b, sa, invalid, **kwargs)
    with pytest.raises(ValueError, match="scale_a must be on the same device"):
        op(a, b, sa.cpu(), sb, **kwargs)
    with pytest.raises(ValueError, match="scale_b must be on the same device"):
        op(a, b, sa, sb.cpu(), **kwargs)
    for shape in ((2,), (1, 32), (32, 2), (1, 1, 1)):
        invalid = torch.ones(shape, device=a.device)
        with pytest.raises(ValueError, match="scale_a must be a scalar"):
            op(a, b, invalid, sb, **kwargs)
    for shape in ((2,), (16, 1), (16, 2), (1, 1, 1)):
        invalid = torch.ones(shape, device=b.device)
        with pytest.raises(ValueError, match="scale_b must be a scalar"):
            op(a, b, sa, invalid, **kwargs)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not scaled_mm_backend_available(), reason="FP8 scaled MM backend")
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_mm_w8a8_fp8_scalar_shapes(shape):
    a = torch.randn((32, 128), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((64, 128), device=flag_gems.device).to(a.dtype).T
    sa = torch.full(shape, 0.7, device=a.device)
    sb = torch.full(shape, 1.3, device=b.device)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.float32)
    torch.testing.assert_close(result, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("M,N,K", [(32, 64, 128), (32, 64, 8192)])
@pytest.mark.parametrize(
    "out_dtype", [None, torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("result_scale", ["none", "scalar", "row"])
@pytest.mark.parametrize("use_fast_accum", [False, True])
def test_mm_w8a8_fp8_mthreads_scaled_mm_interface(
    M, N, K, out_dtype, result_scale, use_fast_accum
):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b)
    bias_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    bias = torch.randn((N,), device=a.device, dtype=bias_dtype)
    sr = None
    if result_scale == "scalar":
        sr = torch.full((1,), 2.0, device=a.device)
    elif result_scale == "row":
        sr = torch.linspace(1.0, 2.0, M, device=a.device)
    kwargs = dict(
        input=a,
        mat2=b,
        scale_a=sa,
        scale_b=sb,
        bias=bias,
        scale_result=sr,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )
    expected = torch._scaled_mm(**kwargs)
    actual = flag_gems.mm_w8a8_fp8(**kwargs)
    assert actual.dtype == (a.dtype if out_dtype is None else out_dtype)
    ref = _scaled_fp8_reference(a, b, sa, sb) + bias.float()
    if sr is not None:
        ref /= sr.reshape(-1, 1)
    ref = ref.to(actual.dtype).float()
    rtol, atol = (0.125, 0.125) if out_dtype is None else (0.016, 0.01)
    if out_dtype == torch.float32:
        rtol, atol = 5e-4, 0.003
    torch.testing.assert_close(actual.float(), ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
    out = torch.empty_like(actual)
    # Optional arguments retain the same positional order as aten::_scaled_mm.
    reused = flag_gems.mm_w8a8_fp8_out(
        a, b, sa, sb, bias, sr, out_dtype, use_fast_accum, out=out
    )
    assert reused is out
    torch.testing.assert_close(reused.float(), actual.float(), rtol=0, atol=0)
    assert flag_gems.mm_w8a8_fp8(**kwargs, out=out) is out
    torch.testing.assert_close(out.float(), actual.float(), rtol=0, atol=0)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_mm_w8a8_fp8_mthreads_default_dtype(dtype):
    a = torch.ones((16, 32), device=flag_gems.device).to(dtype)
    b = torch.ones((16, 32), device=a.device).to(dtype).T
    sa = torch.full((1,), 0.5, device=a.device)
    sb = torch.full((1,), 0.25, device=a.device)
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb)
    assert result.dtype == dtype
    torch.testing.assert_close(
        result.float(), torch.full((16, 16), 4.0, device=a.device)
    )


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
def test_mm_w8a8_fp8_mthreads_invalid_epilogue():
    a = torch.ones((16, 32), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.ones((32, 16), device=a.device).to(a.dtype)
    sa, sb = _external_scales(a, b)
    with pytest.raises(TypeError, match="use_fast_accum must be a bool"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, use_fast_accum=1)
    with pytest.raises(TypeError, match="bias has an unsupported dtype"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, bias=torch.ones(16, device=a.device))
    with pytest.raises(ValueError, match="bias must contain N elements"):
        flag_gems.mm_w8a8_fp8(
            a, b, sa, sb, bias=torch.ones(15, device=a.device).bfloat16()
        )
    with pytest.raises(ValueError, match="bias must contain N elements"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, bias=torch.ones(16, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="scale_result must be a float32 tensor"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, scale_result=2.0)
    with pytest.raises(ValueError, match="scale_result must be on the same device"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, scale_result=torch.ones(1))
    with pytest.raises(ValueError, match="scale_result must be a scalar"):
        flag_gems.mm_w8a8_fp8(a, b, sa, sb, scale_result=torch.ones(2, device=a.device))


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend")
@pytest.mark.parametrize("K", [0, 128, 8192])
def test_mm_w8a8_fp8_mthreads_strided_epilogue(K):
    a = torch.ones((32, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.ones((64, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b)
    bias = torch.arange(128, device=a.device, dtype=torch.float32)[::2]
    sr = torch.linspace(1.0, 2.0, 64, device=a.device)[::2, None]
    out = torch.empty((32, 128), device=a.device)[:, ::2]
    ref = (_scaled_fp8_reference(a, b, sa, sb) + bias) / sr
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, bias=bias, scale_result=sr, out=out)
    assert result is out
    torch.testing.assert_close(result, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not nvidia_w8a8_fp8_available(), reason="Hopper FP8 backend")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 1, 1),
        (7, 33, 15),
        (31, 65, 129),
        (32, 64, 7168),
        (128, 256, 8192),
        (192, 768, 8193),
        (256, 256, 16384),
        (256, 768, 1024),
        (512, 1024, 2048),
        (16, 9216, 2048),
        (129, 272, 6144),
        (256, 128, 16),
    ],
)
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("rowwise", [False, True])
@pytest.mark.parametrize("e5_operand", [None, "a", "b"])
def test_mm_w8a8_fp8_hopper_external_scales(M, N, K, column_major, rowwise, e5_operand):
    torch.manual_seed(42)
    ad = torch.float8_e5m2 if e5_operand == "a" else torch.float8_e4m3fn
    bd = torch.float8_e5m2 if e5_operand == "b" else torch.float8_e4m3fn
    a = torch.randn((M, K), device=flag_gems.device).to(ad)
    b = torch.randn((N, K) if column_major else (K, N), device=a.device).to(bd)
    if column_major:
        b = b.T
    sa, sb = _external_scales(a, b, rowwise)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    out = torch.empty((M, N * 2), device=a.device, dtype=torch.bfloat16)[:, ::2]
    for _ in range(2):
        assert flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out) is out
        torch.testing.assert_close(out, ref.to(out.dtype), rtol=0.016, atol=0.01)
    result = flag_gems.mm_w8a8_fp8(a, b, sa, sb, out_dtype=torch.float32)
    torch.testing.assert_close(result, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not nvidia_w8a8_fp8_available(), reason="Hopper FP8 backend")
@pytest.mark.parametrize("M,N,K", [(32, 64, 128), (256, 256, 8192)])
@pytest.mark.parametrize(
    "out_dtype", [None, torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("with_scale_result", [False, True])
@pytest.mark.parametrize("use_fast_accum", [False, True])
def test_mm_w8a8_fp8_hopper_torch_interface(
    M, N, K, out_dtype, with_scale_result, use_fast_accum
):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b)
    bias = None
    if out_dtype != torch.float32:
        bias_dtype = torch.float16 if out_dtype == torch.float16 else torch.bfloat16
        bias = torch.randn((N,), device=a.device, dtype=bias_dtype)
    sr = torch.full((1,), 2.0, device=a.device) if with_scale_result else None
    kwargs = dict(
        input=a,
        mat2=b,
        scale_a=sa,
        scale_b=sb,
        bias=bias,
        scale_result=sr,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )
    # Our implementation retains FP32 promotion for both values of the hint.
    expected = torch._scaled_mm(**{**kwargs, "use_fast_accum": False})
    actual = flag_gems.mm_w8a8_fp8(**kwargs)
    assert actual.dtype == (a.dtype if out_dtype is None else out_dtype)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    if bias is not None:
        ref += bias.float()
    ref = ref.to(actual.dtype).float()
    rtol, atol = (0.125, 0.125) if out_dtype is None else (0.016, 0.01)
    if out_dtype == torch.float32:
        rtol, atol = 5e-4, 0.003
    torch.testing.assert_close(actual.float(), ref, rtol=rtol, atol=atol)
    if out_dtype is None:
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=rtol, atol=atol
        )
    else:
        # cuBLAS FP8 accumulation differs near cancellation even with fast_accum=False.
        # Keep the strict elementwise check against the FP32 reference above.
        relative_error = torch.linalg.vector_norm(actual.float() - expected.float()) / (
            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
        )
        assert relative_error < (0.005 if out_dtype == torch.bfloat16 else 0.001)
    out = torch.empty_like(actual)
    assert flag_gems.mm_w8a8_fp8(**kwargs, out=out) is out
    torch.testing.assert_close(out.float(), actual.float(), rtol=rtol, atol=atol)
    assert (
        flag_gems.mm_w8a8_fp8_out(
            a, b, sa, sb, bias, sr, out_dtype, use_fast_accum, out=out
        )
        is out
    )
    torch.testing.assert_close(out.float(), actual.float(), rtol=rtol, atol=atol)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(not nvidia_w8a8_fp8_available(), reason="Hopper FP8 backend")
@pytest.mark.parametrize("M,N,K", [(32, 64, 128), (256, 256, 8192)])
def test_mm_w8a8_fp8_hopper_torch_rowwise(M, N, K):
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa = torch.linspace(0.5, 1.0, M, device=a.device)[:, None]
    sb = torch.linspace(1.0, 1.5, N, device=a.device)[None, :]
    kwargs = dict(out_dtype=torch.bfloat16)
    expected = torch._scaled_mm(a, b, sa, sb, **kwargs)
    actual = flag_gems.mm_w8a8_fp8(a, b, sa, sb, **kwargs)
    ref = _scaled_fp8_reference(a, b, sa, sb).to(actual.dtype)
    torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.01)
    relative_error = torch.linalg.vector_norm(actual.float() - expected.float()) / (
        torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
    )
    assert relative_error < 0.005


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize("M,N,K", [(32, 64, 128), (16, 4096, 1280)])
@pytest.mark.parametrize("scale_layout", ["contiguous", "strided", "broadcast"])
def test_mm_w8a8_fp8_hygon_scale_stride(M, N, K, scale_layout):
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise=True)
    if scale_layout == "contiguous":
        sa, sb = sa.contiguous(), sb.contiguous()
    elif scale_layout == "broadcast":
        sa, sb = sa[:1].expand(M), sb[:1].expand(N)
    ref = _scaled_fp8_reference(a, b, sa, sb)
    for dtype in (torch.bfloat16, torch.float32):
        out = torch.empty((M, N), device=a.device, dtype=dtype)
        result = flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
        assert result is out
        torch.testing.assert_close(result, ref.to(dtype), rtol=0.01, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_family_pruning():
    import triton

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    meta = dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=256, GROUP_M=8, SPLIT_K=8)
    stream = triton.Config({**meta, "FAMILY": 0}, num_warps=4, num_stages=2)
    tiled = triton.Config({**meta, "FAMILY": 1}, num_warps=1, num_stages=2)
    invalid_tiled = triton.Config({**meta, "FAMILY": 1}, num_warps=4, num_stages=2)
    invalid_family = triton.Config({**meta, "FAMILY": 2}, num_warps=1, num_stages=2)
    configs = [stream, tiled, invalid_tiled, invalid_family]
    assert op._prune(configs, dict(M=8, N=512, K=4096)) == [stream, tiled]
    assert tiled not in op._prune(configs, dict(M=16, N=1792, K=5120))
    # A short K cannot support eight nonempty partitions.
    assert not op._prune(configs, dict(M=8, N=512, K=128))


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize("family", [0, 1])
@pytest.mark.parametrize("split_k", [1, 8])
@pytest.mark.parametrize("K", [4096, 4128])
def test_mm_w8a8_fp8_hygon_families_graph(family, split_k, K):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    M, N = 8, 512
    torch.manual_seed(42)
    a = torch.randn((M, K), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((N, K), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise=True)
    out = torch.full((M, N), float("nan"), device=a.device, dtype=torch.bfloat16)

    def run():
        op._pipeline(
            a,
            b,
            sa,
            sb,
            out,
            M,
            N,
            K,
            False,
            False,
            str(a.device),
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=256,
            GROUP_M=8,
            SPLIT_K=split_k,
            num_warps=4 if family == 0 else 1,
            num_stages=2,
            FAMILY=family,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for scale in (0.75, 1.25):
        sa.fill_(scale)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref = _scaled_fp8_reference(a, b, sa, sb)
        torch.testing.assert_close(out, ref.to(out.dtype), rtol=0.01, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_frozen_search_space():
    import hashlib
    import json

    from flag_gems import runtime

    def normalize(configs):
        records = [
            {
                "META": dict(config.kwargs),
                "num_warps": config.num_warps,
                "num_stages": config.num_stages,
            }
            for config in configs
        ]
        return sorted(records, key=lambda record: json.dumps(record, sort_keys=True))

    def signature(meta, num_warps, num_stages):
        keys = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "SPLIT_K", "FAMILY")
        return tuple(meta[key] for key in keys) + (num_warps, num_stages)

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    default_configs = op._tuned("mm_w8a8_fp8")
    expanded_configs = op._resolve_configs(runtime.ops_get_configs("mm_w8a8_fp8_hygon"))
    for config in (*default_configs, *expanded_configs):
        assert config.num_ctas == 1
        assert config.maxnreg is None
    defaults = normalize(default_configs)
    expanded = normalize(expanded_configs)
    assert defaults == expanded
    assert len(defaults) == 83
    # Pin the previously validated space, rather than silently shrinking it
    # when Default mode is selected or one YAML is edited independently.
    digest = hashlib.sha256(
        json.dumps(defaults, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == "b36c2e24eef5f1626af51e304d9ca0947d07fcb0f51a8b18ba10fa4223c21400"

    tuner = importlib.import_module(
        "flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8"
    )._get_tuner((), False)
    for mode in (runtime.TuningMode.DEFAULT, runtime.TuningMode.EXPANDED):
        configs, _ = tuner._flagtune_configs_for_mode("mm_w8a8_fp8", mode)
        assert normalize(configs) == defaults

    # These measured winners were absent from the former eight-entry Default.
    metas = {
        signature(record["META"], record["num_warps"], record["num_stages"])
        for record in defaults
    }
    assert (16, 32, 512, 8, 1, 0, 1, 1) in metas
    assert (32, 64, 256, 1, 1, 0, 4, 1) in metas
    assert (32, 64, 256, 8, 1, 0, 4, 1) in metas

    # The previous winners must remain legal after shape-specific pruning too.
    raw_configs = op._tuned("mm_w8a8_fp8")
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    for shape, meta in (
        ((16, 5120, 2304), (16, 32, 512, 8, 1, 0, 1, 1)),
        ((32, 32768, 1280), (32, 64, 256, 1, 1, 0, 4, 1)),
        ((32, 25600, 6144), (32, 64, 256, 8, 1, 0, 4, 1)),
    ):
        legal = op._prune(raw_configs, dict(zip(("M", "N", "K"), shape)))
        legal_metas = {
            signature(config.kwargs, config.num_warps, config.num_stages)
            for config in legal
        }
        assert meta in legal_metas


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_dynamic_m_program():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    wide = op._Plan(op._Algorithm.WS_WIDE, 128, 256)
    partial = op._Plan(op._Algorithm.WS_WIDE, 192, 256)
    transposed = op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256)
    for plan, n, k, first, second in (
        (wide, 5120, 2304, 240, 241),
        (partial, 4608, 5120, 992, 1024),
        (transposed, 5120, 8192, 617, 619),
        (transposed, 4608, 5120, 1023, 1024),
    ):
        assert all(op._matches_shape(plan, m, n, k) for m in (first, second))
        program = op._asm_program(first, n, k, plan)
        assert program == op._asm_program(second, n, k, plan)
        asm, constraints, abi = program
        # The sixteenth SGPR must be a tied input, never a clobber.
        operands = constraints.split(",")
        assert abi[0] == 16 and operands[15] == "={s47}"
        assert operands[sum(abi[:-1]) + 15] == "15"
        assert "~{s47}" not in operands and "s_mov_b32 s47," not in asm

    for plan, n, k, first in (
        (op._Plan(op._Algorithm.WS_DEEP, 128, 96), 1792, 5120, 257),
        (op._Plan(op._Algorithm.WS_RECT, 128, 192), 4608, 5120, 232),
    ):
        program = op._asm_program(first, n, k, plan)
        assert program == op._asm_program(first + 8, n, k, plan)
        asm, constraints, abi = program
        assert abi[0] == 16 and constraints.split(",")[15] == "={s46}"
        assert "s_lshl_b32 s14, s46, 2" in asm

    # Full tiles can use unbounded stores. Keep these distinct from tails.
    for plan, n, k, full in (
        (wide, 5120, 2304, 256),
        (op._Plan(op._Algorithm.DIRECT_LDS, 128, 128), 1792, 5120, 512),
    ):
        aligned = op._asm_program(full, n, k, plan)
        tail = op._asm_program(full - 16, n, k, plan)
        assert aligned[2][0] == 15 and aligned != tail
        assert tail == op._asm_program(full - 15, n, k, plan)
    for plan, m in ((wide, 0), (partial, 991), (wide, 1025)):
        with pytest.raises(ValueError):
            op._asm_program(m, 4608, 5120, plan)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_dynamic_m_kernel():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    plan = op._Plan(op._Algorithm.WS_WIDE, 128, 256)
    n, k = 5120, 2304
    a = torch.randn((256, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.rand(256, device=a.device)
    sb = torch.rand(n, device=a.device)
    storage = torch.empty((256, n), dtype=torch.bfloat16, device=a.device)
    hashes = set()
    for m in (240, 241):
        args = (a[:m], b, sa[:m], sb, storage[:m])
        if not op._is_gfx938(a.device):
            pytest.skip("WS_WIDE requires gfx938")
        assert op._asm_plan_eligible(plan, *args)
        storage.fill_(-7)
        kernel = op._asm_launch(*args, plan, False)
        hashes.add(kernel.hash)
        assert kernel.src.signature["M"] == "i32"
        ref = _scaled_fp8_reference(*args[:4]).to(storage.dtype)
        torch.testing.assert_close(args[-1], ref, rtol=0.01, atol=0.01)
        assert (storage[m:] == -7).all()
    assert len(hashes) == 1


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_ws_wide_dispatch_contract(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_WS_WIDE", raising=False)
    m, n, k = 256, 5120, 2304
    torch.manual_seed(42)
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones((m,), dtype=torch.float32, device=a.device)
    sb = torch.ones((n,), dtype=torch.float32, device=a.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    assert op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 128, 256), a, b, sa, sb, out
    )
    result = op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    assert result is out
    assert (
        len(op._get_tuner((op._Plan(op._Algorithm.WS_WIDE, 128, 256),), False).configs)
        == 84
    )
    assert (
        op._get_tuner(
            (op._Plan(op._Algorithm.WS_WIDE, 128, 256),), False
        ).best_config.kwargs["FAMILY"]
        == op._Algorithm.WS_WIDE
    )
    ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)

    # The same shape in another physical layout must use a distinct tuner.
    b_contiguous = b.contiguous()
    assert not op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 128, 256), a, b_contiguous, sa, sb, out
    )
    fallback = op.mm_w8a8_fp8(a, b_contiguous, sa, sb)
    assert len(op._get_tuner((), False).configs) == 83
    torch.testing.assert_close(fallback, ref, rtol=0.01, atol=0.01)

    offset = torch.empty((m * k + 1,), dtype=a.dtype, device=a.device)[1:]
    a_unaligned = offset.view(m, k)
    a_unaligned.copy_(a)
    assert not op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 128, 256), a_unaligned, b, sa, sb, out
    )
    op.mm_w8a8_fp8_out(a_unaligned, b, sa, sb, out=out)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)

    # Returning to the eligible layout must still use its own cached selection.
    op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    assert (
        op._get_tuner(
            (op._Plan(op._Algorithm.WS_WIDE, 128, 256),), False
        ).best_config.kwargs["FAMILY"]
        == op._Algorithm.WS_WIDE
    )
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize("winner", ["previous", "preferred"])
def test_mm_w8a8_fp8_hygon_partial_dispatch_contract(monkeypatch, tmp_path, winner):
    from pathlib import Path

    from tools import hygon_fp8_export as export

    patch = Path(export.__file__).with_name("hygon_fp8_gfx938_exact.json")
    updates = json.loads(patch.read_text())
    shape = "1024,4608,5120"
    profile = dict(exact={shape: updates[shape]["previous"]}, buckets={})
    if winner == "preferred":
        profile = export.update_exact(profile, updates)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_PROFILE", str(path))
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    m, n, k = 1024, 4608, 5120
    torch.manual_seed(42)
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones((m,), dtype=torch.float32, device=a.device)
    sb = torch.ones((n,), dtype=torch.float32, device=a.device)
    guard = torch.full(
        ((m + 192) * n + 512,), -7, dtype=torch.bfloat16, device=a.device
    )
    out = guard[256 : 256 + m * n].view(m, n)
    ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)

    expected = (
        op._Algorithm.WS_WIDE if winner == "previous" else op._Algorithm.WS_TRANSPOSED
    )
    plan = op._Plan(expected, 192, 256)
    eligible = op._asm_plan_eligible(plan, a, b, sa, sb, out)
    assert op.mm_w8a8_fp8_out(a, b, sa, sb, out=out) is out
    tuner = op._get_tuner(*op._candidate_groups(a, b, sa, sb, out))
    assert tuner.inference_source == ("exact" if eligible else "generic")
    assert (op._config_plan(tuner.best_config) == plan) == eligible
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
    assert (guard[:256] == -7).all()
    assert (guard[256 + m * n :] == -7).all()

    b_n_contiguous = b.contiguous()
    assert not op._asm_plan_eligible(plan, a, b_n_contiguous, sa, sb, out)
    op.mm_w8a8_fp8_out(a, b_n_contiguous, sa, sb, out=out)
    assert op._get_tuner((), False).inference_source == "generic"
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_ws_square_dispatch_contract():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    m, n, k = 1024, 4096, 1280
    torch.manual_seed(42)
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones((m,), dtype=torch.float32, device=a.device)
    sb = torch.ones((n,), dtype=torch.float32, device=a.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    eligible = op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 256, 256), a, b, sa, sb, out
    )
    assert eligible == op._supports_asm_launch(12)
    assert op.mm_w8a8_fp8_out(a, b, sa, sb, out=out) is out
    groups, buffered = op._candidate_groups(a, b, sa, sb, out)
    assert (op._Plan(op._Algorithm.WS_WIDE, 256, 256) in groups) == eligible
    tuner = op._get_tuner(groups, buffered)
    assert op._config_plan(tuner.best_config) in (
        op._Plan(op._Algorithm.DEFAULT),
        *groups,
    )
    ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)

    b_n_contiguous = b.contiguous()
    assert not op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 256, 256), a, b_n_contiguous, sa, sb, out
    )
    assert not op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 256, 256), a, b, sa[:1], sb, out
    )
    assert not op._asm_plan_eligible(
        op._Plan(op._Algorithm.WS_WIDE, 256, 256), a, b, sa, sb, out.float()
    )
    assert op.mm_w8a8_fp8_out(a, b_n_contiguous, sa, sb, out=out) is out
    assert (
        op._get_tuner((), False).best_config.kwargs.get("FAMILY")
        != op._Algorithm.WS_WIDE
    )
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "shape,family",
    [
        ((512, 5120, 2304), ("WS_TRANSPOSED", 192, 256)),
        ((512, 4608, 5120), ("WS_RECT", 256, 192)),
        ((256, 25600, 6144), ("WS_WIDE", 256, 256, True)),
        ((8, 1792, 5120), ("LOCAL_SPLIT_K", 16, 32)),
        ((16, 1792, 5120), ("LOCAL_SPLIT_K", 16, 32)),
        ((24, 1792, 5120), ("LOCAL_SPLIT_K", 32, 32)),
        ((32, 1792, 5120), ("LOCAL_SPLIT_K", 32, 32)),
        ((8, 5120, 8192), ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((16, 5120, 8192), ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((256, 5120, 8192), ("WS_RECT", 128, 192)),
        ((128, 5120, 8192), ("WS_DEEP", 128, 96)),
        ((32, 5120, 8192), ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((1024, 1792, 5120), ("WS_PANEL", 128, 256)),
        ((256, 1792, 5120), ("WS_DEEP", 64, 128)),
        ((128, 1792, 5120), ("DIRECT_LDS", 64, 64)),
    ],
)
def test_mm_w8a8_fp8_hygon_additional_assembly_dispatch(shape, family):
    op = importlib.import_module(flag_gems.mm_w8a8_fp8_out.__module__)
    family = op._Plan(op._Algorithm[family[0]], *family[1:])
    m, n, k = shape
    torch.manual_seed(42)
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones((m,), dtype=torch.float32, device=a.device)
    sb = torch.ones((n,), dtype=torch.float32, device=a.device)
    guard = torch.full(
        ((m + 256) * n + 512,), -7, dtype=torch.bfloat16, device=a.device
    )
    out = guard[256 : 256 + m * n].view(m, n)
    assert not op._asm_plan_eligible(family, a, b.contiguous(), sa, sb, out)
    assert not op._asm_plan_eligible(family, a, b, sa[:1], sb, out)
    assert not op._asm_plan_eligible(family, a, b, sa, sb, out.float())
    eligible = op._asm_plan_eligible(family, a, b, sa, sb, out)
    assert eligible == (
        family
        in (
            op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 32),
            op._Plan(op._Algorithm.LOCAL_SPLIT_K, 32, 32),
            op._Plan(op._Algorithm.LOCAL_SPLIT_K_WIDE, 16, 96),
            op._Plan(op._Algorithm.DIRECT_LDS_SMALL_M, 32, 96),
            op._Plan(op._Algorithm.WS_RECT, 128, 192),
            op._Plan(op._Algorithm.WS_PANEL, 128, 256),
            op._Plan(op._Algorithm.WS_DEEP, 64, 128),
            op._Plan(op._Algorithm.DIRECT_LDS, 64, 64),
        )
        or op._supports_asm_launch(12)
    )

    assert flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out) is out
    groups, buffered = op._candidate_groups(a, b, sa, sb, out)
    tuner = op._get_tuner(groups, buffered)
    if eligible:
        assert {op._config_plan(c) for c in op._extra_configs((family,))} == {family}
        assert family in groups
        assert op._config_plan(tuner.best_config) in groups
    else:
        assert tuner.best_config.kwargs["FAMILY"] in (0, 1)
    ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
    assert (guard[:256] == -7).all()
    assert (guard[256 + m * n :] == -7).all()


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "shape,block_m,family",
    [
        *[
            ((m, n, k), 16, (family, 16, bn))
            for m in (1, 2, 4, 12)
            for n, k, family, bn in (
                (1792, 5120, "LOCAL_SPLIT_K", 32),
                (4096, 1280, "LOCAL_SPLIT_K", 64),
                (5120, 8192, "LOCAL_SPLIT_K_WIDE", 96),
                (4608, 5120, "LOCAL_SPLIT_K_WIDE", 96),
                (5120, 2304, "LOCAL_SPLIT_K_WIDE", 96),
            )
        ],
        ((512, 1792, 5120), 128, ("DIRECT_LDS", 128, 128)),
        ((8, 4608, 5120), 16, ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((16, 4608, 5120), 16, ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((24, 4608, 5120), 32, ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((32, 4608, 5120), 32, ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((8, 5120, 2304), 16, ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((16, 5120, 2304), 16, ("LOCAL_SPLIT_K_WIDE", 16, 96)),
        ((24, 5120, 2304), 32, ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((32, 5120, 2304), 32, ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((24, 5120, 8192), 32, ("DIRECT_LDS_SMALL_M", 32, 96)),
        ((120, 5120, 2304), 128, ("WS_DEEP", 128, 96)),
        ((128, 5120, 2304), 128, ("WS_DEEP", 128, 96)),
        ((432, 1792, 5120), 128, ("WS_DEEP", 128, 128)),
        ((120, 4608, 5120), 128, ("WS_DEEP", 128, 96)),
        ((232, 4608, 5120), 128, ("WS_RECT", 128, 192)),
        ((432, 4608, 5120), 256, ("WS_RECT", 256, 192)),
        ((504, 4608, 5120), 256, ("WS_RECT", 256, 192)),
        ((560, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((120, 4608, 5120), 64, ("WS_PANEL", 64, 256)),
        ((296, 4608, 5120), 128, ("WS_PANEL", 128, 256)),
        ((120, 5120, 2304), 128, ("WS_WIDE", 128, 256)),
        ((264, 5120, 2304), 128, ("WS_WIDE", 128, 256)),
        ((392, 4608, 5120), 256, ("WS_WIDE", 256, 256)),
        ((760, 5120, 2304), 256, ("WS_WIDE", 256, 256)),
        ((65, 4096, 1280), 64, ("WS_DEEP", 64, 128)),
        ((101, 4608, 5120), 64, ("WS_PANEL", 64, 256)),
        ((103, 5120, 2304), 128, ("WS_WIDE", 128, 256)),
        ((229, 4608, 5120), 128, ("WS_PANEL", 128, 256)),
        ((237, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((245, 25600, 6144), 256, ("WS_WIDE", 256, 256, True)),
        ((246, 32768, 1280), 256, ("WS_WIDE", 256, 256)),
        ((385, 4608, 5120), 256, ("WS_WIDE", 256, 256)),
        ((497, 5120, 2304), 256, ("WS_WIDE", 256, 256)),
        ((738, 5120, 8192), 256, ("WS_WIDE", 256, 256)),
        ((129, 4608, 5120), 128, ("WS_PANEL", 128, 256)),
        ((157, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((191, 25600, 6144), 256, ("WS_WIDE", 256, 256, True)),
        ((192, 32768, 1280), 256, ("WS_WIDE", 256, 256)),
        ((794, 4608, 5120), 128, ("WS_PANEL", 128, 256)),
        ((769, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((794, 5120, 2304), 192, ("WS_TRANSPOSED", 192, 256)),
        ((796, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((798, 25600, 6144), 256, ("WS_WIDE", 256, 256, True)),
        ((800, 32768, 1280), 256, ("WS_WIDE", 256, 256)),
        ((877, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((959, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((961, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((1024, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((994, 5120, 2304), 192, ("WS_TRANSPOSED", 192, 256)),
        ((1001, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((1023, 25600, 6144), 256, ("WS_WIDE", 256, 256, True)),
        ((1001, 32768, 1280), 256, ("WS_WIDE", 256, 256)),
        ((1016, 4608, 5120), 192, ("WS_TRANSPOSED", 192, 256)),
        ((776, 5120, 2304), 192, ("WS_TRANSPOSED", 192, 256)),
        ((1016, 5120, 8192), 192, ("WS_TRANSPOSED", 192, 256)),
        ((1016, 25600, 6144), 256, ("WS_WIDE", 256, 256, True)),
        ((1016, 32768, 1280), 256, ("WS_WIDE", 256, 256)),
    ],
)
def test_mm_w8a8_fp8_hygon_extended_assembly_graph(monkeypatch, shape, block_m, family):
    # This test forces the tuner cache. Heuristic inference ignores that cache.
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_DISPATCH", raising=False)
    op = importlib.import_module(flag_gems.mm_w8a8_fp8_out.__module__)
    family = op._Plan(op._Algorithm[family[0]], *family[1:])
    m, n, k = shape
    device = flag_gems.device
    dtype = torch.float8_e4m3fn
    padded_m = ((m + block_m - 1) // block_m) * block_m
    a_storage = torch.full((padded_m, k), float("nan"), device=device).to(dtype)
    scale_storage = torch.full((padded_m,), float("nan"), device=device)
    a = a_storage[:m]
    sa = scale_storage[:m]
    b = torch.empty((n, k), device=device, dtype=dtype).T
    sb = torch.empty((n,), device=device)
    guard = torch.full((padded_m * n + 512,), -7, device=device, dtype=torch.bfloat16)
    out = guard[256 : 256 + m * n].view(m, n)

    def update_inputs():
        a.copy_(torch.randn((m, k), device=device).to(dtype))
        b.T.copy_(torch.randn((n, k), device=device).to(dtype))
        sa.uniform_(0.5, 1.0)
        sb.uniform_(0.5, 1.0)

    torch.manual_seed(42)
    update_inputs()
    eligible = op._asm_plan_eligible(family, a, b, sa, sb, out)
    assert eligible == (
        family
        in (
            op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 32),
            op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 64),
            op._Plan(op._Algorithm.LOCAL_SPLIT_K_WIDE, 16, 96),
            op._Plan(op._Algorithm.DIRECT_LDS_SMALL_M, 32, 96),
            op._Plan(op._Algorithm.DIRECT_LDS, 128, 128),
            # This WS_DEEP tile needs four producer and four consumer waves.
            op._Plan(op._Algorithm.WS_DEEP, 64, 128),
            op._Plan(op._Algorithm.WS_RECT, 128, 192),
            op._Plan(op._Algorithm.WS_PANEL, 64, 256),
            op._Plan(op._Algorithm.WS_PANEL, 128, 256),
            op._Plan(op._Algorithm.WS_WIDE, 128, 256),
        )
        or op._supports_asm_launch(12)
    )
    force_plan = (
        m in (1, 2, 4, 12)
        or 65 <= m <= 1024
        or family.algorithm == op._Algorithm.WS_DEEP
    )
    if eligible:
        groups, buffered = op._candidate_groups(a, b, sa, sb, out)
        assert family in groups
        tuner = op._get_tuner(groups, buffered)
        if force_plan:
            # Multiple plans can compete here. Exercise the requested
            # assembly kernel without writing a forced winner to the shared DB.
            monkeypatch.setattr(op, "_LAUNCHES", type(op._LAUNCHES)())
            tuner.apply_flagtune()
            args = (a, b, sa, sb, out, m, n, k, m == 1, n == 1, str(a.device))
            key = tuner.get_key(dict(zip(op._ARGS, args)))
            cfg = op._eligible_variants(family, m, n, k)[0]
            monkeypatch.setattr(tuner, "cache", {key: cfg})
    flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    if eligible:
        selected = op._config_plan(tuner.best_config)
        if force_plan:
            assert selected == family
        else:
            assert selected in groups
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flag_gems.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    update_inputs()
    out.fill_(float("nan"))
    graph.replay()
    ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
    assert (guard[:256] == -7).all()
    assert (guard[256 + m * n :] == -7).all()


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_buffer_candidates(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    a = torch.empty((128, 1280), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((4096, 1280), device="cuda", dtype=a.dtype).t()
    sa = torch.ones(128, device="cuda")
    sb = torch.ones(4096, device="cuda")
    c = torch.empty((128, 4096), device="cuda", dtype=torch.bfloat16)
    args = dict(A=a, B=b, SA=sa, SB=sb, C=c, M=128, N=4096, K=1280)
    tuner = op._get_tuner(buffered=True)
    monkeypatch.setattr(op, "_supports_buffer_mode", lambda: True)
    for mode in (op.runtime.TuningMode.DEFAULT, op.runtime.TuningMode.EXPANDED):
        configs, _ = tuner._flagtune_configs_for_mode("mm_w8a8_fp8", mode)
        buffered = [
            x for x in configs if x.kwargs.get("FAMILY") == op._Algorithm.BUFFERED
        ]
        assert len(buffered) == 12
        assert all("BUFFER_MODE" in cfg.kwargs for cfg in configs)
        assert all(
            cfg.kwargs["BUFFER_MODE"] == 0
            for cfg in configs
            if cfg.kwargs["FAMILY"] != op._Algorithm.BUFFERED
        )
        assert not op._prune(buffered, dict(args, B=b.contiguous()))
        assert not op._prune(buffered, dict(args, SA=sa[:1]))
        assert not op._prune(buffered, dict(args, C=c.float()))
        if op._asm_eligible(a, b, sa, sb, c):
            legal = op._prune(buffered, args)
            assert len(legal) == 6
            assert {x.kwargs["BUFFER_MODE"] for x in legal} == {1, 2, 3}
    monkeypatch.setattr(op, "_supports_buffer_mode", lambda: False)
    assert not op._prune(buffered, args)
    monkeypatch.setattr(op.triton.knobs.hcu, "use_async_copy", False)
    for m in (23, 24, 29, 32, 33):
        small = dict(args, M=m, A=a[:m], SA=sa[:m], C=c[:m])
        legal = op._prune(buffered, small)
        if 24 <= m <= 32 and op._asm_eligible(a[:m], b, sa[:m], sb, c[:m]):
            (cfg,) = legal
            assert cfg.num_warps == 1 and cfg.kwargs["BUFFER_MODE"] == 1
            assert (
                cfg.kwargs["BLOCK_M"],
                cfg.kwargs["BLOCK_N"],
                cfg.kwargs["BLOCK_K"],
            ) == (16, 32, 256)
            assert not op._prune(buffered, dict(small, B=b.contiguous()))
        else:
            assert not legal
    monkeypatch.setattr(op.triton.knobs.hcu, "use_async_copy", True)
    assert not op._indexer_sync_domain(32, 4096, 1280)
    assert not op._buffer_domain(1024, 4096, 1280)
    assert not op._buffer_domain(128, 5120, 8192)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_range_candidates(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_WS_WIDE", raising=False)
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    m, n, k = 631, 4096, 1280
    a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), device="cuda", dtype=a.dtype).T
    sa, sb = torch.ones(m, device="cuda"), torch.ones(n, device="cuda")
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    groups, buffered = op._candidate_groups(a, b, sa, sb, c)
    assert set(groups) == {
        op._Plan(op._Algorithm.WS_WIDE, 128, 256),
        op._Plan(op._Algorithm.WS_WIDE, 256, 256),
        op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256),
    }
    assert not buffered
    assert op._candidate_groups(a, b.contiguous(), sa, sb, c) == ((), False)
    assert not op._matches_shape(op._Plan(op._Algorithm.WS_WIDE, 128, 256), m, n - 1, k)
    assert not op._matches_shape(
        op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256), m, n, k - 1
    )
    assert op._matches_shape(
        op._Plan(op._Algorithm.WS_PANEL, 128, 256), 1008, 1792, 5120
    )
    assert not op._matches_shape(
        op._Plan(op._Algorithm.WS_PANEL, 128, 256), 1008, 1792, 5376
    )
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: False)
    assert op._candidate_groups(a, b, sa, sb, c) == (
        (op._Plan(op._Algorithm.WS_WIDE, 128, 256),),
        False,
    )
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_WS_WIDE", "0")
    assert op._candidate_groups(a, b, sa, sb, c) == ((), False)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "m,n,k,family",
    [
        (488, 1792, 5120, ("WS_DEEP", 128, 128)),
        (496, 1792, 5120, ("WS_DEEP", 128, 128)),
        (504, 1792, 5120, ("WS_DEEP", 128, 128)),
        (520, 1792, 5120, ("WS_PANEL", 64, 256)),
        (560, 1792, 5120, ("WS_PANEL", 64, 256)),
        (576, 1792, 5120, ("WS_PANEL", 64, 256)),
        (119, 4096, 1280, ("WS_DEEP", 64, 128)),
        (128, 4096, 1280, ("WS_DEEP", 64, 128)),
        (226, 4096, 1280, ("WS_DEEP", 128, 128)),
        (255, 4096, 1280, ("WS_DEEP", 128, 128)),
        (256, 4096, 1280, ("WS_DEEP", 128, 128)),
        (632, 1792, 5120, ("DIRECT_LDS", 192, 128)),
        (768, 1792, 5120, ("DIRECT_LDS", 192, 128)),
        (8, 4096, 1280, ("LOCAL_SPLIT_K", 16, 64)),
        (11, 4096, 1280, ("LOCAL_SPLIT_K", 16, 64)),
        (16, 4096, 1280, ("LOCAL_SPLIT_K", 16, 64)),
        (120, 5120, 2304, ("WS_DEEP", 128, 96)),
        (128, 5120, 2304, ("WS_DEEP", 128, 96)),
        (432, 1792, 5120, ("WS_DEEP", 128, 128)),
        (120, 4608, 5120, ("WS_DEEP", 128, 96)),
        (128, 4608, 5120, ("WS_DEEP", 128, 96)),
        (232, 4608, 5120, ("WS_RECT", 128, 192)),
        (240, 4608, 5120, ("WS_RECT", 128, 192)),
        (248, 4608, 5120, ("WS_RECT", 128, 192)),
        (256, 4608, 5120, ("WS_RECT", 128, 192)),
        (432, 4608, 5120, ("WS_RECT", 256, 192)),
        (488, 4608, 5120, ("WS_RECT", 256, 192)),
        (496, 4608, 5120, ("WS_RECT", 256, 192)),
        (504, 4608, 5120, ("WS_RECT", 256, 192)),
        (512, 4608, 5120, ("WS_RECT", 256, 192)),
        (560, 4608, 5120, ("WS_TRANSPOSED", 192, 256)),
        (1000, 4608, 5120, ("WS_TRANSPOSED", 192, 256)),
        (1008, 4608, 5120, ("WS_TRANSPOSED", 192, 256)),
        (1016, 4608, 5120, ("WS_TRANSPOSED", 192, 256)),
        (232, 5120, 8192, ("WS_RECT", 128, 192)),
        (248, 5120, 8192, ("WS_RECT", 128, 192)),
        (296, 5120, 8192, ("WS_PANEL", 128, 256)),
        (384, 5120, 8192, ("WS_PANEL", 128, 256)),
        (632, 5120, 8192, ("WS_WIDE", 256, 256)),
        (768, 5120, 8192, ("WS_WIDE", 256, 256)),
        (8, 4096, 1280, ("INDEXER",)),
        (16, 4096, 1280, ("INDEXER",)),
        (24, 4096, 1280, ("INDEXER",)),
        (32, 4096, 1280, ("INDEXER",)),
    ],
)
def test_mm_w8a8_fp8_hygon_projection_candidates(m, n, k, family):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    family = op._Plan(op._Algorithm[family[0]], *family[1:])
    torch.manual_seed(52)
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise=True)
    sa, sb = sa.contiguous(), sb.contiguous()
    guard = torch.full(
        ((m + 256) * n + 512,), -7, device=a.device, dtype=torch.bfloat16
    )
    c = guard[256 : 256 + m * n].view(m, n)
    c.fill_(float("nan"))
    if not op._asm_eligible(a, b, sa, sb, c):
        pytest.skip("requires the gfx938 vector-scale layout")
    groups, buffered = op._candidate_groups(a, b, sa, sb, c)
    if family in (
        op._Plan(op._Algorithm.WS_WIDE, 256, 256),
        op._Plan(op._Algorithm.WS_DEEP, 128, 128),
        op._Plan(op._Algorithm.WS_DEEP, 128, 96),
        op._Plan(op._Algorithm.WS_RECT, 256, 192),
        op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256),
    ) and not op._supports_asm_launch(12):
        assert family not in groups
        return
    assert family in groups
    if (n, k) == (5120, 8192) and op._supports_asm_launch(12):
        assert op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256) in groups
    args = (a, b, sa, sb, c, m, n, k, False, False, str(a.device))
    configs = op._prune(op._extra_configs(groups, buffered), dict(zip(op._ARGS, args)))
    candidates = [z for z in configs if op._config_plan(z) == family]
    if family == op._Plan(op._Algorithm.INDEXER):
        candidates = [z for z in candidates if z.kwargs["LOOP_UNROLL"] == 5]
        assert all(bool(z.kwargs["SINGLE_M_TILE"]) == (m > 16) for z in candidates)
    (cfg,) = candidates
    op._pipeline(
        *args, **cfg.kwargs, num_warps=cfg.num_warps, num_stages=cfg.num_stages
    )
    ref = _scaled_fp8_reference(a, b, sa, sb).to(c.dtype)
    torch.testing.assert_close(c, ref, atol=0.01, rtol=0.01)
    assert (guard[:256] == -7).all()
    assert (guard[256 + m * n :] == -7).all()


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_projection_domains():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    wide = op._Plan(op._Algorithm.WS_WIDE, 256, 256)
    panel = op._Plan(op._Algorithm.WS_PANEL, 128, 256)
    transposed = op._Plan(op._Algorithm.WS_TRANSPOSED, 192, 256)
    half = op._Plan(op._Algorithm.WS_WIDE, 128, 256)
    long_k = op._Plan(op._Algorithm.WS_WIDE, 256, 256, long_k=True)
    # Check both partial tiles and the nearest unaligned rows outside each window.
    for plan, n, k, first, last in (
        (op._Plan(op._Algorithm.WS_PANEL, 64, 256), 4608, 5120, 65, 128),
        (half, 5120, 2304, 65, 384),
        (half, 5120, 2304, 577, 640),
        (panel, 4608, 5120, 129, 384),
        (panel, 4608, 5120, 577, 640),
        (panel, 4608, 5120, 769, 896),
        (wide, 4608, 5120, 385, 768),
        (wide, 5120, 2304, 385, 768),
        (wide, 5120, 8192, 577, 768),
        (wide, 32768, 1280, 129, 1024),
        (long_k, 25600, 6144, 129, 1024),
        (transposed, 4608, 5120, 769, 1024),
        (transposed, 5120, 2304, 769, 1024),
        (transposed, 5120, 8192, 769, 1024),
    ):
        for m in range(first, last + 1):
            assert op._matches_shape(plan, m, n, k)
        for m in (first - 2, last + 1):
            assert not op._matches_shape(plan, m, n, k)
        assert not op._matches_shape(plan, first, n + 256, k)
    for m in range(129, 641):
        assert op._matches_shape(transposed, m, 5120, 8192) == (m != 256)
    for m in (128, 641):
        assert not op._matches_shape(transposed, m, 5120, 8192)
    narrow = op._Plan(op._Algorithm.WS_DEEP, 128, 96)
    packed = op._Plan(op._Algorithm.WS_DEEP, 128, 128)
    for m in (120, 128):
        assert op._matches_shape(narrow, m, 5120, 2304)
    for m in (112, 124, 136):
        assert not op._matches_shape(narrow, m, 5120, 2304)
    assert op._matches_shape(packed, 432, 1792, 5120)
    for m in (424, 440):
        assert not op._matches_shape(packed, m, 1792, 5120)
    for n, k in ((4608, 5120), (5120, 2304)):
        assert not op._matches_shape(wide, 384, n, k)
        assert not op._matches_shape(transposed, 768, n, k)
    assert op._matches_shape(op._Plan(op._Algorithm.WS_RECT, 128, 192), 256, 5120, 8192)
    for family, lo, hi in (
        (op._Plan(op._Algorithm.WS_RECT, 128, 192), 232, 256),
        (op._Plan(op._Algorithm.WS_PANEL, 128, 256), 296, 384),
    ):
        for m in (lo - 8, lo + 1, hi + 8):
            assert not op._matches_shape(family, m, 5120, 8192)
    for family, lo, hi in (
        (op._Plan(op._Algorithm.WS_DEEP, 64, 128), 65, 128),
        (op._Plan(op._Algorithm.WS_DEEP, 128, 128), 226, 256),
    ):
        assert not op._matches_shape(family, lo - 1, 4096, 1280)
        assert not op._matches_shape(family, hi + 1, 4096, 1280)
        assert not op._matches_shape(family, hi, 4096, 1536)
    for family, lo, hi in (
        (op._Plan(op._Algorithm.WS_DEEP, 128, 128), 488, 504),
        (op._Plan(op._Algorithm.WS_PANEL, 64, 256), 520, 576),
    ):
        for m in (lo - 8, lo + 1, hi + 8):
            assert not op._matches_shape(family, m, 1792, 5120)
        assert not op._matches_shape(family, hi, 1792, 1280)
    for m in (624, 633, 776):
        assert not op._matches_shape(
            op._Plan(op._Algorithm.DIRECT_LDS, 192, 128), m, 1792, 5120
        )
    for family, n, k in (
        (op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 32), 1792, 5120),
        (op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 64), 4096, 1280),
        (op._Plan(op._Algorithm.LOCAL_SPLIT_K_WIDE, 16, 96), 5120, 8192),
    ):
        for m in (3, 5, 6, 7, 17):
            assert not op._matches_shape(family, m, n, k)
        for m in (1, 2, 4, 12):
            assert op._matches_shape(family, m, n, k)
            assert not op._matches_shape(family, m, n + 32, k)
    assert not op._matches_shape(
        op._Plan(op._Algorithm.DIRECT_LDS, 192, 128), 768, 1792, 4096
    )
    assert not op._matches_shape(
        op._Plan(op._Algorithm.LOCAL_SPLIT_K, 16, 64), 16, 4096, 1536
    )
    assert op._Plan(op._Algorithm.WS_WIDE, 256, 256).descriptor_stride(8192) == 8192
    assert op._Plan(op._Algorithm.WS_WIDE, 256, 256).descriptor_stride(1280) == 1024


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_yaml_variants(monkeypatch):
    op = importlib.import_module(flag_gems.mm_w8a8_fp8_out.__module__)
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    assert [int(a) for a in op._Algorithm] == list(range(len(op._Algorithm)))
    groups = (
        op._Plan(op._Algorithm.WS_PANEL, 128, 256),
        op._Plan(op._Algorithm.WS_PANEL, 64, 256),
        op._Plan(op._Algorithm.WS_DEEP, 64, 128),
        op._Plan(op._Algorithm.WS_DEEP, 128, 128),
    )
    configs = op._extra_configs(groups)
    assert {
        (
            cfg.kwargs["FAMILY"],
            cfg.kwargs["BLOCK_M"],
            cfg.num_warps,
            op._config_plan(cfg),
        )
        for cfg in configs
    } == {
        (op._Algorithm.WS_PANEL, 128, 8, op._Plan(op._Algorithm.WS_PANEL, 128, 256)),
        (op._Algorithm.WS_PANEL, 64, 8, op._Plan(op._Algorithm.WS_PANEL, 64, 256)),
        (op._Algorithm.WS_DEEP, 64, 8, op._Plan(op._Algorithm.WS_DEEP, 64, 128)),
        (op._Algorithm.WS_DEEP, 128, 12, op._Plan(op._Algorithm.WS_DEEP, 128, 128)),
    }
    for cfg in configs:
        s = op._config_plan(cfg)
        g = op._geometry(cfg)
        assert op._registered_geometry(s, g)
        assert not op._asm_geometry_ok(s, g._replace(bm=32))
        assert not op._registered_geometry(s, g._replace(waves=4))
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: False)
    assert {op._config_plan(c) for c in op._extra_configs(groups)} == {
        op._Plan(op._Algorithm.WS_PANEL, 128, 256),
        op._Plan(op._Algorithm.WS_PANEL, 64, 256),
        op._Plan(op._Algorithm.WS_DEEP, 64, 128),
    }
    assert op._matches_shape(op._Plan(op._Algorithm.WS_WIDE, 192, 256), 992, 4352, 5120)
    assert not op._matches_shape(
        op._Plan(op._Algorithm.WS_WIDE, 192, 256), 991, 4352, 5120
    )
    assert not op._matches_shape(
        op._Plan(op._Algorithm.WS_WIDE, 192, 256), 992, 4351, 5120
    )


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_policy_and_variants(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    rule = {"m": [8, 32], "m_multiple": 8, "exclude_m": [24], "n": 512}
    for m in (8, 16, 32):
        assert op._matches_domain(m, 512, 1280, rule)
    for m in (7, 9, 24, 40):
        assert not op._matches_domain(m, 512, 1280, rule)
    assert not op._matches_domain(16, 513, 1280, rule)

    def options(m, key):
        return {
            c.kwargs[key]
            for c in op._eligible_variants(
                op._Plan(op._Algorithm.INDEXER), m, 4096, 1280
            )
        }

    assert options(16, "LOOP_UNROLL") == {2, 5}
    assert options(8, "SCALE_ASM") == {0, 1}
    assert options(512, "WAVE_PRIORITY") == {0, 1}
    assert not op._eligible_variants(op._Plan(op._Algorithm.INDEXER), 8, 4095, 1280)
    cfgs = op._eligible_variants(
        op._Plan(op._Algorithm.WS_WIDE, 256, 256, True), 768, 25600, 6144
    )
    assert {c.kwargs["CACHE_WRITEBACK"] for c in cfgs} == {0, 1}
    assert all(c.kwargs["GROUP_M"] == 1 for c in cfgs)
    for mode in (op.runtime.TuningMode.DEFAULT, op.runtime.TuningMode.EXPANDED):
        configs, _ = op._get_tuner(
            (op._Plan(op._Algorithm.INDEXER),), True
        )._flagtune_configs_for_mode("mm_w8a8_fp8", mode)
        assert len({frozenset(c.kwargs) for c in configs}) == 1
        assert {c.kwargs["LOOP_UNROLL"] for c in configs} == {0, 2, 5}


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_geometry_pruning():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")

    def candidate(bn, group):
        return op.triton.Config(
            dict(
                FAMILY=0, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=128, SPLIT_K=1, GROUP_M=group
            ),
            num_warps=1,
            num_stages=1,
        )

    m, n, k = 8, 16, 1280
    a = torch.empty((m, k), device=flag_gems.device, dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), device=a.device, dtype=a.dtype).T
    sa, sb = torch.ones(m, device=a.device), torch.ones(n, device=a.device)
    c = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    args = dict(M=m, N=n, K=k, A=a, B=b, SA=sa, SB=sb, C=c)
    small, large = candidate(16, 1), candidate(128, 1)
    if op._asm_eligible(a, b, sa, sb, c):
        assert op._prune([small, large], args) == [small]
    # Geometry heuristics never remove the last generic fallback.
    assert op._prune([large], args) == [large]


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_search_modes(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    m, n, k = 560, 1792, 5120
    a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), device=a.device, dtype=a.dtype).T
    sa, sb = torch.ones(m, device=a.device), torch.ones(n, device=a.device)
    c = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    if not op._asm_eligible(a, b, sa, sb, c):
        pytest.skip("gfx938 specialization required")
    groups, buffered = op._candidate_groups(a, b, sa, sb, c)
    # Use a private instance so changing modes cannot affect other tests.
    tuner = op._get_tuner.__wrapped__(groups, buffered)
    tuner.nargs = dict(A=a, B=b, SA=sa, SB=sb, C=c, M=m, N=n, K=k)

    def signatures(configs):
        return {tuple(sorted(c.all_kwargs().items())) for c in configs}

    monkeypatch.setenv("USE_FLAGTUNE", "0")
    tuner.apply_flagtune()
    default_table = tuner.config_table_name
    benchmark_table = tuner.benchmark_table_name
    short = tuner.prune_configs({})
    assert sum(c.kwargs["FAMILY"] == 0 for c in short) == 8
    with tuner.use_run_mode("exhaustive_collection"):
        full = tuner.prune_configs({})
    assert signatures(short) < signatures(full)
    assert all(c in short for c in full if c.kwargs["FAMILY"])
    generic = [c for c in full if not c.kwargs["FAMILY"]]
    assert op._shortlist(generic, m, n, k, 64) == generic
    assert op._shortlist(full, 16, n, k, 64) == full
    assert op._shortlist(full, m, n + 256, k, 64) == full

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    tuner.apply_flagtune()
    assert tuner.config_table_name != default_table
    assert tuner.benchmark_table_name == benchmark_table
    assert signatures(tuner.prune_configs({})) == signatures(full)
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    tuner.apply_flagtune()
    assert tuner.config_table_name == default_table
    assert signatures(tuner.prune_configs({})) == signatures(short)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_derived_plans(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    wide = op._Algorithm.WS_WIDE
    for bm, waves in ((128, 8), (192, 10), (256, 12)):
        plan = op._plan(wide, bm, 256)
        assert (plan.producers, plan.consumers, plan.strips) == (4, waves - 4, 8)
        assert op._asm_geometry_ok(plan, op._Geometry(bm, 256, 128, 1, waves, 1))
        assert not op._asm_geometry_ok(
            plan, op._Geometry(bm, 256, 128, 1, waves + 2, 1)
        )
    square = op._plan(wide, 256, 256)
    grouped = op._plan(wide, 256, 256, 1)
    assert square != grouped
    assert not square.grouped(8192) and grouped.grouped(6144)
    assert (
        square.descriptor_stride(8192) == 8192
        and grouped.descriptor_stride(6144) == 1024
    )
    assert not grouped.compiler_store(768, 25600, 6144, False)
    assert grouped.compiler_store(768, 25600, 6144, True)
    with pytest.raises(ValueError):
        op._plan(wide, 192, 256, 1)
    with pytest.raises(ValueError):
        op._plan(op._Algorithm.WS_PANEL, 128, 256, 1)
    panels = [op._plan(op._Algorithm.WS_PANEL, bm, 256) for bm in (64, 128)]
    assert all(op._eligible_variants(p, 560, 1792, 5120) for p in panels)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "family_name,m,n,k",
    [
        ("DEFAULT", 1000, 4608, 5120),
        ("WS_PANEL", 1024, 1792, 5120),
        ("DIRECT_LDS", 504, 1792, 5120),
    ],
)
def test_mm_w8a8_fp8_hygon_launch_cache(monkeypatch, family_name, m, n, k):
    # This test forces the tuner cache. Heuristic inference ignores that cache.
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_DISPATCH", raising=False)
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setattr(op, "_LAUNCHES", type(op._LAUNCHES)())
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    default_sk1 = family_name == "DEFAULT"
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones((m, 1), device=a.device)
    sb = torch.ones((1, n), device=a.device)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    args = (a, b, sa.view(-1), sb.view(-1), out)
    if not op._asm_eligible(*args) or op._launch_key(*args, m, n, k) is None:
        pytest.skip("Hygon launch cache unavailable")
    tuner = op._get_tuner(*op._candidate_groups(*args))
    tuner.apply_flagtune()
    family = op._Algorithm[family_name]
    cfg = next(
        (
            c
            for c in tuner.configs
            if c.kwargs["FAMILY"] == family
            and c.kwargs["SPLIT_K"] == 1
            and (
                not default_sk1
                or (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.kwargs["BLOCK_K"])
                == (128, 128, 128)
            )
        ),
        None,
    )
    if cfg is None:
        pytest.fail("Missing expected single-launch configuration")
    key = tuner.get_key(
        dict(zip(op._ARGS, (*args, m, n, k, False, False, str(a.device))))
    )
    monkeypatch.setattr(tuner, "cache", {key: cfg})
    op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
    assert len(op._LAUNCHES) == 1
    plan = next(iter(op._LAUNCHES.values()))
    assert plan.valid()
    assert not any(torch.is_tensor(x) for x in plan.static_args)
    assert plan.jit is (op._mm_w8a8_fp8_kernel if default_sk1 else op._asm_gemm)

    def unexpected_tuning(*args, **kwargs):
        pytest.fail("A compatible warm launch re-entered FlagTune")

    with monkeypatch.context() as hot:
        hot.setattr(tuner, "run", unexpected_tuning)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            updated = torch.randn_like(a.float()).to(a.dtype)
            result = torch.empty_like(out)
            for _ in range(3):
                result.fill_(float("nan"))
                op.mm_w8a8_fp8_out(updated, b, sa, sb, out=result)
                torch.testing.assert_close(
                    result,
                    _scaled_fp8_reference(updated, b, sa, sb).to(result.dtype),
                    rtol=0.01,
                    atol=0.01,
                )
                sa.mul_(0.5)
            assert plan.entry is not None
            assert not any(torch.is_tensor(x) for x in plan.static_args)
        torch.cuda.current_stream().wait_stream(stream)
    with monkeypatch.context() as strict:
        strict.setattr(tuner, "strict_early_config_prune", True, raising=False)
        assert not plan.valid()
    with monkeypatch.context() as hooks:
        hooks.setattr(plan.jit, "pre_run_hooks", [lambda *_: None])
        assert not plan.valid()
    with tuner.use_run_mode("force_policy"):
        assert not plan.valid()
    with monkeypatch.context() as changed:
        changed.setattr(tuner, "cache", object())
        assert not plan.valid()
    with monkeypatch.context() as hook:
        hook.setattr(cfg, "pre_hook", lambda _: None)
        assert not plan.valid()
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    assert op._launch_key(*args, m, n, k) not in op._LAUNCHES
    with pytest.raises(ValueError):
        op.mm_w8a8_fp8_out(a, b, sa, sb, out=out.T)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "family,m,n,k,split_k",
    [
        ("LOCAL_SPLIT_K", 16, 1792, 5120, 1),
        ("LOCAL_SPLIT_K", 16, 4096, 1280, 1),
        ("LOCAL_SPLIT_K_WIDE", 16, 5120, 2304, 1),
        ("LOCAL_SPLIT_K", 12, 1792, 5120, 1),
        ("LOCAL_SPLIT_K_WIDE", 12, 5120, 8192, 1),
        ("LOCAL_SPLIT_K", 1, 1792, 5120, 1),
        ("LOCAL_SPLIT_K_WIDE", 4, 4608, 5120, 1),
        ("DEFAULT", 617, 1792, 5120, 4),
    ],
)
def test_mm_w8a8_fp8_hygon_split_k_launch_cache(
    monkeypatch, tmp_path, family, m, n, k, split_k
):
    from flag_gems.utils.libentry import LibEntry

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.setattr(op, "_LAUNCHES", type(op._LAUNCHES)())
    path = tmp_path / "profile.json"
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_PROFILE", str(path))
    a = torch.randn((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).to(a.dtype).T
    sa = torch.ones(m, device=a.device)
    sb = torch.rand(n, device=a.device)
    guard = torch.full((m + 16, n), -7, device=a.device, dtype=torch.bfloat16)
    out = guard[:m]
    args = (a, b, sa, sb, out)
    if not op._asm_eligible(*args) or op._launch_key(*args, m, n, k) is None:
        pytest.skip("Hygon launch cache unavailable")
    tuner = op._get_tuner(*op._candidate_groups(*args))
    tuner.apply_flagtune()
    cfg = next(
        c
        for c in tuner.configs
        if c.kwargs["FAMILY"] == op._Algorithm[family]
        and c.kwargs["SPLIT_K"] == split_k
    )
    exact = {f"{m},{n},{k}": cfg.all_kwargs()}
    path.write_text(json.dumps(dict(exact=exact, buckets={})))

    def run():
        sa.mul_(0.5)
        out.fill_(float("nan"))
        op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
        ref = _scaled_fp8_reference(a, b, sa, sb).to(out.dtype)
        torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
        assert (guard[m:] == -7).all()

    run()
    assert tuner.inference_source == "exact"
    if split_k > 1:
        # A partial workspace and separate reduction cannot be replayed as one launch.
        run()
        assert not op._LAUNCHES
        return

    (plan,) = op._LAUNCHES.values()
    assert plan.jit is op._asm_gemm and plan.static_args[0] == m

    calls = []
    entry_run = LibEntry.run

    def record_entry(self, *args, **kwargs):
        if self is plan.entry:
            calls.append("entry")
        return entry_run(self, *args, **kwargs)

    monkeypatch.setattr(LibEntry, "run", record_entry)
    run()
    assert calls == ["entry"]


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (4, 1792, 5120),
        (12, 1792, 5120),
        (12, 4096, 1280),
        (12, 4608, 5120),
        (12, 5120, 2304),
        (12, 5120, 8192),
    ],
)
def test_mm_w8a8_fp8_hygon_inference_graph(monkeypatch, tmp_path, scalar, m, n, k):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    # Exercise both an invalid exact entry and a missing decode entry.
    # Neither may trigger online tuning during graph capture.
    path = tmp_path / "profile.json"
    exact = {f"{m},{n},{k}": {"num_warps": 12}} if m == 4 else {}
    path.write_text(json.dumps(dict(exact=exact, buckets={})))
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_PROFILE", str(path))
    monkeypatch.setattr(op, "_LAUNCHES", type(op._LAUNCHES)())

    def unexpected(*args, **kwargs):
        pytest.fail("Inference entered tuning")

    monkeypatch.setattr(op._PipelineTuner, "run", unexpected)
    a = torch.randn((m, k), device=flag_gems.device).mul_(0.1).to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device=a.device).mul_(0.1).to(a.dtype).T
    sa = torch.ones(1 if scalar else m, device=a.device)
    sb = torch.ones(n, device=a.device)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    args = (a, b, sa, sb, out)
    tuner = op._get_tuner(*op._candidate_groups(*args))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
        sa.fill_(0.25)
        graph.replay()
        expected = (a.float() @ b.float()) * sa[:, None] * sb
        torch.testing.assert_close(out, expected.bfloat16(), rtol=0.01, atol=0.01)
        assert tuner.benchmark_success_count == tuner.benchmark_cache_hit_count == 0
        assert tuner.inference_source == ("generic" if scalar else "local_split")
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_inference_switch(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_PROFILE", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.setattr(op, "_LAUNCHES", type(op._LAUNCHES)())
    m, n, k = 8, 32768, 1280
    a = torch.zeros((m, k), device=flag_gems.device, dtype=torch.float8_e4m3fn)
    b = torch.zeros((n, k), device=a.device, dtype=a.dtype).T
    sa = torch.ones(m, device=a.device)
    sb = torch.ones(n, device=a.device)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    tuner = op._get_tuner(*op._candidate_groups(a, b, sa, sb, out))
    calls = []
    monkeypatch.setattr(tuner, "run", lambda *args: calls.append(tuner._run_mode))

    def invoke():
        op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)

    invoke()
    assert not calls
    for mode in ("force_policy", "exhaustive_collection"):
        with tuner.use_run_mode(mode):
            invoke()
        assert calls[-1].value == mode
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "tune")
    invoke()
    assert len(calls) == 3
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    invoke()
    assert len(calls) == 4
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    tuner.apply_flagtune()


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_stream_cancellation():
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    m, n, k = 1, 128, 4096
    a = torch.ones((m, k), device=flag_gems.device).to(torch.float8_e4m3fn)
    w = torch.ones((n, k), device=a.device)
    w[:, k // 2 :] = -1
    b = w.to(a.dtype).T
    sa = torch.full((1,), 1e37, device=a.device)
    sb = torch.ones(n, device=a.device)
    out = torch.full((m, n), float("nan"), device=a.device, dtype=torch.bfloat16)
    # Individual 512 * 1e37 partials overflow, but the unscaled sum is zero.
    op._pipeline(
        a,
        b,
        sa,
        sb,
        out,
        m,
        n,
        k,
        True,
        False,
        str(a.device),
        BLOCK_M=16,
        BLOCK_N=32,
        BLOCK_K=256,
        GROUP_M=8,
        SPLIT_K=8,
        num_warps=4,
        num_stages=2,
    )
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_reference_profile(tmp_path):
    import triton

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    configs = [
        triton.Config(
            dict(
                BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, SPLIT_K=sk, FAMILY=0
            ),
            num_warps=4,
            num_stages=1,
        )
        for sk in (1, 2)
    ]
    path = tmp_path / "pinned.json"
    one, two = [cfg.all_kwargs() for cfg in configs]
    key = "256,4608,5120"
    path.write_text(
        json.dumps(
            dict(
                exact={key: two},
                buckets={},
                device_exact={key: {"cuda:0": one, "cuda:1": two}},
            )
        )
    )

    def pick(device, legal=configs):
        return op._inference_config(legal, 256, 4608, 5120, True, 64, str(path), device)

    for i, cfg in enumerate(configs):
        assert pick(torch.device("cuda", i)) == (cfg, "reference")
    with pytest.raises(ValueError, match="No FP8 reference"):
        pick("cuda:2")
    with pytest.raises(ValueError, match="Illegal FP8 reference"):
        pick("cuda:0", [configs[1]])


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize(
    "n,k,expected",
    [
        (
            1792,
            5120,
            "56226c90d5c66771d04bc0a78c3c2e4d0d1f44f71014a2d297549002989dfe38",
        ),
        (
            4096,
            1280,
            "415036e6f58099a67903471ed6e764de697197980e33b37618c6feaa339d1425",
        ),
        (
            4608,
            5120,
            "e39579bf3834161d90ae51a318e29c6e7ccbdf549669c1c5e2a1a96c44642f89",
        ),
        (
            5120,
            2304,
            "f7b3ac430869ebec82cd6f1fbc66c98c20c9fe2e7d5683d2caccaed6ff646a75",
        ),
        (
            5120,
            8192,
            "8190593827dcec9ff0899ef42ca95a4de892519301041b855044c8dd73366653",
        ),
        (
            25600,
            6144,
            "34e0edc7393382b6cbae8d1a77045e49cd4fa1ac02b78caa4e8fbd41157b9946",
        ),
        (
            32768,
            1280,
            "7bae1ff97553b69e310ebb7030acede17a1dea31475c8c39d0b9947d78398a6e",
        ),
    ],
)
def test_mm_w8a8_fp8_hygon_builtin_selection(monkeypatch, n, k, expected):
    """Pin the ordered M=1..1024 winners recorded on gfx938 with the full profile."""
    import hashlib

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    # Recreate the reference target without launching kernels or reading a profile.
    monkeypatch.setattr(
        op, "_offline_profile", lambda path: pytest.fail("profile read")
    )
    monkeypatch.setattr(op, "_asm_eligible", lambda *args: True)
    monkeypatch.setattr(op, "_supports_asm_launch", lambda waves: True)
    monkeypatch.setattr(op, "_supports_buffer_mode", lambda: False)
    monkeypatch.setattr(op, "_wide_enabled", lambda: True)
    monkeypatch.setattr(op.triton.knobs.hcu, "use_async_copy", False)
    monkeypatch.setattr(
        op.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=64),
    )
    tensors = dict.fromkeys(("A", "B", "SA", "SB", "C"), SimpleNamespace(device=0))
    generic = op._tuned("mm_w8a8_fp8")
    winners = []
    for m in range(1, 1025):
        groups, buffered = op._shape_groups(m, n, k)
        legal = op._prune(
            generic + op._extra_configs(groups, buffered), dict(tensors, M=m, N=n, K=k)
        )
        cfg, _ = op._inference_config(legal, m, n, k, True, 64, None, "cuda:0")
        # All nonzero tuning fields matter, including indexer and writeback options.
        winners.append(dict(op._signature(cfg.all_kwargs())))
    payload = json.dumps(winners, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == expected


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_builtin_priority(tmp_path):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")

    def config(family, bm, bn, bk, warps, group=1, **options):
        meta = dict(
            FAMILY=family,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group,
            SPLIT_K=1,
            **options,
        )
        return SimpleNamespace(
            kwargs=meta,
            num_warps=warps,
            num_stages=1,
            all_kwargs=lambda: dict(meta, num_warps=warps, num_stages=1, num_ctas=1),
        )

    generic = config(0, 128, 128, 128, 4, group=8)
    panel = config(8, 128, 256, 128, 8)
    transposed = config(12, 192, 256, 128, 12)
    plain = config(10, 256, 256, 128, 12, LONG_K=1)
    writeback = config(10, 256, 256, 128, 12, LONG_K=1, CACHE_WRITEBACK=1)

    def pick(m, *choices, nk=(4608, 5120), compatible=True, path=None):
        return op._inference_config(
            [generic, *choices], m, *nk, compatible, 64, path, "cuda:0"
        )

    assert pick(794, transposed, panel) == (panel, "bucket")
    assert pick(896, transposed, panel) == (panel, "bucket")
    assert pick(897, panel, transposed) == (transposed, "bucket")
    assert pick(1024, transposed) == (transposed, "bucket")
    assert pick(1024) == (generic, "bucket_fallback")
    assert pick(1025, transposed) == (generic, "generic")
    assert pick(794, panel, compatible=False) == (generic, "generic")
    assert pick(794, panel, nk=(4608, 4096)) == (generic, "generic")
    assert pick(229, transposed, nk=(5120, 8192)) == (transposed, "bucket_fallback")
    nk = (25600, 6144)
    assert pick(504, writeback, plain, nk=nk) == (plain, "exact")
    assert pick(504, writeback, nk=nk) == (writeback, "bucket")
    assert pick(505, plain, writeback, nk=nk) == (writeback, "bucket")

    # A user-provided partial profile must not silently borrow built-in choices.
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps(dict(exact={"794,4608,5120": transposed.all_kwargs()}, buckets={}))
    )
    assert pick(794, panel, transposed, path=str(path)) == (transposed, "exact")
    assert pick(795, panel, path=str(path)) == (generic, "generic")


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_bucket_topk(tmp_path):
    import triton

    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    configs = [
        triton.Config(
            dict(
                BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, SPLIT_K=sk, FAMILY=0
            ),
            num_warps=4,
            num_stages=1,
        )
        for sk in (1, 2, 4)
    ]
    a, b, c = configs
    one, two, four = [cfg.all_kwargs() for cfg in configs]
    key = "10,4608,5120"
    profile = dict(exact={}, buckets={key: four})

    def pick(name, legal, compatible=True):
        path = tmp_path / name
        path.write_text(json.dumps(profile))
        return op._inference_config(
            legal, 617, 4608, 5120, compatible, 64, str(path), "cuda:0"
        )

    assert pick("legacy", configs) == (c, "bucket")
    profile["bucket_fallbacks"] = {key: [two, one]}
    assert pick("primary", configs) == (c, "bucket")
    assert pick("second", [a, b]) == (b, "bucket_fallback")
    assert pick("third", [a]) == (a, "bucket_fallback")
    assert pick("incompatible", [a, b], False)[1] == "generic"
    profile["bucket_fallbacks"][key] = [two]
    assert pick("none", [a]) == (a, "generic")
    profile["exact"]["617,4608,5120"] = one
    assert pick("exact", configs) == (a, "exact")


@pytest.mark.mm_w8a8
def test_mm_w8a8_fp8_hygon_export_fallbacks(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from tools import hygon_fp8_export as export

    base = tmp_path / "base.json"
    out = tmp_path / "updated.json"
    patch = Path(export.__file__).with_name("hygon_fp8_gfx938_fallbacks.json")
    additions = json.loads(patch.read_text())
    key = "10,1792,5120"
    (panel,) = additions[key]
    assert (panel["FAMILY"], panel["SPLIT_K"]) == (8, 1)
    primary = dict(
        BLOCK_M=192,
        BLOCK_N=128,
        BLOCK_K=64,
        GROUP_M=1,
        FAMILY=4,
        SPLIT_K=1,
        num_warps=4,
        num_stages=1,
    )
    shape = "632,1792,5120"
    other = "9,1792,5120"
    profile = dict(
        exact={shape: primary},
        device_exact={shape: {"cuda:0": primary}},
        buckets={key: primary, other: panel},
    )
    base.write_text(json.dumps(profile))
    argv = [
        export.__file__,
        "--base-profile",
        str(base),
        "--add-bucket-fallbacks",
        str(patch),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    export.main()
    merged = json.loads(out.read_text())
    expected = {**export.DEFAULTS, **panel}
    assert merged == {**profile, "bucket_fallbacks": {key: [expected]}}
    assert json.loads(base.read_text()) == profile
    assert export.append_fallbacks(merged, additions) == merged
    older = dict(primary, FAMILY=0, SPLIT_K=2)
    existing = dict(profile, bucket_fallbacks={key: [older]})
    assert export.append_fallbacks(existing, additions)["bucket_fallbacks"][key] == [
        older,
        expected,
    ]
    with pytest.raises(ValueError, match="missing primary"):
        export.append_fallbacks(profile, {"11,1792,5120": [panel]})
    with pytest.raises(ValueError, match="single-kernel"):
        export.append_fallbacks(profile, {key: [older]})
    argv[-1] = str(base)
    with pytest.raises(SystemExit):
        export.main()
    assert json.loads(base.read_text()) == profile


@pytest.mark.mm_w8a8
def test_mm_w8a8_fp8_hygon_export_prefer_over_generic(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from tools import hygon_fp8_export as export

    patch = Path(export.__file__).with_name("hygon_fp8_gfx938_961_1024.json")
    additions = json.loads(patch.read_text())
    key = "16,4608,5120"
    (choice,) = additions[key]
    assert (choice["FAMILY"], choice["BLOCK_M"], choice["BLOCK_N"]) == (12, 192, 256)
    generic = dict(choice, FAMILY=0, BLOCK_M=128, BLOCK_N=128, num_warps=4)
    older = dict(generic, SPLIT_K=2)
    shape = "1024,4608,5120"
    other = "15,4608,5120"
    profile = dict(
        exact={shape: generic},
        device_exact={shape: {"cuda:0": generic}},
        buckets={key: generic, other: generic},
        bucket_fallbacks={key: [older, choice]},
    )
    assert export.append_fallbacks(profile, additions) == profile
    base = tmp_path / "base.json"
    out = tmp_path / "out.json"
    base.write_text(json.dumps(profile))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            export.__file__,
            "--base-profile",
            str(base),
            "--add-bucket-fallbacks",
            str(patch),
            "--prefer-over-generic",
            "--out",
            str(out),
        ],
    )
    export.main()
    merged = json.loads(out.read_text())
    assert merged == dict(
        profile,
        buckets={key: {**export.DEFAULTS, **choice}, other: generic},
        bucket_fallbacks={key: [generic, older]},
    )
    assert json.loads(base.read_text()) == profile
    assert (
        export.append_fallbacks(merged, additions, prefer_over_generic=True) == merged
    )
    specialized = dict(merged, buckets={key: dict(choice, FAMILY=10)})
    assert (
        export.append_fallbacks(specialized, additions, prefer_over_generic=True)[
            "buckets"
        ]
        == specialized["buckets"]
    )


@pytest.mark.mm_w8a8
def test_mm_w8a8_fp8_hygon_export_exact(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from tools import hygon_fp8_export as export

    patch = Path(export.__file__).with_name("hygon_fp8_gfx938_exact.json")
    updates = json.loads(patch.read_text())
    shape = "1024,4608,5120"
    previous = updates[shape]["previous"]
    preferred = updates[shape]["preferred"]
    assert (preferred["FAMILY"], preferred["num_warps"]) == (12, 12)
    other = "992,4608,5120"
    profile = dict(
        exact={shape: previous, other: previous},
        device_exact={shape: {"cuda:0": previous}},
        buckets={"16,4608,5120": previous},
    )
    base = tmp_path / "base.json"
    out = tmp_path / "out.json"
    base.write_text(json.dumps(profile))
    argv = [
        "export",
        "--base-profile",
        str(base),
        "--update-exact",
        str(patch),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    export.main()
    updated = json.loads(out.read_text())
    assert updated == dict(
        profile, exact={shape: {**export.DEFAULTS, **preferred}, other: previous}
    )
    assert export.update_exact(updated, updates) == updated
    assert json.loads(base.read_text()) == profile
    for exact in ({}, {shape: dict(previous, num_warps=4)}):
        with pytest.raises(ValueError, match="unexpected exact"):
            export.update_exact(dict(profile, exact=exact), updates)
    with pytest.raises(ValueError, match="invalid exact configuration"):
        export.update_exact(
            profile, {shape: dict(updates[shape], preferred=dict(preferred, SPLIT_K=2))}
        )
    argv[-1] = str(patch)
    with pytest.raises(SystemExit):
        export.main()


@pytest.mark.mm_w8a8
def test_mm_w8a8_fp8_hygon_fill_missing_buckets(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from tools import hygon_fp8_export as export

    patch = Path(export.__file__).with_name("hygon_fp8_gfx938_prefill.json")
    data = json.loads(patch.read_text())
    key = "13,4608,5120"
    choice = data["buckets"][key]
    assert choice["FAMILY"] == 8
    assert set(data["buckets"]) == {
        f"{i},{n},{k}" for i in (1, 3, 13, 15) for n, k in export.PROJECTIONS
    }
    for n, k in export.PROJECTIONS:
        cfg = data["buckets"][f"13,{n},{k}"]
        assert cfg["FAMILY"] and cfg["SPLIT_K"] == 1

    original = dict(choice, FAMILY=0, BLOCK_M=128, BLOCK_N=128, num_warps=4)
    shape = "800,4608,5120"
    primaries = dict.fromkeys(data["bucket_fallbacks"], original)
    profile = dict(
        exact={shape: original},
        device_exact={shape: {"cuda:0": original}},
        buckets=primaries,
        bucket_fallbacks={"9,1792,5120": [original]},
    )
    base = tmp_path / "base.json"
    out = tmp_path / "out.json"
    base.write_text(json.dumps(profile))
    argv = [
        export.__file__,
        "--base-profile",
        str(base),
        "--fill-missing-buckets",
        str(patch),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    export.main()
    merged = json.loads(out.read_text())
    assert merged["buckets"][key] == {**export.DEFAULTS, **choice}
    assert merged["exact"] == profile["exact"]
    assert merged["device_exact"] == profile["device_exact"]
    assert merged["bucket_fallbacks"]["9,1792,5120"][0] == original
    assert all(merged["buckets"][k] == v for k, v in primaries.items())
    assert export.fill_missing_buckets(merged, data) == merged
    assert json.loads(base.read_text()) == profile
    custom = dict(merged, buckets={**merged["buckets"], key: original})
    assert export.fill_missing_buckets(custom, data) == custom
    for bad in ({"17,4608,5120": choice}, {key: dict(choice, SPLIT_K=2)}, {key: {}}):
        with pytest.raises(ValueError, match="invalid bucket primary"):
            export.fill_missing_buckets(profile, {"buckets": bad})
    argv[-1] = str(patch)
    with pytest.raises(SystemExit):
        export.main()


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_preload_requires_wheels(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    monkeypatch.setattr(op._fp8_host, "operators", None)
    for ext in (None, SimpleNamespace(prepare_jit=lambda device: 1)):
        monkeypatch.setattr(op._fp8_host, "_extension", lambda: ext)
        for prepare in (op.prepare_jit, op.prepare_aot):
            with pytest.raises(RuntimeError, match="flag-gems-cpp-hcu"):
                prepare()
        assert op._fp8_host.operators is None

    # An ordinary Python call still reaches tensor validation without wheels.
    dummy = torch.empty(1)
    with pytest.raises(ValueError, match="two-dimensional"):
        op.mm_w8a8_fp8(dummy, dummy, dummy, dummy)

    def fail(*args, **kwargs):
        raise RuntimeError("preload failure")

    monkeypatch.setattr(op, "_instrumented", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    ext = SimpleNamespace(require_wheels=lambda: None, prepare_jit=fail)
    monkeypatch.setattr(op._fp8_host, "_extension", lambda: ext)
    with pytest.raises(RuntimeError, match="preload failure"):
        op.prepare_jit()
    ext.prepare_jit = lambda device: 0
    with pytest.raises(RuntimeError, match="no signatures"):
        op.prepare_jit()
    assert op._fp8_host.operators is None
    monkeypatch.setattr(
        op._fp8_host, "operators", SimpleNamespace(mm_w8a8_fp8_out=fail)
    )
    with pytest.raises(RuntimeError, match="preload failure"):
        op.mm_w8a8_fp8_out(dummy, dummy, dummy, dummy, out=dummy)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_wheel_pair(monkeypatch):
    from importlib import metadata

    from flag_gems import config
    from flag_gems.runtime.backend._hygon import _fp8_host as host

    monkeypatch.setattr(config, "use_c_extension", True)
    monkeypatch.setattr(
        metadata, "distribution", lambda name: SimpleNamespace(version=name)
    )
    with pytest.raises(RuntimeError, match="Found flag-gems and flag-gems-cpp-hcu"):
        host._check_wheels("liboperators.so")

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    with pytest.raises(RuntimeError, match="flag-gems-cpp-hcu"):
        host._check_wheels("liboperators.so")


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_wheel_files(tmp_path):
    from importlib import metadata

    from flag_gems.runtime.backend._hygon import _fp8_host as host

    info = tmp_path / "example-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: example\nVersion: 1\n")
    (info / "WHEEL").write_text("Wheel-Version: 1.0\n")
    (info / "RECORD").write_text(
        "liboperators.so,sha256=47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU,0\n"
    )
    dist = metadata.Distribution.at(info)
    library = tmp_path / "liboperators.so"
    library.touch()
    host._verify_files(dist, [library])
    library.write_bytes(b"replaced")
    with pytest.raises(RuntimeError, match="differs"):
        host._verify_files(dist, [library])
    other = tmp_path / "untracked.so"
    other.touch()
    with pytest.raises(RuntimeError, match="missing from"):
        host._verify_files(dist, [other])
    (info / "WHEEL").unlink()
    with pytest.raises(RuntimeError, match="Missing WHEEL"):
        host._verify_files(dist, [library])


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
@pytest.mark.parametrize("entry", ["python", "pybind", "dispatcher"])
def test_mm_w8a8_fp8_hygon_public_contract(entry, monkeypatch):
    from flag_gems import config

    if entry != "python" and not hasattr(config.c_operators, "mm_w8a8_fp8_out"):
        pytest.skip("requires HCU C++ extension")
    api = {
        "python": flag_gems,
        "pybind": config.c_operators,
        "dispatcher": torch.ops.flag_gems,
    }[entry]
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    m, n, k = 32, 16, 64
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(a.dtype).T
    sa, sb = _external_scales(a, b, rowwise=True)
    kwargs = dict(input=a, mat2=b, scale_a=sa[:, None], scale_b=sb[None, :])
    ref = _scaled_fp8_reference(a, b, sa, sb)
    result = api.mm_w8a8_fp8(**kwargs)
    torch.testing.assert_close(result, ref.bfloat16(), rtol=0.01, atol=0.01)
    out = torch.empty(0, device=a.device, dtype=torch.float32)
    assert api.mm_w8a8_fp8_out(**kwargs, out_dtype=out.dtype, out=out) is out
    torch.testing.assert_close(out, ref, rtol=5e-4, atol=0.003)
    if entry == "python":
        assert api.mm_w8a8_fp8(**kwargs, out=out) is out
        assert api.mm_w8a8_fp8(a, b, sa, sb, torch.float16).dtype == torch.float16
    elif entry == "dispatcher":
        assert "Tensor(a!) out) -> Tensor(a!)" in str(
            api.mm_w8a8_fp8_out.default._schema
        )
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        fp8 = api.mm_w8a8_fp8(a, b, sa, sb, out_dtype=dtype)
        torch.testing.assert_close(
            fp8.float(), ref.to(dtype).float(), rtol=0.001, atol=0.002
        )
    for key in ("bias", "scale_result"):
        with pytest.raises(
            (NotImplementedError, RuntimeError), match="bias or scale_result"
        ):
            api.mm_w8a8_fp8(**kwargs, **{key: sa})
    with pytest.raises(
        (ValueError, RuntimeError), match="out_dtype must match out.dtype"
    ):
        api.mm_w8a8_fp8_out(**kwargs, out_dtype=torch.float16, out=out)
    with pytest.raises((ValueError, RuntimeError), match="scale_a must be a scalar"):
        api.mm_w8a8_fp8_out(a, b, sa[None, :], sb, out=out)
    with pytest.raises((ValueError, RuntimeError), match="scale_b must be a scalar"):
        api.mm_w8a8_fp8_out(a, b, sa, sb[:, None], out=out)
    with pytest.raises((ValueError, RuntimeError), match="out must have shape"):
        api.mm_w8a8_fp8_out(**kwargs, out=out[:1])
    torch.testing.assert_close(out, ref, rtol=5e-4, atol=0.003)


@pytest.mark.mm_w8a8
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP8 backend")
def test_mm_w8a8_fp8_hygon_jit_graph(monkeypatch):
    op = importlib.import_module("flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8")
    if not hasattr(op._fp8_host._extension(), "prepare_jit"):
        pytest.skip("requires HCU JIT extension")
    if not op._is_gfx938(torch.device(flag_gems.device)):
        pytest.skip("requires gfx938")
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_DISPATCH", "heuristic")
    monkeypatch.setenv("FLAGGEMS_HYGON_FP8_WS_WIDE", "1")
    monkeypatch.delenv("FLAGGEMS_HYGON_FP8_PROFILE", raising=False)
    monkeypatch.setattr(op._fp8_host, "operators", None)
    monkeypatch.setattr(
        op, "_run", lambda *args, **kw: pytest.fail("unexpected fallback")
    )
    count = op.prepare_jit()
    assert count > 0
    frozen = op._fp8_host._extension()._Freeze()
    monkeypatch.setattr(op.triton, "compile", lambda *args, **kw: pytest.fail("JIT"))
    assert op.prepare_jit() == op.prepare_aot() == count

    # A miss during capture alone would not detect a cold launch *before*
    # capture. Freeze first and require native acceptance for every row count.
    _, projections = op._gfx938_rules()
    assert len(projections) == 7
    for n, k in projections:
        a = torch.zeros((1024, k), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.zeros((n, k), device="cuda", dtype=a.dtype).T
        sa = torch.ones(1024, device="cuda")
        sb = torch.ones(n, device="cuda")
        out = torch.empty((1024, n), device="cuda", dtype=torch.bfloat16)
        for m in range(1, 1025):
            assert op._fp8_host._extension().try_jit(a[:m], b, sa[:m], sb, out[:m]), (
                m,
                n,
                k,
            )
        assert not out.count_nonzero()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for m, n, k in (
            (3, 1792, 5120),
            (12, 25600, 6144),
            (12, 32768, 1280),
            (16, 4608, 5120),
            (32, 4096, 1280),
            (257, 1792, 5120),
            (232, 4608, 5120),
            (994, 4608, 5120),
        ):
            a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
            b = torch.randn(n, k, device="cuda").to(a.dtype).T
            sa = torch.rand(m, 1, device="cuda")
            sb = torch.rand(1, n, device="cuda")
            ref = _scaled_fp8_reference(a, b, sa, sb).bfloat16()
            out = op.mm_w8a8_fp8(a, b, sa, sb)
            torch.testing.assert_close(out, ref, atol=0.01, rtol=0.01)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                op.mm_w8a8_fp8_out(a, b, sa, sb, out=out)
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, ref, atol=0.01, rtol=0.01)
        for api in (flag_gems, op._fp8_host.operators, torch.ops.flag_gems):
            empty = torch.empty(0, device=a.device, dtype=out.dtype)
            assert api.mm_w8a8_fp8_out(a, b, sa, sb, out=empty) is empty
            torch.testing.assert_close(empty, ref, atol=0.01, rtol=0.01)
            with pytest.raises(ValueError, match="scale_a must be a scalar"):
                api.mm_w8a8_fp8_out(a, b, sa.T, sb, out=out)
            with pytest.raises(ValueError, match="scale_b must be a scalar"):
                api.mm_w8a8_fp8_out(a, b, sa, sb.T, out=out)
        assert not op._fp8_host._extension().try_jit(a, b, sa, sb, out.float())
        assert not op._fp8_host._extension().try_jit(a, b, sa[1:], sb, out)
        monkeypatch.setenv("FLAGGEMS_HYGON_FP8_PROFILE", "override.json")
        assert not op._fp8_host._extension().try_jit(a, b, sa, sb, out)
    stream.synchronize()
    del frozen
