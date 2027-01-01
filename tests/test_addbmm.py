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

import logging
import os

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

if QUICK_MODE:
    # Reduced shapes for CI quick mode
    MNK_SHAPES = [
        (1, 1, 32),
        (16, 16, 64),
    ]
else:
    # Standard test shapes covering small, medium, large and non-aligned dimensions
    MNK_SHAPES = [
        (1, 1, 32),
        (16, 16, 64),
        (15, 160, 1024),
        (128, 256, 512),
        (256, 256, 256),
        (495, 5333, 71),
        (1024, 1024, 128),
    ]


@pytest.mark.addbmm
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_addbmm(M, N, K, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skiping fp32 addbmm test on tsingmicro platform")

    if flag_gems.vendor_name == "mthreads" and dtype in [torch.float16, torch.bfloat16]:
        os.environ["MUSA_ENABLE_SQMMA"] = "1"
    batch = 4
    mat1 = torch.randn((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((batch, K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)

    alpha = beta = scalar

    ref_out = torch.addbmm(ref_bias, ref_mat1, ref_mat2, alpha=alpha, beta=beta)
    res_out = flag_gems.addbmm(bias, mat1, mat2, beta=beta, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)

    if flag_gems.vendor_name == "mthreads" and dtype in [torch.float16, torch.bfloat16]:
        del os.environ["MUSA_ENABLE_SQMMA"]


# Backward computes three matrix gradients, so use compact aligned and non-aligned
# cases instead of the much larger forward-only stress shapes above.
ADDBMM_BACKWARD_SHAPES = [
    (2, 3, 5, 4),
    (3, 16, 24, 32),
    (4, 31, 17, 29),
]


def _addbmm_backward_atol(dtype):
    # Native CUDA addbmm backward itself differs from the CPU FP64 reference by
    # up to roughly 8e-4 per reduction element for FP32 GEMMs on H20.
    return 1e-3 if dtype == torch.float32 else 1e-4


@pytest.mark.addbmm_backward
@pytest.mark.parametrize("B, M, N, K", ADDBMM_BACKWARD_SHAPES)
@pytest.mark.parametrize("alpha,beta", [(0.5, -0.75), (-1.25, 0.25)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_addbmm_backward(B, M, N, K, alpha, beta, dtype):
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    batch1 = torch.randn((B, M, K), dtype=dtype, device=flag_gems.device)
    batch2 = torch.randn((B, K, N), dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(bias)
    ref_bias = utils.to_reference(bias.detach()).requires_grad_()
    ref_batch1 = utils.to_reference(batch1.detach()).requires_grad_()
    ref_batch2 = utils.to_reference(batch2.detach()).requires_grad_()
    res_bias = bias.detach().requires_grad_()
    res_batch1 = batch1.detach().requires_grad_()
    res_batch2 = batch2.detach().requires_grad_()

    ref_out = torch.addbmm(ref_bias, ref_batch1, ref_batch2, beta=beta, alpha=alpha)
    res_out = flag_gems.addbmm(res_bias, res_batch1, res_batch2, beta=beta, alpha=alpha)
    ref_grads = torch.autograd.grad(
        ref_out,
        (ref_bias, ref_batch1, ref_batch2),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(res_out, (res_bias, res_batch1, res_batch2), grad)
    direct_grads = flag_gems.addbmm_backward(
        grad, batch1, batch2, beta=beta, alpha=alpha
    )

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    atol = _addbmm_backward_atol(dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype, reduce_dim=N, atol=atol)
    utils.gems_assert_close(res_grads[2], ref_grads[2], dtype, reduce_dim=M, atol=atol)
    utils.gems_assert_close(direct_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(
        direct_grads[1], ref_grads[1], dtype, reduce_dim=N, atol=atol
    )
    utils.gems_assert_close(
        direct_grads[2], ref_grads[2], dtype, reduce_dim=M, atol=atol
    )


@pytest.mark.addbmm_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_addbmm_backward_registered_dispatch(dtype, caplog):
    B, M, N, K = 2, 8, 12, 16
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device, requires_grad=True)
    batch1 = torch.randn(
        (B, M, K), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    batch2 = torch.randn(
        (B, K, N), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(bias)
    ref_bias = utils.to_reference(bias.detach()).requires_grad_()
    ref_batch1 = utils.to_reference(batch1.detach()).requires_grad_()
    ref_batch2 = utils.to_reference(batch2.detach()).requires_grad_()
    ref_grads = torch.autograd.grad(
        torch.addbmm(ref_bias, ref_batch1, ref_batch2, beta=0.75, alpha=-0.5),
        (ref_bias, ref_batch1, ref_batch2),
        utils.to_reference(grad),
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["addbmm"])
        res_out = torch.addbmm(bias, batch1, batch2, beta=0.75, alpha=-0.5)
        assert "AddbmmFunction" in res_out.grad_fn.name()
        with caplog.at_level(logging.DEBUG):
            res_grads = torch.autograd.grad(res_out, (bias, batch1, batch2), grad)
        if flag_gems.vendor_name == "ascend":
            assert "GEMS_ASCEND ADDBMM_BACKWARD" in caplog.messages
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    atol = _addbmm_backward_atol(dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype, reduce_dim=N, atol=atol)
    utils.gems_assert_close(res_grads[2], ref_grads[2], dtype, reduce_dim=M, atol=atol)


@pytest.mark.addbmm_backward
@pytest.mark.parametrize("required_input", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_addbmm_backward_single_input(required_input, dtype):
    B, M, N, K = 2, 7, 11, 13
    inputs = [
        torch.randn((M, N), dtype=dtype, device=flag_gems.device),
        torch.randn((B, M, K), dtype=dtype, device=flag_gems.device),
        torch.randn((B, K, N), dtype=dtype, device=flag_gems.device),
    ]
    inputs[required_input].requires_grad_()
    grad = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_inputs = [utils.to_reference(value.detach()) for value in inputs]
    ref_inputs[required_input].requires_grad_()

    ref_out = torch.addbmm(*ref_inputs, beta=0.75, alpha=-0.5)
    res_out = flag_gems.addbmm(*inputs, beta=0.75, alpha=-0.5)
    ref_grad = torch.autograd.grad(
        ref_out, ref_inputs[required_input], utils.to_reference(grad)
    )[0]
    res_grad = torch.autograd.grad(res_out, inputs[required_input], grad)[0]

    reduce_dim = N if required_input == 1 else M if required_input == 2 else 1
    utils.gems_assert_close(
        res_grad,
        ref_grad,
        dtype,
        reduce_dim=reduce_dim,
        atol=_addbmm_backward_atol(dtype),
    )


@pytest.mark.addbmm_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_addbmm_backward_noncontiguous(dtype):
    B, M, N, K = 2, 9, 7, 11
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device, requires_grad=True)
    batch1 = torch.randn((B, K, M), dtype=dtype, device=flag_gems.device).transpose(
        1, 2
    )
    batch2 = torch.randn((B, N, K), dtype=dtype, device=flag_gems.device).transpose(
        1, 2
    )
    batch1.requires_grad_()
    batch2.requires_grad_()
    grad = torch.randn_like(bias)
    ref_bias = utils.to_reference(bias.detach()).requires_grad_()
    ref_batch1 = utils.to_reference(batch1.detach()).requires_grad_()
    ref_batch2 = utils.to_reference(batch2.detach()).requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.addbmm(ref_bias, ref_batch1, ref_batch2, beta=0.75, alpha=-0.5),
        (ref_bias, ref_batch1, ref_batch2),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.addbmm(bias, batch1, batch2, beta=0.75, alpha=-0.5),
        (bias, batch1, batch2),
        grad,
    )

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    atol = _addbmm_backward_atol(dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype, reduce_dim=N, atol=atol)
    utils.gems_assert_close(res_grads[2], ref_grads[2], dtype, reduce_dim=M, atol=atol)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend", reason="This test uses the CUDA profiler"
)
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_addbmm_backward_fused_kernel_count():
    """All three gradients are emitted by one target Triton kernel."""
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "torch.profiler reports GCU kernel events with device_time_total==0, "
            "so the single-launch assertion cannot observe device activity on enflame"
        )
    from torch.profiler import ProfilerActivity, profile

    B, M, N, K = 2, 64, 48, 32
    dtype = torch.float16
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device, requires_grad=True)
    batch1 = torch.randn(
        (B, M, K), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    batch2 = torch.randn(
        (B, K, N), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(bias)
    out = flag_gems.addbmm(bias, batch1, batch2, beta=0.75, alpha=-0.5)

    # Warm up autotuning before profiling the steady-state launch count.
    torch.autograd.grad(out, (bias, batch1, batch2), grad, retain_graph=True)
    flag_gems.runtime.torch_device_fn.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, (bias, batch1, batch2), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [(name, count) for name, count in launches if "addbmm_backward" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend DMA layouts")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "b,m,n,k,layout",
    [
        (2, 1, 64, 4096, "dense"),
        (2, 1, 64, 4096, "transpose"),
        (2, 1, 64, 199, "transpose"),
        (4, 32, 256, 2048, "dense"),
        (8, 65, 127, 1025, "dense"),
        (2, 1, 64, 199, "dense"),
        (2, 1, 137, 17, "slice"),
        (2, 32, 64, 129, "slice"),
        (2, 32, 64, 199, "dense"),
        (2, 32, 64, 256, "slice"),
        (2, 32, 64, 256, "offset"),
        (2, 32, 64, 256, "step"),
        (2, 32, 64, 256, "expand"),
        (2, 129, 131, 33, "transpose"),
        (2, 9, 1, 1, "singleton"),
        (2, 1, 64, 128, "offset"),
    ],
)
def test_addbmm_backward_layout(b, m, n, k, layout, dtype):
    def make(*shape):
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)

    grad = make(m, n)
    batch1 = make(b, m, k)
    batch2 = make(b, k, n)
    if layout == "slice":
        grad = make(m, n + 1)[:, :n]
        batch1 = make(b, m, k + 1)[:, :, :k]
        batch2 = make(b, k, n + 1)[:, :, :n]
    elif layout == "offset":
        batch2 = make(b * k * n + 1)[1:].view(b, k, n)
    elif layout == "step":
        grad = make(m, n * 2)[:, ::2]
    elif layout == "expand":
        grad = make(1, n).expand(m, n)
        batch1 = make(1, m, k).expand(b, m, k)
    elif layout == "singleton":
        grad = grad.as_strided((m, 1), (1, 0))
        batch1 = batch1.as_strided((b, m, 1), (m, 1, 0))
        batch2 = batch2.as_strided((b, 1, 1), (1, 0, 0))
    elif layout == "transpose":
        batch2 = make(b, n, k).transpose(1, 2)

    inputs = (make(m, n), batch1, batch2)
    ref = [utils.to_reference(x, upcast=True).requires_grad_() for x in inputs]
    expected = torch.autograd.grad(
        torch.addbmm(*ref, beta=0.75, alpha=-0.5),
        ref,
        utils.to_reference(grad, upcast=True),
    )
    actual = flag_gems.addbmm_backward(grad, batch1, batch2, beta=0.75, alpha=-0.5)
    utils.gems_assert_close(actual[0], expected[0], dtype)
    for i, size in ((1, n), (2, m)):
        utils.gems_assert_close(
            actual[i],
            expected[i],
            dtype,
            reduce_dim=size,
            atol=_addbmm_backward_atol(dtype),
        )


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend empty reductions")
@pytest.mark.parametrize(
    "b,m,n,k", [(2, 0, 7, 11), (2, 5, 0, 11), (0, 5, 7, 11), (2, 5, 7, 0)]
)
def test_addbmm_backward_empty(b, m, n, k):
    grad = torch.ones((m, n), device=flag_gems.device)
    x = torch.empty((b, m, k), device=flag_gems.device)
    y = torch.empty((b, k, n), device=flag_gems.device)
    expected = (grad, torch.zeros_like(x), torch.zeros_like(y))
    for mask in [(True, True, True), (False, True, False), (False, False, False)]:
        actual = flag_gems.addbmm_backward(grad, x, y, needs_input_grad=mask)
        for need, got, ref in zip(mask, actual, expected):
            if need:
                utils.gems_assert_equal(got, utils.to_reference(ref))
            else:
                assert got is None


@pytest.mark.addbmm_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend broadcast bias reduction"
)
@pytest.mark.parametrize(
    "m,n,bias_shape",
    [(8, 8, (8,)), (5, 7, (5, 1)), (5, 7, ()), (0, 7, (7,)), (3, 4097, (1, 4097))],
)
def test_addbmm_backward_broadcast_bias(m, n, bias_shape):
    bias = torch.randn(bias_shape, device=flag_gems.device, requires_grad=True)
    x = torch.randn((2, m, 16), device=flag_gems.device)
    y = torch.randn((2, 16, n), device=flag_gems.device)
    grad = torch.randn((m, n), device=flag_gems.device)
    out = flag_gems.addbmm(bias, x, y, beta=-0.5)
    actual = torch.autograd.grad(out, bias, grad)[0]
    expected = utils.to_reference(grad, upcast=True).sum_to_size(bias_shape) * -0.5
    utils.gems_assert_close(
        actual, expected, bias.dtype, reduce_dim=max(m * n // bias.numel(), 1)
    )


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend bias reduction")
@pytest.mark.parametrize("shape", [(), (2,), (2, 1)])
def test_addbmm_backward_scale_before_bias_reduction(shape):
    # Two unscaled values exceed FP32 range, but the bias gradient is finite.
    device = flag_gems.device
    bias = torch.zeros(shape, device=device, requires_grad=True)
    x = torch.ones((1, 2, 16), device=device)
    y = torch.ones((1, 16, 2), device=device)
    grad = torch.full((2, 2), 2.0**127, device=device)
    out = flag_gems.addbmm(bias, x, y, beta=0.25)
    (actual,) = torch.autograd.grad(out, bias, grad)
    expected = (grad.cpu() * 0.25).sum_to_size(shape)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dtype promotion")
def test_addbmm_backward_promoted_gradients():
    bias = torch.randn((4, 8), device=flag_gems.device, requires_grad=True)
    x = torch.randn(
        (2, 4, 16), device=flag_gems.device, dtype=torch.float16, requires_grad=True
    )
    y = torch.randn(
        (2, 16, 8), device=flag_gems.device, dtype=torch.float16, requires_grad=True
    )
    grad = torch.randn_like(bias)
    out = flag_gems.addbmm(bias, x, y)
    actual = torch.autograd.grad(out, (bias, x, y), grad)
    ref = [
        utils.to_reference(t.detach(), upcast=True).requires_grad_()
        for t in (bias, x, y)
    ]
    expected = torch.autograd.grad(
        torch.addbmm(*ref), ref, utils.to_reference(grad, upcast=True)
    )
    for a, g, t, dim in zip(actual, expected, (bias, x, y), (1, 8, 4)):
        utils.gems_assert_close(a, g, t.dtype, reduce_dim=dim)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend M=1 vector kernel"
)
@pytest.mark.parametrize(
    "n,k,transpose", [(2, 1, False), (64, 65, False), (129, 65, True)]
)
@pytest.mark.parametrize("alpha", [0.3, 2.0])
def test_addbmm_backward_scale_after_product(n, k, transpose, alpha):
    # K=65 covers a full vector tile and a tail. N=129 splits the cancelling
    # terms across two reductions in the transposed path.
    grad = torch.zeros((1, n), dtype=torch.float32)
    y = torch.zeros((1, k, n), dtype=torch.float32)
    if alpha == 0.3:
        grad[0, 0], grad[0, -1] = 7.0, -5.0
        y[:, :, 0], y[:, :, -1] = 5 * 2**20, 7 * 2**20
    else:
        # alpha * grad overflows, but both final gradients are finite.
        grad[0, 0] = float(2**127)
        y[:, :, 0] = 0.25
    x = torch.full((1, 1, k), 0.25, dtype=torch.float32)
    expected_x = (grad.double() @ y.double().transpose(1, 2)) * alpha
    expected_y = (x.double().transpose(1, 2) @ grad.double()) * alpha
    grad, x, y = (t.to(flag_gems.device) for t in (grad, x, y))
    if transpose:
        y = y.transpose(1, 2).contiguous().transpose(1, 2)
    _, dx, dy = flag_gems.addbmm_backward(grad, x, y, alpha=alpha)
    torch.testing.assert_close(dx.cpu(), expected_x.float(), rtol=0, atol=0)
    torch.testing.assert_close(dy.cpu(), expected_y.float(), rtol=1e-6, atol=0)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend peak allocation")
@pytest.mark.parametrize(
    "target,promote", [(0, False), (0, True), (1, False), (2, False)]
)
def test_addbmm_backward_unused_expanded_input(target, promote):
    b, m, n, k = 16, 32, 32, 1024
    device = flag_gems.device
    dtype = torch.float16
    bias = torch.ones((m, n), device=device, dtype=torch.float32 if promote else dtype)
    # Only expand operands whose values are not needed by the requested gradient.
    x = torch.ones((b if target == 2 else 1, m, k), device=device, dtype=dtype)
    y = torch.ones((b if target == 1 else 1, k, n), device=device, dtype=dtype)
    args = (bias, x.expand(b, m, k), y.expand(b, k, n))
    arg = args[target].requires_grad_()
    out = flag_gems.addbmm(*args, beta=0.75, alpha=-0.5)
    grad = torch.ones_like(out)

    # Warm up before measuring only temporary allocations in backward.
    torch.autograd.grad(out, arg, grad, retain_graph=True)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    (actual,) = torch.autograd.grad(out, arg, grad)
    torch.npu.synchronize()
    temporary = torch.npu.max_memory_allocated() - torch.npu.memory_allocated()
    assert temporary < b * m * k * x.element_size()
    expected = (0.75, -0.5 * n, -0.5 * m)[target]
    actual = actual.cpu()
    torch.testing.assert_close(actual, torch.full_like(actual, expected))


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend saved tensors")
def test_addbmm_backward_saved_layout_and_version():
    def unpack(t):
        return t.mT.contiguous().mT

    inputs = [
        torch.ones(size, device=flag_gems.device, requires_grad=True)
        for size in ((8, 16), (2, 8, 32), (2, 32, 16))
    ]
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
        out = flag_gems.addbmm(*inputs, alpha=-0.5, beta=0.75)
    grad = torch.ones_like(out)
    for retain in (True, False):
        grads = torch.autograd.grad(out, inputs, grad, retain_graph=retain)
        for g, value in zip(grads, (0.75, -8.0, -4.0)):
            actual = g.cpu()
            torch.testing.assert_close(actual, torch.full_like(actual, value))

    out = flag_gems.addbmm(*inputs)
    with torch.no_grad():
        inputs[1].add_(1)
    with pytest.raises(RuntimeError, match="inplace"):
        torch.autograd.grad(out, inputs, grad)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend cached launch")
@pytest.mark.parametrize("m", [1, 32])
@pytest.mark.parametrize("autograd", [False, True])
def test_addbmm_backward_cached_scalars_and_stream(m, autograd, caplog):
    device = flag_gems.device
    grad = torch.ones((m, 64), device=device)
    x = torch.ones((2, m, 128), device=device)
    y = torch.ones((2, 128, 64), device=device)
    if autograd:
        args = (
            torch.zeros_like(grad, requires_grad=True),
            x.requires_grad_(),
            y.requires_grad_(),
        )
        out = flag_gems.addbmm(*args, alpha=-0.25, beta=0.75)
        torch.autograd.grad(out, args, grad, retain_graph=True)
        # Warming a second graph must not replace the first graph's scalars.
        torch.autograd.grad(flag_gems.addbmm(*args), args, grad)
    else:
        flag_gems.addbmm_backward(grad, x, y)
    stream = torch.npu.Stream(device=grad.device)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream), caplog.at_level(logging.DEBUG):
        if autograd:
            result = torch.autograd.grad(out, args, grad * 2)
        else:
            result = flag_gems.addbmm_backward(grad * 2, x, y, alpha=-0.25, beta=0.75)
        copies = [t.clone() for t in result]
    stream.synchronize()
    assert "GEMS_ASCEND ADDBMM_BACKWARD" in caplog.messages
    for actual, value in zip(copies, (1.5, -32.0, -0.5 * m)):
        actual = actual.cpu()
        torch.testing.assert_close(actual, torch.full_like(actual, value))


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Cube precision")
@pytest.mark.parametrize("m,n", [(4, 8), (32, 64), (129, 131)])
def test_addbmm_backward_fp32_cancellation(m, n):
    # Rounding dot inputs to a 10-bit mantissa would erase this residual.
    grad = torch.zeros((m, n))
    grad[:2, :2] = torch.tensor([[1 + 2**-13, -1.0], [-1.0, 1.0]])
    x = torch.full((2, m, 128), 128.0, device=flag_gems.device)
    y = torch.full((2, 128, n), 128.0, device=flag_gems.device)
    _, gx, gy = flag_gems.addbmm_backward(grad.to(flag_gems.device), x, y)
    want_x = (grad.sum(1) * 128)[None, :, None].expand(x.shape)
    want_y = (grad.sum(0) * 128)[None, None, :].expand(y.shape)
    torch.testing.assert_close(gx.cpu(), want_x, rtol=0, atol=0)
    torch.testing.assert_close(gy.cpu(), want_y, rtol=0, atol=0)


@pytest.mark.addbmm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Cube precision")
def test_addbmm_backward_after_hf32_conv():
    import torch_npu

    # A native convolution can leave the 910B Cube in HF32 mode. Check both
    # entry points and a second backward on a retained graph.
    device = flag_gems.device
    volume = torch.randn(2, 8, 12, 24, 24, device=device)
    weight = torch.randn(32, 8, 3, 3, 3, device=device)
    grad = torch.zeros(32, 64)
    grad[:2, :2] = torch.tensor([[1 + 2**-13, -1.0], [-1.0, 1.0]])
    expected = (
        grad,
        (grad.sum(1) * 128)[None, :, None].expand(2, 32, 128),
        (grad.sum(0) * 128)[None, None, :].expand(2, 128, 64),
    )
    bias, x, y = [
        torch.full(t.shape, 128.0, device=device, requires_grad=True) for t in expected
    ]
    out = flag_gems.addbmm(bias, x, y)
    g = grad.to(device)
    for step in range(3):
        with torch_npu.npu.aclnn.flags(allow_hf32=True):
            torch.nn.functional.conv3d(volume, weight)
            if step == 0:
                result = flag_gems.addbmm_backward(g, x, y)
            else:
                result = torch.autograd.grad(
                    out, (bias, x, y), g, retain_graph=step == 1
                )
        for actual, reference in zip(result, expected):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
