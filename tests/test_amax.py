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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    DIMS_LIST = [1]
    FLOAT_DTYPES = [torch.float32]
    KEEPDIM_DIMS_SHAPE = [(True, DIMS_LIST[0], utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    KEEPDIM_DIMS_SHAPE = list(
        zip([True, False] * 2, DIMS_LIST, utils.REDUCTION_SHAPES + [(7, 4, 11, 1)])
    )


@pytest.mark.amax
@pytest.mark.parametrize("keepdim, dim, shape", KEEPDIM_DIMS_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_amax(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.amax(ref_inp, dim=dim, keepdim=keepdim)
    # Direct GEMS call: the dispatcher lifts an int dim to IntList, so normalise
    # it here to match amax's own contract.
    dims = dim if isinstance(dim, (list, tuple)) else [dim]
    res_out = flag_gems.amax(inp, dim=dims, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


FORWARD_NAN_CASES = [
    # Full reduction: small path (amax_kernel_1) and tiled path (> 8192).
    ((31, 47), None),
    ((130, 65), None),
    # 2-D row reduction: masked tail tile and unmasked fast tile.
    ((31, 47), (1,)),
    ((32, 64), (1,)),
]


def _nan_input(shape, dtype, negative):
    inp = torch.randn(shape, dtype=dtype)
    flat = inp.view(-1)
    flat[0] = 7.0
    if flat.numel() > 1:
        flat[-1] = 9.0
    if dtype == torch.float16:
        int_dtype, bits = torch.int16, (0xFE01 if negative else 0x7E01)
    elif dtype == torch.bfloat16:
        int_dtype, bits = torch.int16, (0xFFC1 if negative else 0x7FC1)
    else:
        assert dtype == torch.float32, dtype
        int_dtype, bits = torch.int32, (0xFFC00001 if negative else 0x7FC00001)
    width = 16 if int_dtype == torch.int16 else 32
    if bits >= 1 << (width - 1):
        bits -= 1 << width
    inp.view(int_dtype).view(-1)[1 if flat.numel() > 1 else 0] = bits
    return inp


@pytest.mark.amax
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="NaN-propagating amax is the kunlunxin override behavior; generic "
    "and other vendor kernels keep their existing NaN semantics",
)
@pytest.mark.parametrize("shape, dim", FORWARD_NAN_CASES)
@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_amax_forward_nan(shape, dim, negative, dtype):
    inp = _nan_input(shape, dtype, negative).to(flag_gems.device)
    # KLX eager amax ignores NaNs, so the reference must run on CPU.
    ref_out = torch.amax(inp.cpu(), dim=dim)
    out = flag_gems.amax(inp, dim=dim)
    utils.gems_assert_equal(out, ref_out, equal_nan=True)


# Compact cases cover scalar, aligned, tail and multi-axis reduction layouts.
AMAX_BACKWARD_CASES = [
    ((), None, False),
    ((31, 47), (1,), False),
    ((17, 33, 5), (0, 2), False),
    ((8, 9, 10), (1,), True),
    # Unmasked 2-D fast tile (M and N both divide the block sizes).
    ((32, 64), (1,), False),
    # Reduction larger than the fast-path tile limit: generic fallback.
    ((2, 2048), (1,), False),
    # Single-element reduction groups use the reduction-free N == 1 path.
    ((7, 1), (1,), False),
    ((7, 4, 1), (2,), True),
]


@pytest.mark.amax_backward
@pytest.mark.parametrize("shape, dim, keepdim", AMAX_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_amax_backward(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_shape = torch.amax(inp, dim=dim, keepdim=keepdim).shape
    grad = torch.randn(grad_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    expected = torch.autograd.grad(
        torch.amax(ref_inp, dim=dim, keepdim=keepdim),
        ref_inp,
        utils.to_reference(grad, False),
    )[0]
    output = flag_gems.amax(inp, dim=dim, keepdim=keepdim)
    result = flag_gems.amax_backward(grad, inp, output, dim=dim, keepdim=keepdim)
    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.amax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_amax_backward_ties(dtype):
    inp = torch.tensor(
        [[2.0, 2.0, 1.0], [3.0, 1.0, 3.0]],
        dtype=dtype,
        device=flag_gems.device,
    )
    grad = torch.tensor([2.0, -3.0], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    expected = torch.autograd.grad(
        torch.amax(ref_inp, dim=1), ref_inp, utils.to_reference(grad, False)
    )[0]
    output = flag_gems.amax(inp, dim=(1,))
    result = flag_gems.amax_backward(grad, inp, output, dim=(1,))
    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.amax_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend amax registration does not preserve the PyTorch autograd bridge",
)
def test_amax_backward_registered_dispatch():
    dtype = utils.FLOAT_DTYPES[0]
    inp = torch.randn(
        (31, 47), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn((31,), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    expected = torch.autograd.grad(
        torch.amax(ref_inp, dim=1), ref_inp, utils.to_reference(grad, False)
    )[0]

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["amax"])
        out = torch.amax(inp, dim=1)
        assert "AmaxFunction" in type(out.grad_fn).__name__
        result = torch.autograd.grad(out, inp, grad)[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.amax_backward
def test_amax_backward_noncontiguous_and_nan():
    dtype = utils.FLOAT_DTYPES[0]
    inp = torch.randn((13, 17, 19), dtype=dtype, device=flag_gems.device).transpose(
        0, 2
    )
    inp[0, 0, 0] = float("nan")
    grad = torch.randn((19, 17), dtype=dtype, device=flag_gems.device)
    # KLX eager ignores NaNs during amax. CPU PyTorch propagates them in the
    # reduction and its gradient; compare the device forward and backward.
    cpu_ref = flag_gems.vendor_name == "kunlunxin"
    ref_inp = inp.detach().cpu() if cpu_ref else utils.to_reference(inp.detach())
    ref_inp.requires_grad_()
    ref_grad = grad.cpu() if cpu_ref else utils.to_reference(grad)
    ref_output = torch.amax(ref_inp, dim=2)
    expected = torch.autograd.grad(ref_output, ref_inp, ref_grad)[0]
    output = flag_gems.amax(inp, dim=(2,))
    if cpu_ref:
        utils.gems_assert_close(output, ref_output, dtype, equal_nan=True)
    result = flag_gems.amax_backward(grad, inp, output, dim=(2,))
    utils.gems_assert_close(result, expected, dtype, equal_nan=True)


@pytest.mark.amax_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_amax_backward_single_kernel():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU torch.profiler does not populate device_time_total, "
            "so kernel launch counts cannot be observed on this backend"
        )
    if flag_gems.vendor_name == "kunlunxin":
        pytest.skip(
            "torch.profiler on kunlunxin emits no XPU device-kernel events "
            "(0 events for a known Triton launch), so kernel launch counts "
            "cannot be observed on this backend"
        )
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn((64, 512), dtype=torch.float16, device=flag_gems.device)
    grad = torch.randn((64,), dtype=torch.float16, device=flag_gems.device)
    output = flag_gems.amax(inp, dim=(1,))
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        flag_gems.amax_backward(grad, inp, output, dim=(1,))
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [(name, count) for name, count in launches if "amax" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.amax_backward
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
def test_amax_backward_contiguous_permutation():
    x = torch.arange(6.0, device=flag_gems.device).reshape(2, 3).t().requires_grad_()
    ref = utils.to_reference(x.detach()).requires_grad_()
    got = flag_gems.amax(x, dim=0)
    expected = torch.amax(ref, dim=0)
    dx = torch.autograd.grad(got, x, torch.ones_like(got))[0]
    dx_ref = torch.autograd.grad(expected, ref, torch.ones_like(expected))[0]
    utils.gems_assert_equal(dx, dx_ref)


@pytest.mark.amax
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 8, 4096), 1),  # non-inner, several K tiles
        ((4, 4096, 8), 1),  # non-inner, several N tiles
        ((4096, 4096), 0),  # non-inner, several N and K tiles
        ((4096, 8), 1),  # inner, one tile per row, many rows
        ((3, 40000), 1),  # inner, several N tiles
    ],
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_amax_dim_multi_tile(shape, dim, keepdim):
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.amax(ref_inp, dim=dim, keepdim=keepdim)
    res_out = flag_gems.amax(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.amax
@pytest.mark.parametrize("dim", [0, -1])
def test_amax_scalar_dim(dim):
    inp = torch.tensor(-2.5, device=flag_gems.device)
    utils.gems_assert_equal(
        flag_gems.amax(inp, dim=dim), torch.amax(utils.to_reference(inp), dim=dim)
    )
