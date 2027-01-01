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
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

MAXPOOL1D_CONFIGS = [
    # (shape, kernel_size, stride, padding, dilation, ceil_mode)
    ((4, 3, 32), 3, 2, 1, 1, False),
    ((8, 16, 28), 5, 2, 1, 1, False),
    ((1, 1, 7), 2, 1, 0, 1, False),
    ((1, 64, 56), 3, 2, 1, 1, False),
    ((2, 8, 16), 2, 2, 0, 1, False),
    ((2, 8, 20), 2, 2, 1, 1, False),
    ((4, 3, 32), 3, 2, 1, 2, False),
    ((4, 3, 33), 3, 2, 0, 1, True),
    ((3, 5, 100), 4, 4, 0, 1, False),
]

MAXPOOL1D_EXTENDED_CONFIGS = [
    # Split fast-path patterns (k=3/s=1 and k=2,3,4,5,7), minimal widths, odd nc / tail
    ((1, 1, 1), 3, 1, 1, 1, False),
    ((1, 1, 2), 2, 2, 0, 1, False),
    ((1, 1, 2), 3, 2, 1, 1, False),
    ((1, 1, 2), 5, 2, 2, 1, False),
    ((1, 1, 2), 7, 2, 3, 1, False),
    ((1, 1, 4), 4, 4, 0, 1, False),
    ((1, 1, 4), 7, 2, 3, 1, False),
    ((4, 3, 224), 3, 2, 1, 1, False),
    ((17, 13, 30), 3, 2, 1, 1, False),
    ((17, 13, 30), 5, 2, 2, 1, False),
    ((17, 13, 30), 7, 2, 3, 1, False),
    ((17, 13, 28), 4, 4, 0, 1, False),
    ((32, 128, 64), 3, 2, 1, 1, False),
    # Row-pack odd widths, ceil_mode, stride=1, odd stride
    ((17, 13, 137), 3, 2, 1, 1, False),
    ((16, 32, 64), 3, 2, 1, 1, True),
    ((8, 16, 128), 3, 1, 1, 1, False),
    ((8, 16, 95), 5, 3, 1, 1, False),
    # Long sequences (split s=2 pow2 & non-multiple tail + ceil_mode + general odd)
    ((4, 8, 1024), 3, 2, 1, 1, True),
    ((17, 13, 1024), 3, 2, 1, 1, True),
    ((2, 4, 8192), 3, 2, 1, 1, False),
    ((2, 4, 8192), 3, 2, 1, 1, True),
    ((2, 3, 10000), 3, 2, 1, 1, False),
    ((2, 3, 10000), 3, 2, 1, 1, True),
    ((2, 3, 10000), 2, 2, 0, 1, False),
    ((1, 1, 8193), 3, 2, 1, 1, False),
    ((1, 2, 9000), 5, 2, 2, 1, False),
]


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL1D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d(shape, kernel_size, stride, padding, dilation, ceil_mode, dtype):
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU and dilation != 1:
        pytest.skip("Ascend native max_pool1d reference only supports dilation=1")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    expected = (inp.device, inp.dtype, ref_out.shape)
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    assert isinstance(res_out, torch.Tensor)
    assert (res_out.device, res_out.dtype, res_out.shape) == expected
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL1D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_default_stride(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    """Test max_pool1d with default stride (stride=[] means stride=kernel_size)."""
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU and dilation != 1:
        pytest.skip("Ascend native max_pool1d reference only supports dilation=1")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    expected = (inp.device, inp.dtype, ref_out.shape)
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    assert isinstance(res_out, torch.Tensor)
    assert (res_out.device, res_out.dtype, res_out.shape) == expected
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL1D_EXTENDED_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_extended_shapes(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )
    assert (res_out.device, res_out.dtype, res_out.shape) == (
        inp.device,
        inp.dtype,
        ref_out.shape,
    )
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    [
        ((1, 1, 129), 3, 2, 1, 2, False),
        ((4, 8, 64), 3, 1, 1, 2, False),
        ((4, 8, 65), 3, 2, 1, 2, True),
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_dilation_cpu_ref(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    """Test dilated max_pool1d against CPU reference so Ascend CI does not skip it."""
    inp_cpu = torch.randn(shape, dtype=dtype)
    ref_out = torch.ops.aten.max_pool1d(
        inp_cpu,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )
    res_out = flag_gems.max_pool1d(
        inp_cpu.to(flag_gems.device),
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize("layout", ["unbatched_2d", "transposed", "strided_slice"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_layouts_and_empty_batch(layout, dtype):
    if layout == "unbatched_2d":
        inp = torch.randn((32, 137), dtype=dtype, device=flag_gems.device)
    elif layout == "transposed":
        inp = torch.randn((4, 64, 16), dtype=dtype, device=flag_gems.device).transpose(
            1, 2
        )
    else:
        inp = torch.randn((4, 16, 128), dtype=dtype, device=flag_gems.device)[..., ::2]

    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.max_pool1d(
        ref_inp, kernel_size=[3], stride=[2], padding=[1]
    )
    res_out = flag_gems.max_pool1d(inp, kernel_size=[3], stride=[2], padding=[1])
    assert (res_out.device, res_out.dtype, res_out.shape) == (
        inp.device,
        inp.dtype,
        ref_out.shape,
    )
    utils.gems_assert_equal(res_out, ref_out)

    empty_inp = torch.empty((0, 3, 16), dtype=dtype, device=flag_gems.device)
    empty_ref = torch.ops.aten.max_pool1d(
        utils.to_reference(empty_inp), kernel_size=[3], stride=[2], padding=[1]
    )
    empty_res = flag_gems.max_pool1d(
        empty_inp, kernel_size=[3], stride=[2], padding=[1]
    )
    assert empty_res.shape == empty_ref.shape
    assert empty_res.dtype == dtype


@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Extreme span, NaN/-inf bit-exactness, and fp64 fallback coverage for Ascend",
)
@pytest.mark.max_pool1d
def test_max_pool1d_extreme_span_and_fp64():
    inp = torch.randn((1, 1, 4500), dtype=torch.float32, device=flag_gems.device)
    ref_out = torch.ops.aten.max_pool1d(
        utils.to_reference(inp),
        kernel_size=[4500],
        stride=[1],
        padding=[0],
        dilation=[1],
        ceil_mode=False,
    )
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[4500],
        stride=[1],
        padding=[0],
        dilation=[1],
        ceil_mode=False,
    )
    utils.gems_assert_equal(res_out, ref_out)

    if utils.fp64_is_supported:
        inp64 = torch.randn((2, 3, 32), dtype=torch.float64)
        inp64[0, 0, 5] = float("nan")
        inp64[1, 2, :] = float("-inf")
        ref64 = torch.ops.aten.max_pool1d(
            inp64, kernel_size=[3], stride=[2], padding=[1], dilation=[1]
        )
        res64 = flag_gems.max_pool1d(
            inp64.to(flag_gems.device),
            kernel_size=[3],
            stride=[2],
            padding=[1],
            dilation=[1],
        )
        utils.gems_assert_equal(res64, ref64, equal_nan=True)


@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Exact NaN / all -inf propagation across split and general paths is verified on Ascend",
)
@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "kernel_size, stride, padding",
    [(3, 1, 1), (2, 2, 0), (3, 2, 1), (4, 4, 0), (5, 2, 2), (7, 2, 3)],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_noncontiguous_special_values(kernel_size, stride, padding, dtype):
    base = torch.full((2, 64, 16), float("-inf"), dtype=dtype, device=flag_gems.device)
    base[0, 10, :] = float("nan")
    base[1, 5, 3] = 2.5
    base[1, 6, 3] = float("nan")
    base[1, 7, 3] = -1.0
    base[1, :, 6] = torch.tensor([-0.0, 0.0] * 32, dtype=dtype, device=flag_gems.device)
    inp = base.transpose(1, 2)  # shape (2, 16, 64), non-contiguous
    ref_out = torch.ops.aten.max_pool1d(
        inp.cpu(),
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
    )
    result = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
    )
    utils.gems_assert_equal(result, ref_out, equal_nan=True)


@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="ATen padding bound and output-size validation coverage for Ascend",
)
@pytest.mark.max_pool1d
def test_max_pool1d_validation():
    inp = torch.randn((1, 1, 16), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises((ValueError, RuntimeError), match="padding"):
        flag_gems.max_pool1d(inp, kernel_size=[3], stride=[1], padding=[2])
    with pytest.raises((ValueError, RuntimeError), match="padding"):
        flag_gems.max_pool1d(
            inp, kernel_size=[3], stride=[1], padding=[2], dilation=[2]
        )
    with pytest.raises((ValueError, RuntimeError), match="padding"):
        flag_gems.max_pool1d(inp, kernel_size=[3], stride=[1], padding=[-1])

    tiny = torch.randn((1, 1, 2), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="output size"):
        flag_gems.max_pool1d(tiny, kernel_size=[5], stride=[1], padding=[0])

    for bad_shape in ((2, 0, 16), (2, 3, 0), (0, 16)):
        bad = torch.empty(bad_shape, dtype=torch.float32, device=flag_gems.device)
        with pytest.raises(RuntimeError):
            flag_gems.max_pool1d(bad, kernel_size=[3], stride=[2], padding=[1])


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.max_pool1d
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_max_pool1d_direct_autograd(dtype):
    """Direct flag_gems.max_pool1d must preserve autograd graph and gradients."""
    # Exact single-window case
    x0 = torch.tensor(
        [[[1.0, 3.0]]], dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    y0 = flag_gems.max_pool1d(x0, [2])
    assert y0.requires_grad and y0.grad_fn is not None
    y0.sum().backward()
    utils.gems_assert_close(
        x0.grad,
        torch.tensor([[[0.0, 1.0]]], dtype=dtype),
        dtype,
    )

    # Overlapping windows, dilation, ceil_mode, and unbatched 2D input
    cases = [
        ((2, 4, 17), [3], [1], [1], [1], False),
        ((2, 3, 16), [3], [2], [1], [1], True),
        ((2, 3, 15), [3], [2], [1], [2], False),
        ((4, 19), [4], [2], [1], [1], False),
    ]
    for shape, ks, st, pad, dil, cm in cases:
        base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        x = base.clone().requires_grad_(True)
        ref_x = base.detach().cpu().to(torch.float32).requires_grad_(True)

        y = flag_gems.max_pool1d(x, ks, st, pad, dil, cm)
        ref_y = torch.nn.functional.max_pool1d(
            ref_x, ks[0], st[0], pad[0], dil[0], ceil_mode=cm
        )
        grad_out = torch.randn_like(y)
        y.backward(grad_out)
        ref_y.backward(grad_out.detach().cpu().to(torch.float32))

        utils.gems_assert_close(y.detach(), ref_y.detach(), dtype)
        utils.gems_assert_close(x.grad, ref_x.grad, dtype)

    # Double backward (create_graph=True) on float32
    if dtype == torch.float32:
        x2 = torch.tensor(
            [[[1.0, 5.0, 2.0, 3.0]]],
            dtype=torch.float32,
            device=flag_gems.device,
            requires_grad=True,
        )
        ref_x2 = x2.detach().cpu().requires_grad_(True)
        go = torch.tensor(
            [[[10.0, 20.0, 30.0, 40.0]]],
            dtype=torch.float32,
            device=flag_gems.device,
            requires_grad=True,
        )
        ref_go = go.detach().cpu().requires_grad_(True)

        y2 = flag_gems.max_pool1d(x2, [3], [1], [1])
        ref_y2 = torch.nn.functional.max_pool1d(ref_x2, 3, 1, 1)
        g1 = torch.autograd.grad(y2, x2, grad_outputs=go, create_graph=True)[0]
        ref_g1 = torch.autograd.grad(
            ref_y2, ref_x2, grad_outputs=ref_go, create_graph=True
        )[0]
        utils.gems_assert_close(g1.detach(), ref_g1.detach(), torch.float32)

        gg = torch.autograd.grad(g1.sum(), go)[0]
        ref_gg = torch.autograd.grad(ref_g1.sum(), ref_go)[0]
        utils.gems_assert_close(gg, ref_gg, torch.float32)
