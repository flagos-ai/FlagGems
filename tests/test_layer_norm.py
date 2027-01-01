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

import gzip
import math
import os

import pytest
import torch
import torch.nn.functional as F

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    LAYER_NORM_SHAPES = [(1, 40999)]
    LAYER_NORM_MEDIUM_SHAPES = []
    LAYER_NORM_FORWARD_BACKWARD_CASES = [
        ((2, 3, 512), (512,)),
    ]
    LAYER_NORM_BACKWARD_LARGE_M_SHAPES = [
        pytest.param(
            (64, 16, 64, 16),
            (16,),
            id="m65536-n16",
        ),
    ]
    LAYER_NORM_BACKWARD_STRUCTURE_SHAPES = []
    LAYER_NORM_BACKWARD_OUTPUT_MASKS = [
        pytest.param((True, True, False), id="dx-dw"),
    ]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    LAYER_NORM_SHAPES = [(200, 36), (4096, 100), (1, 40999), (100, 40499), (4096, 256)]
    LAYER_NORM_MEDIUM_SHAPES = [
        (256, 512),
        (4096, 256),
        (4096, 512),
        (2048, 1024),
        (1024, 2048),
    ]
    LAYER_NORM_FORWARD_BACKWARD_CASES = [
        ((32, 256, 512), (512,)),
    ]
    LAYER_NORM_BACKWARD_LARGE_M_SHAPES = [
        pytest.param(
            (64, 16, 64, 16),
            (16,),
            id="m65536-n16",
        ),
        pytest.param(
            (128, 16, 16, 32),
            (32,),
            id="m32768-n32",
        ),
        pytest.param(
            (32768, 128),
            (128,),
            id="m32768-n128",
        ),
        pytest.param(
            (32768, 256),
            (256,),
            id="m32768-n256",
        ),
        pytest.param(
            (32768, 257),
            (257,),
            id="m32768-n257-tail",
        ),
    ]
    LAYER_NORM_BACKWARD_STRUCTURE_SHAPES = [
        pytest.param(
            (128, 256, 4, 8),
            (4, 8),
            id="m32768-n32-multiaxis",
        ),
        pytest.param(
            (32, 16, 32, 64),
            (32, 64),
            id="fallback-m512-n2048-multiaxis",
        ),
    ]
    LAYER_NORM_BACKWARD_OUTPUT_MASKS = [
        pytest.param((True, True, False), id="dx-dw"),
        pytest.param((True, False, True), id="dx-db"),
        pytest.param((True, False, False), id="dx-only"),
        pytest.param((False, True, True), id="affine-only"),
    ]

LAYER_NORM_FORWARD_SHAPES = LAYER_NORM_SHAPES + LAYER_NORM_MEDIUM_SHAPES
LAYER_NORM_BACKWARD_CASES = [(shape, shape[1:]) for shape in LAYER_NORM_SHAPES]


@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX dispatch")
@pytest.mark.native_layer_norm
@pytest.mark.parametrize(
    "shape, dtype, affine, specialized",
    [
        ((4, 1280), torch.float16, True, True),
        ((31, 1280), torch.float16, True, True),
        ((5, 1500, 1280), torch.float16, True, True),
        ((13, 768), torch.float16, True, False),
        ((4, 1280), torch.float32, True, False),
        ((4, 1280), torch.float16, False, False),
    ],
)
def test_metax_native_layer_norm_dispatch(shape, dtype, affine, specialized, caplog):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if shape[0] == 31:
        x = x.T.contiguous().T
    norm = shape[-1:]
    weight = torch.randn(norm, dtype=dtype, device=x.device) if affine else None
    bias = torch.randn_like(weight) if affine else None
    expected = torch.ops.aten.native_layer_norm.default(
        utils.to_reference(x, True),
        norm,
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        1e-5,
    )
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_layer_norm)
    ):
        result = flag_gems.native_layer_norm(x, norm, weight, bias, 1e-5)
    used_fixed = "GEMS_METAX NATIVE_LAYER_NORM C550 FP16 1280" in caplog.text
    on_c550 = "C550" in torch.cuda.get_device_name(x.device)
    assert used_fixed == (specialized and on_c550)
    for actual, reference, target_dtype in zip(
        result, expected, (dtype, torch.float32, torch.float32)
    ):
        assert actual.dtype == target_dtype
        assert actual.shape == reference.shape
        utils.gems_assert_close(actual, reference, target_dtype)


@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX dispatch")
@pytest.mark.native_layer_norm
@pytest.mark.parametrize("operand", ["input", "weight", "bias"])
def test_metax_native_layer_norm_neg_view(operand):
    if "C550" not in torch.cuda.get_device_name():
        pytest.skip("C550 FP16 specialization")

    def to_device(tensor, name):
        if operand == name:
            view = (-tensor).to(flag_gems.device)._neg_view()
            assert view.is_contiguous() and view.is_neg()
            return view
        return tensor.to(flag_gems.device)

    width = 1280
    x = (torch.arange(3 * width).reshape(3, width) % 31 - 9).half() / 8
    weight = (torch.arange(width) % 17 + 1).half() / 16
    bias = (torch.arange(width) % 13 - 3).half() / 8
    ref = torch.ops.aten.native_layer_norm(
        x.float(), (width,), weight.float(), bias.float(), 1e-5
    )
    result = flag_gems.native_layer_norm(
        to_device(x, "input"),
        (width,),
        to_device(weight, "weight"),
        to_device(bias, "bias"),
        1e-5,
    )
    for actual, expected, dtype in zip(
        result, ref, (torch.float16, torch.float32, torch.float32)
    ):
        assert actual.shape == expected.shape and actual.dtype == dtype
        utils.gems_assert_close(actual.cpu(), expected, dtype)


@pytest.mark.native_layer_norm
# Cover one-, two-, and three-dimensional normalized suffixes of equal size.
@pytest.mark.parametrize(
    "shape, normalized_shape",
    [
        ((4, 64), (64,)),
        ((4, 8, 8), (8, 8)),
        ((4, 4, 4, 4), (4, 4, 4)),
        pytest.param(
            (16, 8, 768),
            (8, 768),
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "hygon", reason="Hygon persistent row kernel"
            ),
        ),
        pytest.param(
            (4, 40999),
            (40999,),
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "thead",
                reason="Check FP32 statistics on the PPU wide-reduction path",
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_layer_norm(shape, normalized_shape, dtype, affine, caplog):
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None
    eps = 1e-5

    ref_result = torch.ops.aten.native_layer_norm.default(
        utils.to_reference(inp, True),
        normalized_shape,
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        eps,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_layer_norm)
    ):
        result = flag_gems.native_layer_norm(inp, normalized_shape, weight, bias, eps)

    assert (
        f"{utils.gems_log_prefix(flag_gems.native_layer_norm)} NATIVE_LAYER_NORM"
        in caplog.text
    )
    assert len(result) == len(ref_result) == 3
    stats_dtype = (
        torch.float32
        if flag_gems.vendor_name in ("hygon", "metax", "mthreads", "nvidia", "thead")
        else dtype
    )
    for index, (actual, expected, expected_dtype) in enumerate(
        zip(result, ref_result, (dtype, stats_dtype, stats_dtype))
    ):
        if flag_gems.vendor_name in ("metax", "nvidia", "thead") and index > 0:
            assert actual.dtype == torch.float32
        utils.gems_assert_close(actual, expected, expected_dtype)


@pytest.mark.native_layer_norm
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((2, 4096), torch.float32),
        ((2, 65537), torch.float32),
        ((2, 524289), torch.float32),
        ((4096, 1024), torch.bfloat16),
    ],
)
def test_native_layer_norm_mthreads_outlier_mean(shape, dtype):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("MThreads forward paths only")

    inp = torch.full(shape, 3, dtype=dtype, device=flag_gems.device)
    inp[:, 0] = 1e8
    normalized_shape = shape[1:]

    _, ref_mean, _ = torch.ops.aten.native_layer_norm.default(
        utils.to_reference(inp, True), normalized_shape, None, None, 1e-5
    )
    _, mean, _ = flag_gems.native_layer_norm(inp, normalized_shape)
    utils.gems_assert_close(mean, ref_mean, torch.float32)


@pytest.mark.layer_norm_backward
def test_layer_norm_backward_mthreads_vendor_dispatch():
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("MThreads vendor dispatch only")

    assert flag_gems.layer_norm_backward.__module__.endswith("_mthreads.ops.layernorm")


@pytest.mark.layer_norm
@pytest.mark.parametrize("shape", LAYER_NORM_FORWARD_SHAPES)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_layer_norm(shape, dtype, wb_none):
    torch.manual_seed(0)
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if wb_none:
        res_weight = None
        res_bias = None
    else:
        res_weight = torch.randn(shape[1:], dtype=dtype, device=flag_gems.device)
        res_bias = torch.randn(shape[1:], dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_bias = utils.to_reference(res_bias, True)

    ref_out = torch.layer_norm(
        ref_inp,
        shape[1:],
        weight=ref_weight,
        bias=ref_bias,
        eps=eps,
    )
    res_out, _, _ = flag_gems.layer_norm(
        res_inp,
        shape[1:],
        weight=res_weight,
        bias=res_bias,
        eps=eps,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.layer_norm
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(17, 37), (4, 8, 512)])
def test_layer_norm_fp32_affine(shape, dtype):
    torch.manual_seed(0)
    # Slicing also covers the layout conversion before the fused reduction.
    inp = torch.randn(
        (*shape[:-1], shape[-1] * 2), device=flag_gems.device, dtype=dtype
    )
    inp = inp[..., ::2]
    weight = torch.randn(shape[-1], device=flag_gems.device, dtype=torch.float32)
    bias = torch.randn_like(weight)
    ref = torch.nn.functional.layer_norm(
        utils.to_reference(inp, True),
        (shape[-1],),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        1e-6,
    )
    result, _, _ = flag_gems.layer_norm(inp, (shape[-1],), weight, bias, 1e-6)
    utils.gems_assert_close(result, ref, dtype)


@pytest.mark.layer_norm
@pytest.mark.parametrize("shape", LAYER_NORM_MEDIUM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_native_layer_norm_statistics(shape, dtype):
    torch.manual_seed(0)
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    normalized_shape = shape[1:]
    res_weight = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
    res_bias = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_bias = utils.to_reference(res_bias, True)
    ref_out, ref_mean, ref_rstd = torch.ops.aten.native_layer_norm(
        ref_inp,
        normalized_shape,
        ref_weight,
        ref_bias,
        1e-5,
    )
    res_out, res_mean, res_rstd = flag_gems.native_layer_norm(
        res_inp,
        normalized_shape,
        res_weight,
        res_bias,
        1e-5,
    )

    reduce_dim = math.prod(normalized_shape)
    stats_dtype = (
        torch.float32
        if flag_gems.vendor_name in ("hygon", "metax", "mthreads", "nvidia", "thead")
        else dtype
    )
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_mean, ref_mean, stats_dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(res_rstd, ref_rstd, stats_dtype, reduce_dim=reduce_dim)


@pytest.mark.layer_norm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layer_norm_statistics_dtype_matches_aten(dtype):
    if flag_gems.vendor_name not in ("metax", "mthreads", "nvidia"):
        pytest.skip("backend follows its own statistics dtype contract")
    inp = torch.randn((64, 32), dtype=dtype, device=flag_gems.device)
    _, mean, rstd = flag_gems.layer_norm(inp, (32,), None, None, 1e-5)
    _, ref_mean, ref_rstd = torch.ops.aten.native_layer_norm(
        inp, (32,), None, None, 1e-5
    )
    assert mean.dtype == ref_mean.dtype == torch.float32
    assert rstd.dtype == ref_rstd.dtype == torch.float32


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize("shape,normalized_shape", LAYER_NORM_BACKWARD_CASES)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_layer_norm_backward(monkeypatch, shape, normalized_shape, dtype, wb_none):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    if flag_gems.vendor_name == "mthreads":
        # Compatible with older versions of LLVM
        monkeypatch.setenv("DISABLE_LLVM_OPT", "1")

    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_inp)
    M = res_inp.numel() // math.prod(normalized_shape)
    if wb_none:
        res_weight = None
        res_bias = None
        output_mask = [True, False, False]
    else:
        res_weight = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
        res_bias = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
        output_mask = [True, True, True]

    _, res_mean, res_rstd = torch.ops.aten.native_layer_norm(
        res_inp,
        normalized_shape,
        res_weight,
        res_bias,
        1e-5,
    )

    ref_inp = utils.to_reference(res_inp, True)
    ref_grad = utils.to_reference(res_grad, True)
    ref_mean = utils.to_reference(res_mean, True)
    ref_rstd = utils.to_reference(res_rstd, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_bias = utils.to_reference(res_bias, True)

    (
        ref_in_grad,
        ref_weight_grad,
        ref_bias_grad,
    ) = torch.ops.aten.native_layer_norm_backward(
        ref_grad,
        ref_inp,
        normalized_shape,
        ref_mean,
        ref_rstd,
        ref_weight,
        ref_bias,
        output_mask,
    )
    (
        res_in_grad,
        res_weight_grad,
        res_bias_grad,
    ) = flag_gems.layer_norm_backward(
        res_grad,
        res_inp,
        normalized_shape,
        res_mean,
        res_rstd,
        res_weight,
        res_bias,
        output_mask,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
    if not wb_none:
        utils.gems_assert_close(res_weight_grad, ref_weight_grad, dtype, reduce_dim=M)
        utils.gems_assert_close(res_bias_grad, ref_bias_grad, dtype, reduce_dim=M)


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize(
    "shape,normalized_shape",
    LAYER_NORM_BACKWARD_LARGE_M_SHAPES + LAYER_NORM_BACKWARD_STRUCTURE_SHAPES,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_layer_norm_backward_large_m(monkeypatch, shape, normalized_shape, dtype):
    _test_layer_norm_backward_case(
        monkeypatch,
        shape,
        normalized_shape,
        (True, True, True),
        dtype,
    )


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize("output_mask", LAYER_NORM_BACKWARD_OUTPUT_MASKS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_layer_norm_backward_output_mask(monkeypatch, output_mask, dtype):
    _test_layer_norm_backward_case(
        monkeypatch,
        (128, 16, 16, 32),
        (32,),
        output_mask,
        dtype,
    )


def _test_layer_norm_backward_case(
    monkeypatch, shape, normalized_shape, output_mask, dtype
):
    if flag_gems.vendor_name == "mthreads":
        # Compatible with older versions of LLVM
        monkeypatch.setenv("DISABLE_LLVM_OPT", "1")

    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_inp)
    # output_mask controls returned gradients; dX still uses the forward weight.
    res_weight = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
    res_bias = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
    _, res_mean, res_rstd = torch.ops.aten.native_layer_norm(
        res_inp,
        normalized_shape,
        res_weight,
        res_bias,
        1e-5,
    )

    # On Enflame the native max used to format a comparison mismatch can
    # abort. Compute the independent backward reference on CPU from the same
    # actual (rounded) inputs and saved stats; keep the device op unchanged.
    independent_ref = flag_gems.vendor_name == "enflame"

    def reference(t):
        return t.cpu().double() if independent_ref else utils.to_reference(t, True)

    ref_inp = reference(res_inp)
    ref_grad = reference(res_grad)
    ref_mean = reference(res_mean)
    ref_rstd = reference(res_rstd)
    ref_weight = reference(res_weight)
    ref_bias = reference(res_bias)
    (
        ref_in_grad,
        ref_weight_grad,
        ref_bias_grad,
    ) = torch.ops.aten.native_layer_norm_backward(
        ref_grad,
        ref_inp,
        normalized_shape,
        ref_mean,
        ref_rstd,
        ref_weight,
        ref_bias,
        output_mask,
    )
    (
        res_in_grad,
        res_weight_grad,
        res_bias_grad,
    ) = flag_gems.layer_norm_backward(
        res_grad,
        res_inp,
        normalized_shape,
        res_mean,
        res_rstd,
        res_weight,
        res_bias,
        output_mask,
    )

    M = res_inp.numel() // math.prod(normalized_shape)

    def comparison(t):
        return t.cpu() if independent_ref else t

    if output_mask[0]:
        utils.gems_assert_close(comparison(res_in_grad), ref_in_grad, dtype)
    else:
        assert res_in_grad is ref_in_grad is None
    if output_mask[1]:
        utils.gems_assert_close(
            comparison(res_weight_grad), ref_weight_grad, dtype, reduce_dim=M
        )
    else:
        assert res_weight_grad is ref_weight_grad is None
    if output_mask[2]:
        utils.gems_assert_close(
            comparison(res_bias_grad), ref_bias_grad, dtype, reduce_dim=M
        )
    else:
        assert res_bias_grad is ref_bias_grad is None


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize("shape,normalized_shape", LAYER_NORM_FORWARD_BACKWARD_CASES)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_layer_norm_backward_from_forward(shape, normalized_shape, dtype, wb_none):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_inp)
    if wb_none:
        res_weight = None
        res_bias = None
    else:
        res_weight = torch.randn(
            normalized_shape,
            dtype=dtype,
            device=flag_gems.device,
        )
        res_bias = torch.randn(
            normalized_shape,
            dtype=dtype,
            device=flag_gems.device,
        )

    # Direct backward tests use an upcast reference with shared forward statistics.
    # Keep this forward/backward reference in the input dtype so existing
    # forward rounding is not attributed to the backward implementation.
    ref_inp = utils.to_reference(res_inp.detach().clone()).requires_grad_()
    ref_grad = utils.to_reference(res_grad)
    ref_weight = (
        utils.to_reference(res_weight.detach().clone()).requires_grad_()
        if res_weight is not None
        else None
    )
    ref_bias = (
        utils.to_reference(res_bias.detach().clone()).requires_grad_()
        if res_bias is not None
        else None
    )

    ref_out = torch.layer_norm(
        ref_inp,
        normalized_shape,
        weight=ref_weight,
        bias=ref_bias,
    )

    res_out, res_mean, res_rstd = flag_gems.native_layer_norm(
        res_inp, normalized_shape, res_weight, res_bias
    )
    # Explicitly compose the public APIs; this does not test dispatcher autograd.
    res_in_grad, res_weight_grad, res_bias_grad = flag_gems.layer_norm_backward(
        res_grad,
        res_inp,
        normalized_shape,
        res_mean,
        res_rstd,
        res_weight,
        res_bias,
        (True, not wb_none, not wb_none),
    )

    N = math.prod(normalized_shape)
    M = res_inp.numel() // N
    utils.gems_assert_close(res_out, ref_out, dtype)

    if flag_gems.vendor_name in ("enflame", "nvidia") or (
        flag_gems.vendor_name == "mthreads"
        and cfg.TO_CPU
        and not wb_none
        and dtype in (torch.float16, torch.bfloat16)
    ):
        # The low-precision CPU affine reductions can be inaccurate over many
        # rows. Reuse the saved forward statistics and upcast the backward reference.
        ref_in_grad, ref_weight_grad, ref_bias_grad = (
            torch.ops.aten.native_layer_norm_backward(
                utils.to_reference(res_grad, True),
                utils.to_reference(res_inp, True),
                normalized_shape,
                utils.to_reference(res_mean, True),
                utils.to_reference(res_rstd, True),
                utils.to_reference(res_weight, True),
                utils.to_reference(res_bias, True),
                [True, not wb_none, not wb_none],
            )
        )
    else:
        ref_out.backward(ref_grad)
        ref_in_grad = ref_inp.grad
        ref_weight_grad = ref_weight.grad if ref_weight is not None else None
        ref_bias_grad = ref_bias.grad if ref_bias is not None else None

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=N)
    if not wb_none:
        utils.gems_assert_close(res_weight_grad, ref_weight_grad, dtype, reduce_dim=M)
        utils.gems_assert_close(res_bias_grad, ref_bias_grad, dtype, reduce_dim=M)
    else:
        assert res_weight_grad is res_bias_grad is None


# Keep accuracy coverage independent of benchmark configuration.
LAYERNORM_CASES = [
    ((200, 36), (36,), 1e-05),
    ((4096, 100), (100,), 1e-05),
    ((1, 40999), (40999,), 1e-05),
    ((100, 40499), (40499,), 1e-05),
    ((4096, 256), (256,), 1e-05),
    ((256, 512), (512,), 1e-05),
    ((4096, 512), (512,), 1e-05),
    ((2048, 1024), (1024,), 1e-05),
    ((1024, 2048), (2048,), 1e-05),
    ((4, 64), (64,), 1e-05),
    ((4, 8, 8), (8, 8), 1e-05),
    ((4, 4, 4, 4), (4, 4, 4), 1e-05),
    ((16, 16, 64), (16, 64), 1e-05),
    ((16, 16, 1024), (16, 1024), 1e-05),
    ((1, 8, 4, 4), (8, 4, 4), 1e-05),
    ((1, 2), (2,), 1e-05),
    ((200, 40999), (40999,), 1e-05),
    ((2, 32), (32,), 1e-05),
    ((65536, 1, 1152), (1152,), 1e-06),
]
# Exercise the existing streaming path for normalized sizes above one tile.
LARGE_LAYERNORM_CASES = (
    ((16, 16, 4098), (16, 4098)),
    ((16, 8, 128, 128), (8, 128, 128)),
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape,norm",
    [
        ((0, 1152), (1152,)),
        ((1, 1), (1,)),
        ((7, 113), (113,)),
        ((3, 5, 7), (5, 7)),
        ((33, 1152), (1152,)),
        ((2, 16384), (16384,)),
        ((1, 65536), (65536,)),
    ],
)
@pytest.mark.parametrize("affine", ["none", "weight", "bias", "both"])
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_contract(dtype, shape, norm, affine):
    torch.manual_seed(42)
    tensor = torch.randn(shape, dtype=dtype, device="cuda")
    weight = (
        torch.randn(norm, dtype=dtype, device="cuda")
        if affine in ("weight", "both")
        else None
    )
    bias = (
        torch.randn(norm, dtype=dtype, device="cuda")
        if affine in ("bias", "both")
        else None
    )
    expected = F.layer_norm(tensor, norm, weight, bias, 1e-6)
    actual, mean, rstd = flag_gems.layer_norm(tensor, norm, weight, bias, 1e-6)
    tolerance = (
        1e-6 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 1e-3)
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert actual.shape == tensor.shape and actual.dtype == tensor.dtype
    _, expected_mean, expected_rstd = torch.ops.aten.native_layer_norm(
        tensor, norm, weight, bias, 1e-6
    )
    assert mean.shape == rstd.shape == (tensor.numel() // math.prod(norm),)
    assert mean.dtype == rstd.dtype == expected_mean.dtype
    for stats, expected_stats in ((mean, expected_mean), (rstd, expected_rstd)):
        torch.testing.assert_close(
            stats,
            expected_stats.reshape(-1).to(stats.dtype),
            atol=tolerance,
            rtol=tolerance,
        )


@pytest.mark.parametrize("layout", ["transpose", "slice", "expand"])
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_strides(layout):
    torch.manual_seed(13)
    if layout == "transpose":
        tensor = torch.randn(5, 11, 7, device="cuda").transpose(0, 1)
    elif layout == "slice":
        tensor = torch.randn(11, 5, 14, device="cuda")[:, :, ::2]
    else:
        tensor = torch.randn(1, 5, 7, device="cuda").expand(11, 5, 7)
    weight = torch.randn(7, 5, device="cuda").t()
    bias = torch.randn(5, 14, device="cuda")[:, ::2]
    torch.testing.assert_close(
        flag_gems.layer_norm(tensor, (5, 7), weight, bias)[0],
        F.layer_norm(tensor, (5, 7), weight, bias),
        atol=2e-6,
        rtol=2e-6,
    )


@pytest.mark.parametrize(
    "value", [0.0, -0.0, float("nan"), float("inf"), -float("inf"), 10000.0]
)
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_special_values(value):
    tensor = torch.full((3, 1152), value, device="cuda")
    tensor[1, 0] = 1.0
    torch.testing.assert_close(
        flag_gems.layer_norm(tensor, (1152,))[0],
        F.layer_norm(tensor, (1152,)),
        atol=2e-3,
        rtol=2e-3,
        equal_nan=True,
    )


@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_real_shape():
    torch.manual_seed(77)
    tensor = torch.randn(65536, 1, 1152, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(1152, device="cuda", dtype=tensor.dtype)
    bias = torch.randn_like(weight)
    torch.testing.assert_close(
        flag_gems.layer_norm(tensor, (1152,), weight, bias, 1e-6)[0],
        F.layer_norm(tensor, (1152,), weight, bias, 1e-6),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_errors():
    torch.manual_seed(42)
    tensor = torch.randn(3, 1152, device="cuda")
    with pytest.raises(ValueError):
        flag_gems.layer_norm(tensor, (1024,))[0]
    with pytest.raises(ValueError):
        flag_gems.layer_norm(
            tensor, (1152,), torch.empty(1152, device="cuda", dtype=torch.bfloat16)
        )[0]
    with pytest.raises(NotImplementedError):
        flag_gems.layer_norm(tensor.double(), (1152,))[0]
    tensor.requires_grad_()
    torch.testing.assert_close(
        flag_gems.layer_norm(tensor, (1152,))[0],
        F.layer_norm(tensor, (1152,)),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "width", [320, 384, 576, 768, 1152, 1280, 1536, 2304, 2560, 3072]
)
@pytest.mark.parametrize("affine", ["none", "weight", "bias", "both"])
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_exact_segments(dtype, width, affine):
    torch.manual_seed(20261103)
    tensor = torch.randn((257, 1, width), dtype=dtype, device="cuda")
    weight = (
        torch.randn(width, dtype=dtype, device="cuda")
        if affine in ("weight", "both")
        else None
    )
    bias = (
        torch.randn(width, dtype=dtype, device="cuda")
        if affine in ("bias", "both")
        else None
    )
    actual = flag_gems.layer_norm(tensor, (width,), weight, bias, 1e-6)[0]
    expected = F.layer_norm(tensor, (width,), weight, bias, 1e-6)
    tolerance = (
        1e-6 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 1e-3)
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("shape,normalized_shape,eps", LAYERNORM_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_core_shapes(shape, normalized_shape, eps, dtype, affine):
    torch.manual_seed(20261104)
    tensor = torch.randn(shape, dtype=dtype, device="cuda")
    weight = (
        torch.randn(normalized_shape, dtype=dtype, device="cuda") if affine else None
    )
    bias = torch.randn_like(weight) if affine else None
    actual = flag_gems.layer_norm(tensor, normalized_shape, weight, bias, eps)[0]
    expected = F.layer_norm(tensor, normalized_shape, weight, bias, eps)
    tolerance = (
        1e-6 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 1e-3)
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("shape,normalized_shape", LARGE_LAYERNORM_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
def test_layernorm_large_normalized_extents(shape, normalized_shape, dtype):
    torch.manual_seed(20261104)
    tensor = torch.randn(shape, dtype=dtype, device="cuda")
    actual, mean, rstd = flag_gems.layer_norm(tensor, normalized_shape)
    expected, expected_mean, expected_rstd = torch.ops.aten.native_layer_norm(
        tensor, normalized_shape, None, None, 1e-5
    )
    tolerance = (
        1e-6 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 1e-3)
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    for stats, expected_stats in ((mean, expected_mean), (rstd, expected_rstd)):
        torch.testing.assert_close(
            stats,
            expected_stats.reshape(-1).to(stats.dtype),
            atol=tolerance,
            rtol=tolerance,
        )


@pytest.mark.layer_norm_backward
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX C550")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape,norm", [((7, 113), (113,)), ((3, 5, 7), (7,)), ((4, 8, 8), (8, 8))]
)
def test_layer_norm_saved_statistics_backward(shape, norm, dtype):
    torch.manual_seed(20261105)
    tensor = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
    weight = torch.randn(norm, dtype=dtype, device="cuda", requires_grad=True)
    bias = torch.randn_like(weight, requires_grad=True)
    output, mean, rstd = flag_gems.layer_norm(tensor, norm, weight, bias)
    grad = torch.randn_like(output)
    actual = flag_gems.layer_norm_backward(
        grad, tensor, norm, mean, rstd, weight, bias, (True, True, True)
    )
    expected = torch.ops.aten.native_layer_norm_backward(
        utils.to_reference(grad, True),
        utils.to_reference(tensor, True),
        norm,
        utils.to_reference(mean, True),
        utils.to_reference(rstd, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        (True, True, True),
    )
    for actual_grad, expected_grad in zip(actual, expected):
        utils.gems_assert_close(
            actual_grad, expected_grad, dtype, reduce_dim=math.prod(norm)
        )


nvidia_only = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="the FP32 statistics contract and row scheduling are NVIDIA-scoped",
)

# The NVIDIA entry switches schedules at a normalized width of 16384: the
# single-pass persistent kernel with tiled rows at or below it, the two-pass
# loop kernel above. Straddle that, and the generic host's own 128 and 4096
# boundaries, so every path is covered.
NVIDIA_PATH_SHAPES = [
    (4096, 128),
    (4096, 129),
    (65536, 256),
    (4096, 4096),
    (16, 16384),
    (16, 16385),
    (7, 40999),
]


@pytest.mark.layer_norm
@pytest.mark.native_layer_norm
@nvidia_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(37, 1152), (4, 40999)])
def test_native_layer_norm_fp32_statistics(shape, dtype):
    """Half-precision inputs still return FP32 statistics, as ATen does."""
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    normalized_shape = shape[1:]
    weight = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
    bias = torch.randn_like(weight)

    _, ref_mean, ref_rstd = torch.ops.aten.native_layer_norm(
        utils.to_reference(inp, True),
        normalized_shape,
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        1e-5,
    )
    _, res_mean, res_rstd = flag_gems.native_layer_norm(
        inp, normalized_shape, weight, bias, 1e-5
    )
    assert res_mean.dtype == torch.float32
    assert res_rstd.dtype == torch.float32
    reduce_dim = math.prod(normalized_shape)
    utils.gems_assert_close(res_mean, ref_mean, torch.float32, reduce_dim=reduce_dim)
    utils.gems_assert_close(res_rstd, ref_rstd, torch.float32, reduce_dim=reduce_dim)


@pytest.mark.layer_norm
@nvidia_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", NVIDIA_PATH_SHAPES)
def test_layer_norm_nvidia_paths(shape, dtype):
    """Every scheduling path, including both sides of the width limit."""
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    normalized_shape = shape[1:]
    weight = torch.randn(normalized_shape, dtype=dtype, device=flag_gems.device)
    bias = torch.randn_like(weight)

    ref_out = torch.layer_norm(
        utils.to_reference(inp, True),
        normalized_shape,
        weight=utils.to_reference(weight, True),
        bias=utils.to_reference(bias, True),
        eps=1e-5,
    )
    res_out, mean, rstd = flag_gems.layer_norm(
        inp, normalized_shape, weight=weight, bias=bias, eps=1e-5
    )
    assert mean.shape == rstd.shape == (shape[0],)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.layer_norm
@nvidia_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(17, 37), (4, 8, 512)])
def test_layer_norm_fp32_affine_noncontiguous(shape, dtype):
    """FP32 affine parameters with a half-precision, strided input."""
    torch.manual_seed(0)
    # Slicing also exercises the layout conversion before the reduction.
    inp = torch.randn(
        (*shape[:-1], shape[-1] * 2), device=flag_gems.device, dtype=dtype
    )[..., ::2]
    assert not inp.is_contiguous()
    weight = torch.randn(shape[-1], device=flag_gems.device, dtype=torch.float32)
    bias = torch.randn_like(weight)

    ref_out = torch.nn.functional.layer_norm(
        utils.to_reference(inp, True),
        (shape[-1],),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        1e-6,
    )
    res_out, _, _ = flag_gems.layer_norm(inp, (shape[-1],), weight, bias, 1e-6)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.layer_norm
@nvidia_only
def test_layer_norm_empty_rows():
    """A zero-sized outer dimension returns empty tensors, launching nothing."""
    inp = torch.randn((0, 64), device=flag_gems.device)
    weight = torch.randn(64, device=flag_gems.device)
    out, mean, rstd = flag_gems.layer_norm(inp, (64,), weight, weight, 1e-5)
    assert out.shape == (0, 64)
    assert mean.numel() == rstd.numel() == 0
    assert mean.dtype == rstd.dtype == torch.float32


@pytest.mark.native_layer_norm
@pytest.mark.parametrize("width", [2, 130, 4097])
@utils._SKIP_FP64
def test_operator_contract_layer_norm_fp64(width):
    x = ((torch.arange(width, dtype=torch.float64) % 2) + 1e10).reshape(1, width)
    expected = torch.native_layer_norm(x, (width,), None, None, 1e-5)
    device_x = x.to(flag_gems.device)
    assert device_x.dtype == torch.float64, "device transfer changed the FP64 fixture"
    actual = flag_gems.native_layer_norm(device_x, (width,), None, None, 1e-5)
    for got, ref in zip(actual, expected):
        assert got.dtype == torch.float64
        utils.gems_assert_close(
            got.cpu(),
            ref,
            ref.dtype,
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.layer_norm
@pytest.mark.parametrize(
    "shape,norm",
    [((2, 0), (0,)), ((0, 5), (5,)), ((2, 0, 3), (0, 3)), ((0, 0), (0,))],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_layer_norm_direct_empty_statistics(shape, norm, dtype):
    x = torch.empty(shape, dtype=dtype)
    weight = torch.ones(norm, dtype=dtype)
    y, mean, rstd = torch.ops.aten.native_layer_norm(x, norm, weight, None, 1e-5)
    # Direct vendor overrides can differ from the registered native wrapper.
    stats_dtype = (
        dtype
        if flag_gems.vendor_name in ("ascend", "enflame", "kunlunxin", "sunrise")
        else torch.float32
    )
    if flag_gems.vendor_name != "evas":
        mean, rstd = mean.flatten(), rstd.flatten()
    expected = y, mean.to(stats_dtype), rstd.to(stats_dtype)
    device_x = x.to(flag_gems.device)
    device_weight = weight.to(flag_gems.device)
    specs = [norm]
    if flag_gems.vendor_name == "metax" and len(norm) == 1:
        specs.append(norm[0])
    for spec in specs:
        actual = flag_gems.layer_norm(device_x, spec, device_weight, None, 1e-5)
        assert len(actual) == 3
        for got, ref in zip(actual, expected):
            assert got.device == device_x.device and got.dtype == ref.dtype
            utils.gems_assert_equal(got.cpu(), ref, equal_nan=True)


@pytest.mark.native_layer_norm
@pytest.mark.parametrize(
    "shape,norm", [((2, 0), (0,)), ((0, 3), (3,)), ((2, 0, 3), (0, 3))]
)
def test_operator_contract_layer_norm_empty_statistics(shape, norm):
    x = torch.empty(shape)
    expected = torch.native_layer_norm(x, norm, None, None, 1e-5)
    actual = flag_gems.native_layer_norm(x.to(flag_gems.device), norm, None, None, 1e-5)
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got.cpu(), ref, equal_nan=True)


@pytest.mark.layer_norm_backward
@utils._SKIP_FP64
def test_operator_contract_layer_norm_fp64_backward():
    x_ref = (torch.randn(2, 17, dtype=torch.float64) + 1e4).requires_grad_()
    w_ref = torch.randn(17, dtype=torch.float64, requires_grad=True)
    b_ref = torch.randn(17, dtype=torch.float64, requires_grad=True)
    g_ref = torch.randn_like(x_ref)
    expected = torch.autograd.grad(
        torch.nn.functional.layer_norm(x_ref, (17,), w_ref, b_ref),
        (x_ref, w_ref, b_ref),
        g_ref,
    )
    x, w, b, g = [t.detach().to(flag_gems.device) for t in (x_ref, w_ref, b_ref, g_ref)]
    assert all(
        t.dtype == torch.float64 for t in (x, w, b, g)
    ), "device transfer changed an FP64 fixture"
    _, mean, rstd = flag_gems.native_layer_norm(x, (17,), w, b, 1e-5)
    actual = flag_gems.layer_norm_backward(
        g, x, (17,), mean, rstd, w, b, (True, True, True)
    )
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(
            got.cpu(),
            ref,
            ref.dtype,
            rtol=1e-8,
            atol=1e-8,
        )


@pytest.mark.native_layer_norm
@pytest.mark.layer_norm_backward
def test_operator_contract_layer_norm_fp32_forward_backward():
    generator = torch.Generator().manual_seed(11442)
    x = torch.randn(2, 17, generator=generator, dtype=torch.float32)
    grad = torch.randn(2, 17, generator=generator, dtype=x.dtype)
    w = torch.randn(17, generator=generator, dtype=x.dtype)
    b = torch.randn(17, generator=generator, dtype=x.dtype)
    norm = (x.size(-1),)
    expected = torch.native_layer_norm(x, norm, w, b, 1e-5)
    xd, wd, bd, gd = [t.to(flag_gems.device) for t in (x, w, b, grad)]
    assert all(t.dtype == torch.float32 for t in (xd, wd, bd, gd))
    actual = flag_gems.native_layer_norm(xd, norm, wd, bd, 1e-5)
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got, ref, x.dtype)
    mask = (True, True, True)
    expected = torch.ops.aten.native_layer_norm_backward(
        grad, x, norm, expected[1], expected[2], w, b, mask
    )
    actual = flag_gems.layer_norm_backward(
        gd, xd, norm, actual[1], actual[2], wd, bd, mask
    )
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got, ref, x.dtype)


@pytest.mark.native_layer_norm
@pytest.mark.parametrize("width", [4, 8, 16, 32])
@pytest.mark.parametrize("affine", [False, True])
def test_operator_contract_layer_norm_narrow_fp32_rows(width, affine):
    col = torch.arange(width, dtype=torch.float32)
    centered = (col - (width - 1) / 2) / 8
    # Different means and variances detect accidentally broadcasting either
    # statistic from one row across the other.
    x = torch.stack((centered - 0.375, centered * 2 + 0.625))
    w = 0.5 + col / width if affine else None
    b = (col.remainder(5) - 2) / 16 if affine else None
    expected = torch.native_layer_norm(x, (width,), w, b, 1e-5)

    xd = x.to(flag_gems.device)
    wd = None if w is None else w.to(flag_gems.device)
    bd = None if b is None else b.to(flag_gems.device)
    y, mean, rstd = flag_gems.native_layer_norm(xd, (width,), wd, bd, 1e-5)
    observed = (y.cpu(), mean.cpu(), rstd.cpu())

    for got, ref in zip(observed, expected):
        assert got.dtype == ref.dtype == torch.float32
        utils.gems_assert_close(got, ref, torch.float32)
    reconstructed = (x - observed[1]) * observed[2]
    if affine:
        reconstructed = reconstructed * w + b
    utils.gems_assert_close(observed[0], reconstructed, torch.float32)


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize(
    "shape,normalized",
    [((0, 5), (5,)), ((2, 0), (0,)), ((2, 0, 3), (0, 3)), ((0, 0), (0,))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("affine", ["none", "weight", "bias", "both"])
def test_layer_norm_backward_empty_affine_contract(shape, normalized, dtype, affine):
    # Independent CPU ATen reference: native Enflame is known to return
    # uninitialized affine gradients for a zero-row input, so the existing
    # native-device-reference skip must not omit the actual device test.
    source = torch.empty(shape, dtype=dtype)
    weight = (
        torch.ones(normalized, dtype=dtype) if affine in ("weight", "both") else None
    )
    bias = torch.ones(normalized, dtype=dtype) if affine in ("bias", "both") else None
    y, mean, rstd = torch.ops.aten.native_layer_norm(
        source, normalized, weight, bias, 1e-5
    )
    dev = flag_gems.device
    actual_args = (
        y.to(dev),
        source.to(dev),
        normalized,
        mean.to(dev),
        rstd.to(dev),
        None if weight is None else weight.to(dev),
        None if bias is None else bias.to(dev),
    )
    ref_args = (y, source, normalized, mean, rstd, weight, bias)
    for mask in (
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ):
        if (mask[1] and weight is None) or (mask[2] and bias is None):
            with pytest.raises(RuntimeError):
                torch.ops.aten.native_layer_norm_backward(*ref_args, mask)
            with pytest.raises(RuntimeError):
                flag_gems.layer_norm_backward(*actual_args, mask)
            continue
        expected = torch.ops.aten.native_layer_norm_backward(*ref_args, mask)
        actual = flag_gems.layer_norm_backward(*actual_args, mask)
        for got, ref in zip(actual, expected):
            if ref is None:
                assert got is None
            else:
                assert got.is_contiguous()
                utils.gems_assert_equal(got.cpu(), ref)


@pytest.mark.layer_norm
@pytest.mark.native_layer_norm
@pytest.mark.native_layer_norm_backward
@pytest.mark.parametrize("operand", ["input", "weight", "bias", "grad", "stats"])
def test_layer_norm_negative_view(operand):
    """A contiguous view can retain its lazy sign when passed directly."""
    rows, width = 3, 17
    shape = (width,)
    x = (torch.arange(rows * width).reshape(rows, width) % 19 - 7).float() / 8
    w = (torch.arange(width).float() + 1) / 16
    b = (torch.arange(width).float() - 3) / 32
    dy = (torch.arange(x.numel()).reshape_as(x) % 7 - 2).float() / 16

    def device_value(t, name):
        if name == operand:
            result = (-t).to(flag_gems.device)._neg_view()
            assert result.is_neg() and result.is_contiguous()
            return result
        return t.to(flag_gems.device)

    ref_x, ref_w, ref_b = x.double(), w.double(), b.double()
    ref = torch.ops.aten.native_layer_norm(ref_x, shape, ref_w, ref_b, 1e-5)
    mask = (True, True, True)
    grads = torch.ops.aten.native_layer_norm_backward(
        dy.double(), ref_x, shape, ref[1], ref[2], ref_w, ref_b, mask
    )
    inp = device_value(x, "input")
    weight = device_value(w, "weight")
    bias = device_value(b, "bias")
    grad = device_value(dy, "grad")
    mean = device_value(ref[1].float(), "stats")
    rstd = device_value(ref[2].float(), "stats")
    for native, fn in (
        (False, flag_gems.layer_norm),
        (True, flag_gems.native_layer_norm),
    ):
        actual = fn(inp, shape, weight, bias, 1e-5)
        assert len(actual) == len(ref)
        for i, (got, expected) in enumerate(zip(actual, ref)):
            if i and not native and flag_gems.vendor_name != "evas":
                expected = expected.flatten()
            assert got.device == inp.device and got.dtype == x.dtype
            assert got.shape == expected.shape
            utils.gems_assert_close(got.cpu(), expected, x.dtype)
    result = flag_gems.layer_norm_backward(
        grad, inp, shape, mean, rstd, weight, bias, mask
    )
    assert len(result) == len(grads)
    for got, expected in zip(result, grads):
        assert got.device == inp.device and got.dtype == x.dtype
        assert got.shape == expected.shape
        utils.gems_assert_close(got.cpu(), expected, x.dtype)


@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon replay")
@pytest.mark.parametrize("size, error", [(1, "4 MiB"), (1 << 22, "Incompatible")])
def test_hygon_replay_rejects_invalid_table(tmp_path, monkeypatch, size, error):
    from flag_gems.runtime.backend._hygon.ops.layernorm import layer_norm

    path = tmp_path / "invalid.gz"
    path.write_bytes(gzip.compress(bytes(size)))
    monkeypatch.setenv("FLAGGEMS_HYGON_RSQRT_TABLE", str(path))
    x = torch.ones((2, 512), device=flag_gems.device)
    with pytest.raises(ValueError, match=error):
        layer_norm(x, (512,), x[0], x[1])


@pytest.mark.layer_norm
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon replay")
def test_hygon_replay_layer_norm(monkeypatch):
    from flag_gems.runtime.backend._hygon.ops.layernorm import layer_norm
    from flag_gems.runtime.backend._hygon.utils import replay_layernorm

    key = "FLAGGEMS_HYGON_RSQRT_TABLE"
    path = os.getenv(key)
    monkeypatch.delenv(key, raising=False)
    x = torch.randn(3, 768, device=flag_gems.device)
    w, b = torch.randn_like(x[0]), torch.randn_like(x[0])
    expected = torch.native_layer_norm(x.cpu(), (768,), w.cpu(), b.cpu(), 1e-5)
    baseline = layer_norm(x, (768,), w, b)
    utils.gems_assert_close(baseline[0].cpu(), expected[0], torch.float32)
    monkeypatch.setenv(key, "missing.gz")
    half = x.bfloat16()
    assert layer_norm(half, (768,), w.bfloat16(), b.bfloat16())[0].dtype == half.dtype

    if path:
        monkeypatch.setenv(key, path)
    else:
        # Four packed zero corrections per byte. Exercise the kernel without
        # requiring a CUDA-generated calibration file on CI workers.
        table = torch.full((1 << 22,), 0xAA, dtype=torch.uint8, device=x.device)
        monkeypatch.setattr(replay_layernorm, "_table", lambda *args: table)
    actual = layer_norm(x, (768,), w, b)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value.cpu(), ref.reshape(value.shape), torch.float32)
