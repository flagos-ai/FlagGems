import pytest
import torch

import flag_gems

from . import base, consts

# 2D convolution cases. Each entry is
# (N, C_in, H, W, C_out, Kh, Kw, stride, padding, dilation, groups).
# Channels are >= 16 to satisfy the tl.dot K >= 16 constraint of the kernel.
DEFAULT_SHAPES = [
    (16, 32, 24, 24, 24, 3, 3, 1, 1, 1, 1),
    (32, 64, 64, 64, 32, 3, 3, 1, 1, 1, 1),
    (32, 64, 128, 128, 32, 3, 3, 1, 1, 1, 1),
    (16, 32, 24, 24, 24, 3, 3, 2, 1, 1, 1),
    (32, 64, 64, 64, 32, 5, 5, 1, 2, 1, 1),
]


class ConvolutionOverrideableBenchmark(base.GenericBenchmark):
    """Benchmark ``aten::convolution_overrideable`` via the FlagGems dispatcher.

    ``convolution_overrideable`` is a dispatch-only stub with no native CUDA
    kernel, so the torch baseline uses the fully-general ``aten::convolution``
    while the gems path exercises the FlagGems Triton implementation.
    """

    def set_shapes(self, shape_file_path=None):
        self.shapes = DEFAULT_SHAPES
        self.shape_desc = "N, CI, H, W, CO, KH, KW, stride, padding, dilation, groups"


def _case_fn(shape, dtype):
    (
        batch,
        input_c,
        input_h,
        input_w,
        out_c,
        kernel_h,
        kernel_w,
        stride,
        padding,
        dilation,
        groups,
    ) = shape
    yield base.BenchmarkCasePlan(
        shape={
            "input": [batch, input_c, input_h, input_w],
            "weight": [out_c, input_c // groups, kernel_h, kernel_w],
        },
        params={
            "bias": None,
            "stride": [stride, stride],
            "padding": [padding, padding],
            "dilation": [dilation, dilation],
            "transposed": False,
            "output_padding": [0, 0],
            "groups": groups,
        },
    )


def _build_inputs(plan, dtype, device):
    return (
        {
            "input": torch.randn(plan.shape["input"], device=device, dtype=dtype),
            "weight": torch.randn(plan.shape["weight"], device=device, dtype=dtype),
            **plan.params,
        },
    )


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #4131: conv kernels not working",
)
def test_convolution_overrideable(monkeypatch):
    if flag_gems.vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")

    torch.backends.cudnn.allow_tf32 = False
    bench = ConvolutionOverrideableBenchmark(
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        op_name="convolution_overrideable",
        torch_op=torch.ops.aten.convolution,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.convolution_overrideable)

    bench.run()


def _build_inputs_out(plan, dtype, device):
    (kwargs,) = _build_inputs(plan, dtype, device)
    inp, weight = kwargs["input"], kwargs["weight"]
    output_spatial = [
        (
            inp.shape[axis + 2]
            + 2 * kwargs["padding"][axis]
            - kwargs["dilation"][axis] * (weight.shape[axis + 2] - 1)
            - 1
        )
        // kwargs["stride"][axis]
        + 1
        for axis in range(2)
    ]
    kwargs["out"] = torch.empty(
        (inp.shape[0], weight.shape[0], *output_spatial),
        device=device,
        dtype=dtype,
    )
    return (kwargs,)


@pytest.mark.convolution_overrideable_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #4131: conv kernels not working",
)
def test_convolution_overrideable_out(monkeypatch):
    if flag_gems.vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")
    torch.backends.cudnn.allow_tf32 = False

    def stock_out(*args, **kwargs):
        return flag_gems.convolution_overrideable_out(*args, **kwargs)

    bench = ConvolutionOverrideableBenchmark(
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs_out,
        op_name="convolution_overrideable_out",
        torch_op=torch.ops.aten.convolution.out,
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.set_gems(stock_out)
    bench.run()
