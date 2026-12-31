import pytest
import torch

import flag_gems

from . import base, consts


@pytest.fixture(autouse=True)
def _strict_convolution_precision(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    if flag_gems.vendor_name == "ascend":
        import torch_npu

        # Match tests/conftest.py and the IEEE FP32 Triton dot products.
        with torch_npu.npu.aclnn.flags(allow_hf32=False):
            yield
    else:
        yield


class ConvolutionModeBenchmark(base.GenericBenchmark):
    # (batch, input channels, spatial shape, output channels, kernel shape,
    #  stride, padding, dilation, groups, bias). Keep the core case order.
    DEFAULT_SHAPES = [
        (16, 32, (24, 24), 24, (3, 3), 1, "valid", 1, 1, False),
        (32, 64, (128, 128), 32, (3, 3), 1, "valid", 1, 1, False),
        (32, 64, (210, 210), 16, (5, 5), 1, "valid", 1, 1, False),
        (16, 32, (24, 24), 24, (3, 3), 1, "same", 1, 1, False),
        (32, 64, (128, 128), 32, (3, 3), 1, "same", 1, 1, False),
        (32, 64, (210, 210), 16, (5, 5), 1, "same", 1, 1, False),
        (16, 32, (24, 24), 24, (3, 3), 1, "same", 2, 1, False),
    ]

    def set_more_shapes(self):
        return [
            (8, 32, (1024,), 64, (5,), 2, "valid", 1, 4, True),
            (4, 16, (32, 48), 32, (2, 4), 1, "same", 3, 2, True),
            (2, 8, (8, 24, 24), 16, (3, 3, 3), 1, "same", 1, 1, True),
            (2, 8, (12, 24, 24), 16, (2, 3, 3), 2, "valid", 2, 2, True),
        ]

    def get_input_iter(self, dtype):
        shapes = self.DEFAULT_SHAPES
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            shapes = shapes + self.set_more_shapes()
        for shape in shapes:
            yield from self.input_fn(shape, dtype, self.device)


def _input_fn(shape, dtype, device):
    (
        batch,
        input_c,
        spatial,
        out_c,
        kernel,
        stride,
        padding,
        dilation,
        groups,
        with_bias,
    ) = shape
    input_shape = (batch, input_c, *spatial)
    weight_shape = (out_c, input_c // groups, *kernel)
    inp = torch.randn(size=input_shape, device=device, dtype=dtype)
    weight = torch.randn(size=weight_shape, device=device, dtype=dtype)

    yield {
        "input": inp,
        "weight": weight,
        "bias": torch.randn(out_c, device=device, dtype=dtype) if with_bias else None,
        "stride": (stride,) * len(spatial),
        "padding": padding,
        "dilation": (dilation,) * len(spatial),
        "groups": groups,
    },


@pytest.mark.convolution_mode
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #4131: conv kernels not working",
)
def test_convolution_mode(monkeypatch):
    if flag_gems.vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")

    bench = ConvolutionModeBenchmark(
        input_fn=_input_fn,
        op_name="convolution_mode",
        torch_op=torch.ops.aten._convolution_mode,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems._convolution_mode)

    bench.run()
