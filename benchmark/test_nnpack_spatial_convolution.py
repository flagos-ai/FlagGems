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

import math

import pytest
import torch

import flag_gems

from . import base, utils

# aten::_nnpack_spatial_convolution is the NNPACK CPU engine: it takes float32
# NCHW CPU tensors only and rejects accelerator tensors and other dtypes with
# "Mismatched Tensor types in NNPack convolutionOutput", so the reference, the
# candidate inputs and the timing all stay on the CPU. The static build flag allocates no tensor and calls no operator.
_CPU = torch.device("cpu")
# NNPACK implements float32 only and rejects every other dtype, so the timed
# grid is float32-only.
_DTYPES = [torch.float32]
_NNPACK_AVAILABLE = "USE_NNPACK=ON" in torch.__config__.show()


# NCHW shapes for the timed grid. The op runs on the CPU through the NNPACK
# engine; these extents keep a case in the launch/bandwidth-relevant range
# without the multi-hundred-millisecond cases of the original suite.
_DEFAULT_SHAPES = [
    (1, 3, 224, 224),
    (1, 16, 32, 32),
    (8, 32, 28, 28),
]

# Additional NCHW examples supplement the shared grid.
_MORE_SHAPES = [(2, 4, 9, 7), (1, 8, 32, 32)]

# Native-valid (kernel, padding, stride) variants from the original suite.
_KERNEL_PAD_STRIDE = [
    (3, [1, 1], [1, 1]),
    (5, [2, 2], [1, 1]),
    (3, [1, 1], [2, 2]),
]


class NnpackSpatialConvolutionBenchmark(base.GenericBenchmark):
    # aten::_nnpack_spatial_convolution is the NNPACK CPU engine, so the
    # baseline runs on the host by construction; --kernel-check must verify the
    # FlagGems candidate instead.
    cpu_only_baseline = True

    DEFAULT_SHAPES = _DEFAULT_SHAPES
    DEFAULT_SHAPE_DESC = "N, C, H, W"

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        self.shapes = list(dict.fromkeys(_nchw_shape(shape) for shape in self.shapes))
        for shape in _DEFAULT_SHAPES:
            if shape not in self.shapes:
                self.shapes.append(shape)

    def set_more_shapes(self):
        return list(super().set_more_shapes()) + _MORE_SHAPES


def _nchw_shape(shape):
    # Bare shapes describe input extents. Preserve every element while supplying
    # the NCHW axes required by this CPU primitive.
    shape = tuple(shape)
    if len(shape) == 1:
        width = math.isqrt(shape[0])
        while width > 1 and shape[0] % width:
            width -= 1
        return (1, 1, width, shape[0] // width) if width else (1, 1, 0, 0)
    if len(shape) < 4:
        return (1,) * (4 - len(shape)) + shape
    return (math.prod(shape[:-3]),) + shape[-3:]


def _case_fn(shape, dtype):
    """One metadata plan per kernel, padding and stride variant."""
    del dtype
    in_channels = shape[1] if len(shape) == 4 else 0
    out_channels = min(64, max(4, in_channels * 2))
    for kernel, padding, stride in _KERNEL_PAD_STRIDE:
        yield base.BenchmarkCasePlan(
            shape={"input": list(shape)},
            params={
                "shape_rank": len(shape),
                "in_channels": in_channels,
                "out_channels": out_channels,
                "kernel": kernel,
                "padding": str(padding),
                "stride": str(stride),
            },
            builder_args=(shape, out_channels, kernel, padding, stride),
        )


def _build_inputs_fn(plan, dtype, device):
    del device
    torch.backends.nnpack.is_available()
    shape, out_channels, kernel, padding, stride = plan.builder_args
    if len(shape) != 4:
        raise ValueError(
            "aten::_nnpack_spatial_convolution needs 4-D NCHW operands; got "
            + repr(shape)
        )
    inp = utils.generate_tensor_input(shape, dtype, _CPU)
    weight = utils.generate_tensor_input(
        (out_channels, shape[1], kernel, kernel), dtype, _CPU
    )
    bias = utils.generate_tensor_input((out_channels,), dtype, _CPU)
    return inp, weight, bias, padding, stride


def _enflame_nnpack_out_mark(test_func):
    # ``nnpack_spatial_convolution_out`` writes through the same convolution
    # kernels as the forward case and has no benchmark of its own, so this case
    # doubles as its measurement. The marker is added on enflame only: on every
    # other vendor the marker set stays exactly as before.
    if flag_gems.vendor_name == "enflame":
        return pytest.mark.nnpack_spatial_convolution_out(test_func)
    return test_func


@pytest.mark.nnpack_spatial_convolution
@_enflame_nnpack_out_mark
@pytest.mark.skipif(
    not _NNPACK_AVAILABLE,
    reason="PyTorch was built without NNPACK",
)
def test_nnpack_spatial_convolution():
    if flag_gems.vendor_name == "enflame":
        # The out= overload runs the same kernels and has no benchmark of its
        # own, so the marker above doubles as its measurement and this skip
        # covers both cases. The candidate must bridge CPU operands to the
        # device on every call, and that transfer aborts the process inside the
        # timing loop (device-side copy of the result back to the host), so the
        # pair cannot be timed on this backend.
        pytest.skip(
            "aten::_nnpack_spatial_convolution is the NNPACK CPU engine and has "
            "no device native baseline; the timed candidate must bridge host "
            "operands per iteration, which aborts the process in the timing loop"
        )
    bench = NnpackSpatialConvolutionBenchmark(
        op_name="nnpack_spatial_convolution",
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs_fn,
        torch_op=torch.ops.aten._nnpack_spatial_convolution.default,
        gems_op=flag_gems.nnpack_spatial_convolution,
        dtypes=_DTYPES,
    )
    bench.run()


class NnpackOutBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = _DEFAULT_SHAPES + _MORE_SHAPES


def _build_out_inputs(plan, dtype, device):
    shape, channels, kernel, padding, stride = plan.builder_args
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn(channels, shape[1], kernel, kernel, dtype=dtype, device=device)
    bias = torch.randn(channels, dtype=dtype, device=device)
    spatial = [
        (size + 2 * pad - kernel) // step + 1
        for size, pad, step in zip(shape[2:], padding, stride)
    ]
    out = inp.new_empty(shape[0], channels, *spatial)
    return inp, weight, bias, padding, stride, {"out": out}


def _cuda_conv_out(inp, weight, bias, padding, stride, *, out):
    # NNPACK is CPU-only. Use the equivalent CUDA convolution with an out buffer.
    return torch.ops.aten.convolution.out(
        inp, weight, bias, stride, padding, [1, 1], False, [0, 0], 1, out=out
    )


@pytest.mark.nnpack_spatial_convolution_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="CUDA convolution baseline"
)
def test_nnpack_spatial_convolution_out():
    bench = NnpackOutBenchmark(
        op_name="nnpack_spatial_convolution_out",
        case_fn=_case_fn,
        build_inputs_fn=_build_out_inputs,
        torch_op=_cuda_conv_out,
        baseline_note="CUDA convolution.out with NNPACK geometry",
        gems_op=flag_gems.nnpack_spatial_convolution,
        dtypes=_DTYPES,
    )
    bench.run()
