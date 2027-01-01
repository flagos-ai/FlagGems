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

from functools import partial

import pytest
import torch

import flag_gems

from . import base, consts


class SliceCopyBenchmark(base.GenericBenchmark2DOnly):
    def set_more_metrics(self):
        return ["gbps"]

    def get_tflops(self, op, *args, **kwargs):
        # FlopCounterMode re-runs the op through the CPU dispatch path, where
        # aten::_copy_from has no kernel; FLOPs are meaningless for a copy, so
        # report the element count like the other pointwise benchmarks.
        return float(args[0].numel())

    def set_more_shapes(self):
        # Speed Up Benchmark Test, Big Shape Will Cause Timeout.
        if flag_gems.vendor_name == "kunlunxin":
            return []
        # 2D shapes only; slice_copy slices along dim 1 with step 2, so keep the
        # second axis large enough to make the slice non-trivial.
        return [(10000, 2**i) for i in (8, 16)]


def _slice_params(shape, dim):
    """Slice the middle half of ``dim`` with step 2."""
    dim_size = shape[dim]
    start = dim_size // 4
    end = dim_size - dim_size // 4
    step = 2
    return start, end, step


# For a 2-D input, slicing dim 1 leaves inner == 1, so only the inner1 kernel
# runs. Slicing dim 0 gives inner == shape[1] > 1, which is the general
# (strided, inner > 1) kernel. Benchmark both so each path is measured.
_BENCH_DIMS = (1, 0)


def _input_fn(shape, dtype, device):
    inp = torch.randn(shape, dtype=dtype, device=device)
    for dim in _BENCH_DIMS:
        start, end, step = _slice_params(shape, dim)
        yield inp, dim, start, end, step


def _case_fn(shape, dtype):
    for dim in _BENCH_DIMS:
        start, end, step = _slice_params(shape, dim)
        yield base.BenchmarkCasePlan(
            shape={"input": list(shape)},
            params={"dim": dim, "start": start, "end": end, "step": step},
            builder_args=(shape, dim),
        )


def _build_inputs_fn(plan, dtype, device):
    shape, dim = plan.builder_args
    inp = torch.randn(shape, dtype=dtype, device=device)
    return inp, dim, *_slice_params(shape, dim)


def _slice_numel(inp, dim, start, end, step):
    slice_len = max(0, (end - start + step - 1) // step)
    numel = slice_len
    for d, size in enumerate(inp.shape):
        if d != dim:
            numel *= size
    return numel


def _get_gbps(bench_fn_args, latency):
    # slice_copy touches output.numel() elements on each side: it gathers only
    # the selected slice out of the input and writes an equally sized output.
    # Counting the whole input as read overstates the traffic whenever the slice
    # is a strict subset of the dimension.
    inp, dim, start, end, step = bench_fn_args[:5]
    out_elems = _slice_numel(inp, dim, start, end, step)
    io_amount = 2 * out_elems * inp.element_size()
    return io_amount * 1e-9 / (latency * 1e-3)


@pytest.mark.slice_copy
def test_slice_copy():
    bench = SliceCopyBenchmark(
        op_name="slice_copy",
        torch_op=torch.slice_copy,
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs_fn,
        dtypes=consts.FLOAT_DTYPES,
        get_gbps=_get_gbps,
    )
    bench.run()


def _torch_slice_copy_out(inp, dim, start, end, step, *, out):
    return torch.ops.aten.slice_copy.Tensor_out(inp, dim, start, end, step, out=out)


@pytest.mark.slice_copy_out
def test_slice_copy_out():
    def _input_fn_out(shape, dtype, device):
        inp = torch.randn(shape, dtype=dtype, device=device)
        for dim in _BENCH_DIMS:
            start, end, step = _slice_params(shape, dim)
            out_shape = list(shape)
            out_shape[dim] = max(0, (end - start + step - 1) // step)
            out = torch.empty(out_shape, dtype=dtype, device=device)
            yield inp, dim, start, end, step, {"out": out}

    bench = SliceCopyBenchmark(
        op_name="slice_copy_out",
        torch_op=_torch_slice_copy_out,
        input_fn=_input_fn_out,
        dtypes=consts.FLOAT_DTYPES,
        get_gbps=_get_gbps,
    )
    bench.run()


class SliceCopyStridedBenchmark(SliceCopyBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "base shape, view, start, end, step along dim 0"
        self.shapes = [
            ((4096, 4096), "transpose", 3, 11, 1),
            ((6144, 1024), "transpose", 33, 161, 1),
            ((2048, 6144), "transpose", 5, 69, 2),
            ((3072, 6144), "row_slice2", 17, 81, 1),
        ]

    def record_shapes(self, inp, dim, start, end, step, *, out=None):
        return {
            "input": inp.size(),
            "input_stride": inp.stride(),
            "slice": (dim, start, end, step),
            "out_stride": out.stride() if out is not None else "fresh",
        }


def _strided_case_fn(config, dtype, *, out_layout):
    shape, layout, start, end, step = config
    rows, cols = shape
    inp_shape = [cols, rows] if layout == "transpose" else [rows // 2, cols]
    out_shape = [len(range(start, end, step)), inp_shape[1]]
    yield base.BenchmarkCasePlan(
        shape={"input": inp_shape, "base_input": list(shape), "out": out_shape},
        params={
            "input_layout": layout,
            "out_layout": out_layout,
            "dim": 0,
            "start": start,
            "end": end,
            "step": step,
        },
        builder_args=(config, out_layout, out_shape),
    )


def _strided_build_inputs_fn(plan, dtype, device):
    config, out_layout, out_shape = plan.builder_args
    shape, layout, start, end, step = config
    storage = torch.randn(shape, dtype=dtype, device=device)
    inp = storage.T if layout == "transpose" else storage[::2]
    args = (inp, 0, start, end, step)
    if out_layout == "fresh":
        return args
    if out_layout == "transposed":
        out = torch.empty(out_shape[::-1], dtype=dtype, device=device).T
    else:
        out = torch.empty(out_shape, dtype=dtype, device=device)
    return *args, {"out": out}


def _run_strided(out_layout):
    fresh = out_layout == "fresh"
    bench = SliceCopyStridedBenchmark(
        op_name="slice_copy" if fresh else "slice_copy_out",
        torch_op=torch.slice_copy if fresh else _torch_slice_copy_out,
        case_fn=partial(_strided_case_fn, out_layout=out_layout),
        build_inputs_fn=_strided_build_inputs_fn,
        dtypes=consts.FLOAT_DTYPES,
        get_gbps=_get_gbps,
    )
    bench.run()


@pytest.mark.slice_copy
def test_slice_copy_strided_fresh():
    _run_strided("fresh")


@pytest.mark.slice_copy_out
def test_slice_copy_strided_out_contiguous():
    _run_strided("contiguous")


@pytest.mark.slice_copy_out
def test_slice_copy_strided_out_transposed():
    _run_strided("transposed")
