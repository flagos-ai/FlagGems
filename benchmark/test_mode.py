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

from . import base, consts, utils

MODE_DTYPES = [
    pytest.param(
        dtype,
        marks=pytest.mark.skipif(
            flag_gems.vendor_name == "mthreads"
            and dtype in (torch.float16, torch.bfloat16, torch.int16),
            reason=(
                "MThreads native torch.mode raises 'MUSA error: misaligned address' "
                "during repeated benchmarking for FP16/BF16/INT16 at shapes "
                "(64, 64), (256, 256), and (1024, 1024); skip these dtypes "
                "pending a native backend fix."
            ),
        ),
    )
    for dtype in consts.INT_DTYPES + consts.FLOAT_DTYPES
]

MODE_BACKWARD_DTYPES = [
    pytest.param(
        dtype,
        marks=pytest.mark.skipif(
            flag_gems.vendor_name == "mthreads"
            and dtype in (torch.float16, torch.bfloat16),
            reason=(
                "MThreads native torch.mode raises 'MUSA error: misaligned address' "
                "during repeated benchmarking for FP16/BF16; skip these dtypes "
                "pending a native backend fix."
            ),
        ),
    )
    for dtype in consts.FLOAT_DTYPES
]


class ModeBenchmark(base.GenericBenchmark2DOnly):
    def set_dtypes(self, user_desired_dtypes):
        dtype = self.dtypes[0]
        if user_desired_dtypes and dtype not in user_desired_dtypes:
            pytest.skip(f"{dtype} was not selected by --dtypes")
        self.to_bench_dtypes = [dtype]

    def set_more_shapes(self):
        return [
            (1024, 1),
            (1024, 512),
            (16, 128 * 1024),
            (8, 256 * 1024),
            (4097, 200),
            (7680, 200),
        ]


def _input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    yield inp, {"dim": -1},


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "the native torch.mode baseline aborts the GCU process on the "
        "core shapes (no output before the abort), so there is no native baseline"
    ),
)
@pytest.mark.mode
@pytest.mark.skip_native(
    vendors=["ascend"],
    reason="Native torch.mode falls back to CPU on Ascend and has no NPU kernel baseline",
)
@pytest.mark.parametrize("dtype", MODE_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_perf_mode(dtype):
    bench = ModeBenchmark(
        input_fn=_input_fn,
        op_name="mode",
        torch_op=torch.mode,
        gems_op=flag_gems.mode,
        dtypes=[dtype],
    )
    bench.run()


def _mode_backward_values(inp, dim=-1):
    """Native reference of the timed chain: only the `values` output is timed.

    `is_backward=True` makes the harness time `torch.autograd.grad` on the
    result, so the `indices` output is dropped here. Native `torch.mode`
    generates `ModeBackward0`, which scatters the values gradient onto those
    indices.
    """
    return torch.mode(inp, dim=dim).values


def _mode_backward_gems(inp, dim=-1):
    """Same chain through `flag_gems.mode`, whose `ModeFunction` owns the
    backward and launches the Triton scatter kernel."""
    return flag_gems.mode(inp, dim=dim).values


@pytest.mark.mode_backward
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "the native torch.mode baseline aborts the GCU process "
        "(topsatenMode requires int32 indices), so there is no native baseline"
    ),
)
@pytest.mark.parametrize("dtype", MODE_BACKWARD_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend uses vendor mode override without ModeFunction autograd bridge",
)
def test_perf_mode_backward(dtype):
    """Autograd latency of the mode backward.

    ATen exposes no `mode_backward` operator to intercept, so the candidate is
    the `flag_gems.mode` public entry whose `torch.autograd.Function` backward
    launches the Triton kernel. The baseline is native `torch.mode` autograd on
    the same inputs. `ModeBenchmark` resolves the same default core shapes as
    the forward benchmark, so both cover the identical case set.

    Only floating dtypes are benchmarked: `indices` is integral and carries no
    gradient, so integer inputs have no backward to time.
    """
    bench = ModeBenchmark(
        input_fn=_input_fn,
        op_name="mode",
        torch_op=_mode_backward_values,
        gems_op=_mode_backward_gems,
        dtypes=[dtype],
        is_backward=True,
    )
    bench.run()
