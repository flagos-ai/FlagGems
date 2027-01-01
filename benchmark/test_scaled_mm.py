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

import json

import pytest
import torch

import flag_gems
from tests.test_scaled_mm import case_id, case_reason, cases, make_inputs

from . import base, conftest, consts

CORE_SHAPES = [(16, 16, 16), (128, 128, 128), (512, 512, 512)]
CASES = tuple(cases())
DTYPES = tuple(dict.fromkeys(case[0] for case in CASES))


pytestmark = pytest.mark.skip_native(
    vendors=("ascend", "hygon", "metax", "thead"),
    reason="No usable native FP8 scaled_mm baseline on the tested backend stacks",
)


@pytest.fixture(scope="module", autouse=True)
def _cuda_native_support(request):
    # Check CUDA capability only when selected, before configure_native_baseline.
    if flag_gems.vendor_name == "nvidia" and torch.cuda.get_device_capability() < (
        8,
        9,
    ):
        request.node.add_marker(
            pytest.mark.skip_native(
                vendors="nvidia",
                reason="Native CUDA scaled_mm requires compute capability 8.9 or newer",
            )
        )


class ScaledMMBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, dtype, use_out):
        self.use_out = use_out
        try:
            op = torch.ops.aten._scaled_mm.out if use_out else torch._scaled_mm
        except AttributeError:
            op = None
        super().__init__(
            op_name="scaled_mm_out" if use_out else "scaled_mm",
            torch_op=op,
            gems_op=flag_gems.scaled_mm_out if use_out else flag_gems.scaled_mm,
            dtypes=[dtype],
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = CORE_SHAPES
        self.shape_desc = "M, N, K"

    def _build_input(self):
        args, kwargs = make_inputs(self.case, self.shape)
        if self.use_out:
            kwargs["out"] = torch.empty(
                (self.shape[0], self.shape[1]),
                dtype=self.case[2] or self.case[0],
                device=flag_gems.device,
            )
        return (*args, kwargs)

    def get_input_iter(self, dtype):
        supported = False
        for case in CASES:
            if case[0] != dtype or case_reason(case):
                continue
            supported = True
            self.case = case
            for self.shape in self.shapes:
                yield self._build_input()
        if not supported:
            pytest.skip(f"No supported FP8 inputs for {dtype}")

    def _kernel_check_subject(self):
        if conftest.Config.skip_native or self.torch_op is None:
            return self.gems_op, "candidate"
        return super()._kernel_check_subject()

    def record_shapes(self, *args, **kwargs):
        _, b_dtype, out_dtype, mode, has_bias = self.case
        key = {
            "shape": list(self.shape),
            "b_dtype": str(b_dtype),
            "out_dtype": None if out_dtype is None else str(out_dtype),
            "mode": mode,
            "has_bias": has_bias,
        }
        return {
            "baseline_key": json.dumps(key, sort_keys=True),
            "fp8_case": case_id(self.case),
            "M_N_K": self.shape,
        }

    def get_tflops(self, op, *args, **kwargs):
        return 2 * args[0].shape[0] * args[0].shape[1] * args[1].shape[1]


@pytest.mark.scaled_mm
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_scaled_mm_benchmark(dtype):
    ScaledMMBenchmark(dtype, False).run()


@pytest.mark.scaled_mm_out
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_scaled_mm_out_benchmark(dtype):
    ScaledMMBenchmark(dtype, True).run()
