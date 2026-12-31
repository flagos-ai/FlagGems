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

from . import base, consts, utils


@pytest.mark.std
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_std():
    bench = base.UnaryReductionBenchmark(
        op_name="std", torch_op=torch.std, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


def std_dim_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    dim = 1 if len(shape) > 1 else 0
    yield inp, dim


@pytest.mark.std
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_std_dim():
    bench = base.GenericBenchmark(
        op_name="std_dim",
        torch_op=torch.std,
        input_fn=std_dim_input_fn,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.std_backward
def test_std_backward():
    bench = base.UnaryReductionBenchmark(
        op_name="std",
        torch_op=torch.std,
        gems_op=flag_gems.std,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()


class ComplexStdBenchmark(base.UnaryReductionBenchmark):
    """Complex64 forward/VJP cases with bounded memory and CPU sampling."""

    MAX_COMPLEX_ELEMENTS = 2**24

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        # Complex64 input and the saved/gradient buffers can be much larger
        # than the real-dtype workload. Keep the representative core cases
        # while avoiding the stock billion-element allocation.
        self.shapes = [
            shape
            for shape in self.shapes
            if math.prod(shape) <= self.MAX_COMPLEX_ELEMENTS
        ]
        if not self.shapes:
            pytest.skip("No complex64 std benchmark shape fits the memory budget")

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            inp = self._complex_input(shape, dtype)
            yield (inp, 1) if len(shape) > 1 else (inp,)

    def get_case_iter(self, dtype):
        yield from super().get_case_iter(dtype)

    def build_inputs(self, case):
        shape, dim = case.builder_args[0].builder_args
        inp = self._complex_input(shape, case.dtype)
        return (inp, dim) if dim is not None else (inp,)

    def _complex_input(self, shape, dtype):
        # Some vendor generators have no complex randn device kernel. The
        # sampling/transfer is outside the timed operator on every vendor.
        cpu = torch.randn(shape, dtype=dtype, device="cpu")
        inp = torch.view_as_complex(torch.view_as_real(cpu).to(self.device))
        return inp.requires_grad_(self.is_backward)

    def _kernel_check_subject(self):
        if base.Config.skip_native:
            return self.gems_op, "candidate"
        return super()._kernel_check_subject()


# GCU300's native complex std aborts instead of raising a Python exception.
# Do not extend that observed restriction to GCU400, which has a distinct
# capability descriptor. The Kunlunxin native complex std is unimplemented.
NATIVE_COMPLEX_STD_UNAVAILABLE_VENDORS = ["kunlunxin"]
if (
    flag_gems.vendor_name == "enflame"
    and flag_gems.runtime.backend.BackendArchEvent().arch == "gcu300"
):
    NATIVE_COMPLEX_STD_UNAVAILABLE_VENDORS.append("enflame")


@pytest.mark.std
@pytest.mark.skip_native(
    vendors=NATIVE_COMPLEX_STD_UNAVAILABLE_VENDORS,
    reason=(
        "Native ATen complex64 std is unimplemented on Kunlunxin and "
        "rejects the dtype with TOPSATEN_STATUS_BAD_PARAM on Enflame GCU300"
    ),
)
def test_std_complex64_forward():
    bench = ComplexStdBenchmark(
        op_name="std",
        torch_op=torch.std,
        gems_op=flag_gems.std,
        dtypes=consts.COMPLEX_DTYPES,
    )
    bench.run()


@pytest.mark.std_backward
@pytest.mark.skip_native(
    vendors=NATIVE_COMPLEX_STD_UNAVAILABLE_VENDORS,
    reason=(
        "Native ATen complex64 std is unimplemented on Kunlunxin and "
        "rejects the dtype with TOPSATEN_STATUS_BAD_PARAM on Enflame GCU300"
    ),
)
def test_std_complex64_backward():
    bench = ComplexStdBenchmark(
        op_name="std",
        torch_op=torch.std,
        gems_op=flag_gems.std,
        dtypes=consts.COMPLEX_DTYPES,
        is_backward=True,
    )
    bench.run()
