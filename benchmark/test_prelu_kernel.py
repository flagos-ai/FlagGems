import math

import pytest
import torch

import flag_gems

from . import base, consts


class PReluKernelBenchmark(base.BinaryPointwiseBenchmark):
    def _kernel_check_subject(self):
        if base.Config.skip_native and self.gems_op is not None:
            return self.gems_op, "candidate"
        return super()._kernel_check_subject()

    @staticmethod
    def _profile_invokes_kernel(fn):
        if flag_gems.vendor_name != "ascend":
            return base.BinaryPointwiseBenchmark._profile_invokes_kernel(fn)
        ms = base.triton.backends.ascend.testing.do_bench_npu(fn, warmup=1, active=2)
        return math.isfinite(ms) and ms > 0


@pytest.mark.skip_native(
    vendors=["ascend"],
    reason=(
        "Ascend aclnnPrelu only accepts scalar or per-channel 1-D weights and "
        "rejects same-shape benchmark inputs across all dtypes with error 161002"
    ),
)
@pytest.mark.prelu_kernel
def test_prelu_kernel():
    bench = PReluKernelBenchmark(
        op_name="prelu_kernel",
        torch_op=torch._prelu_kernel,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems._prelu_kernel)
    bench.run()
