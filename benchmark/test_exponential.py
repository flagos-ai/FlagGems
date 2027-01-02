import os
import tempfile

import pytest
import torch

import flag_gems

from . import base, consts, utils


class _RngInclusiveBenchmark(base.GenericBenchmark):
    """KERNEL timing that also counts non-kernel device tasks (Ascend DSA RNG)."""

    def _time_callable(self, fn, xs):
        if (
            base.Config.mode == base.consts.BenchMode.KERNEL
            and base.vendor_name == "ascend"
        ):
            # A non-None prof_dir makes do_bench_npu skip the mspti kernel-only
            # monitor and time with torch_npu.profiler's task_time, which also
            # counts the non-kernel DSA RNG task.
            return base.triton.backends.ascend.testing.do_bench_npu(
                fn,
                prof_dir=os.path.join(tempfile.gettempdir(), "flag_gems_bench_prof"),
            )
        return super()._time_callable(fn, xs)


@pytest.mark.exponential
def test_exponential_outplace():
    bench = _RngInclusiveBenchmark(
        op_name="exponential",
        input_fn=utils.unary_input_fn,
        torch_op=torch.ops.aten.exponential,
        gems_op=flag_gems.exponential,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
