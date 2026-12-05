import pytest
import torch

import flag_gems

from . import base, consts

vendor_name = flag_gems.vendor_name


def npu_log_normal(x, mean=1.0, std=2.0):
    out = torch.empty_like(x)
    out.normal_(mean=0.0, std=1.0)
    out.mul_(std)
    out.add_(mean)
    out.exp_()
    return out


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for aten::log_normal; its composite "
        "CPU-side fallback is ~1500x slower than the kernel (9.97 s vs 6.5 ms for "
        "2**28 fp32 elements), so the 1024**3 core shapes cannot finish inside the "
        "benchmark timeout"
    ),
)
@pytest.mark.log_normal
def test_log_normal():
    if vendor_name == "ascend":
        torch_op = None
    else:
        torch_op = torch.ops.aten.log_normal
    bench = base.GenericBenchmark(
        op_name="log_normal",
        torch_op=torch_op,
        gems_op=flag_gems.log_normal,
        input_fn=base.unary_input_fn,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
