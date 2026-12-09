import pytest
import torch

import flag_gems

from . import base


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame", reason="enflame dose not support fp64"
)
@pytest.mark.float_power_
def test_float_power_():
    bench = base.BinaryPointwiseBenchmark(
        op_name="float_power_",
        torch_op=base.torch_reference(
            lambda a, b: torch.float_power(a.to(torch.float64), b.to(torch.float64)).to(
                a.dtype
            )
        ),
        # float_power_ reference: PyTorch's implementation is broken for non-float64,
        # so we use a custom reference that computes the expected result
        # (compute in float64 then convert back to input dtype)
        # Skip bfloat16 as it causes issues with .to(torch.float64)
        dtypes=[torch.float16, torch.float32],
        is_inplace=True,
    )
    bench.run()
