import pytest
import torch

import flag_gems

from . import consts
from .test_linalg_cross import LinalgCrossBenchmark


@pytest.mark.linalg_cross_backward
def test_linalg_cross_backward():
    # ``torch.linalg.cross`` has no standalone ATen backward kernel, so the
    # backward is benchmarked through the autograd path of the FlagGems forward
    # wrapper.  The harness runs the forward once, then times
    # ``torch.autograd.grad`` over that retained graph (including autograd
    # dispatch overhead), for both the native PyTorch baseline and the GEMS
    # candidate.
    bench = LinalgCrossBenchmark(
        op_name="linalg_cross_backward",
        torch_op=torch.linalg.cross,
        gems_op=flag_gems.linalg_cross,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
