import pytest
import torch

import flag_gems

from . import base


# TODO: Reference GitHub issue for multi-backend support
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "thead", "enflame", "kunlunxin"),
    reason="Only nvidia, thead, enflame and kunlunxin backends support this op",
)
@pytest.mark.special_shifted_chebyshev_polynomial_w
def test_special_shifted_chebyshev_polynomial_w():
    bench = base.BinaryPointwiseBenchmark(
        op_name="special_shifted_chebyshev_polynomial_w",
        torch_op=torch.special.shifted_chebyshev_polynomial_w,
        # PyTorch reference only supports float32 for this operator
        dtypes=[torch.float32],
    )
    bench.run()
