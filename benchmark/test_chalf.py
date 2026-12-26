import pytest
import torch

from . import base, consts


@pytest.mark.skip_native(
    vendors=["ascend", "enflame"],
    reason=(
        "CANN aclnnInplaceCopy rejects DT_COMPLEX32 (161002) with no CPU "
        "fallback on Ascend, and torch_gcu has no PrivateUse1 kernel for "
        "aten::chalf on Enflame, so there is no native device baseline"
    ),
)
@pytest.mark.chalf
def test_chalf():
    bench = base.UnaryPointwiseBenchmark(
        op_name="chalf",
        torch_op=torch.Tensor.chalf,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
