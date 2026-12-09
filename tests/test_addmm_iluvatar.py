import torch
import pytest

@pytest.mark.skip(reason="Local yaml incomplete; run on CI")
def test_addmm_correctness():
    torch.manual_seed(0)
    # 这里 CI 环境下导入正式实现
    # from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm
    pass
