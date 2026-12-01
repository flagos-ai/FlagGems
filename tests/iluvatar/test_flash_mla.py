import torch
import pytest
from flag_gems.ops.iluvatar import flash_mla

@pytest.mark.iluvatar
def test_flash_mla():
    torch.manual_seed(0)
    q = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    k = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    v = torch.randn(1024, 128, device="iluvatar", dtype=torch.float16)
    block_table = torch.arange(1024, device="iluvatar", dtype=torch.int32)
    seq_len = torch.tensor([1024], device="iluvatar", dtype=torch.int32)
    scale = 1.0 / (128 ** 0.5)
    out = flash_mla(q, k, v, block_table, seq_len, scale)
    assert out.shape == q.shape
