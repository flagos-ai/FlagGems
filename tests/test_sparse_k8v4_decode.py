import pytest
import torch

import flag_gems
from flag_gems.runtime.backend._iluvatar.deprecated.sparse_k8v4_decode import (
    select_decode_pages,
)


@pytest.mark.skipif(flag_gems.vendor_name != "iluvatar", reason="requires Iluvatar")
def test_sparse_k8v4_mixed_lengths():
    page_count = 513
    device = flag_gems.device
    table = torch.arange(page_count, dtype=torch.int32, device=device)
    table = table.flip(0).expand(3, -1).contiguous()
    lengths = torch.tensor([8193, 4097, 0], dtype=torch.int32, device=device)
    query = torch.ones((3, 16, 128), dtype=torch.bfloat16, device=device)
    key = torch.zeros((page_count, 16, 2, 128), dtype=torch.int8, device=device)
    key[:, 8, :, 0] = 1
    scales = torch.full(
        (page_count, 16, 2), 0x40003F80, dtype=torch.int32, device=device
    )
    scales[table[0, 4:8].long(), 8] = 0x3F804000

    sparse_lengths, sparse_table = select_decode_pages(
        query, key, scales, lengths, table, keep_history=64
    )

    torch.testing.assert_close(
        sparse_lengths.cpu(), torch.tensor([5121, 4097, 0], dtype=torch.int32)
    )
    dense_table = table.cpu()
    expected_pages = torch.cat((dense_table[0, :8], dense_table[0, 200:513]))
    torch.testing.assert_close(sparse_table[0, :321].cpu(), expected_pages)
    torch.testing.assert_close(sparse_table[1, :257].cpu(), dense_table[1, :257])
