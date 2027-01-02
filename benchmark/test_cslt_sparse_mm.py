# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Benchmark for the _cslt_sparse_mm operator.

Compares the native cuSPARSELt implementation (``torch._cslt_sparse_mm``)
against the FlagGems Triton implementation, which decodes the 2:4 compressed
blob and runs a dense matmul. The gems path is exercised automatically by the
benchmark harness via ``flag_gems.use_gems()``.
"""

import pytest
import torch

import flag_gems

from . import base
from .conftest import Config

# cuSPARSELt sparse MM shapes (M, K, N)
CSLT_SPARSE_MM_SHAPES = [
    (64, 128, 64),
    (128, 256, 128),
    (256, 512, 256),
    (512, 1024, 512),
]


def _make_2to4(M, K, dtype, device):
    """Build an M x K matrix with an exact 2:4 sparsity pattern."""
    a = torch.randn(M, K, dtype=dtype, device=device).view(M, K // 4, 4)
    idx = a.abs().argsort(dim=-1)
    mask = torch.zeros_like(a)
    mask.scatter_(-1, idx[..., 2:], 1.0)
    return (a * mask).view(M, K).contiguous()


def _pack_2to4(dense_A):
    """Pack a 2:4 matrix into the cuSPARSELt blob; GCU has no _cslt_compress."""
    M, K = dense_A.shape
    groups = K // 4
    a4 = dense_A.view(M, groups, 4)
    kept = a4.abs().argsort(dim=-1)[..., 2:].sort(dim=-1).values
    idx0 = kept[..., 0]
    idx1 = kept[..., 1]
    v0 = a4.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)
    v1 = a4.gather(-1, idx1.unsqueeze(-1)).squeeze(-1)
    values = torch.stack([v0, v1], dim=-1).reshape(M, groups * 2)

    rows = torch.arange(M, device=dense_A.device).view(M, 1)
    goff = torch.arange(groups, device=dense_A.device).view(1, groups)
    k_tiles = (groups + 7) // 8
    rt = rows // 32
    ri = rows % 32
    gt = goff // 8
    gi = goff % 8
    col = (gi % 4) * 4 + torch.where(gi >= 4, 2, 0)
    within = (ri % 8) * 16 + ((ri // 8) % 2) + ((ri // 8) // 2) * 128 + col
    tile_base = (rt % 2) * 256 + gt * 512 + (rt // 2) * (k_tiles * 512)
    nib_idx = (tile_base + within).reshape(-1)

    nib = (idx0.to(torch.int64) | (idx1.to(torch.int64) << 2)).reshape(-1)
    num_nibbles = (int(nib_idx.max().item()) + 1 + 3) // 4 * 4
    nibbles = torch.zeros(num_nibbles, dtype=torch.int64, device=dense_A.device)
    nibbles[nib_idx] = nib
    weights = torch.tensor([1, 16, 256, 4096], dtype=torch.int64, device=dense_A.device)
    words = (nibbles.view(-1, 4) * weights).sum(-1).to(torch.uint16)
    meta = words.view(dense_A.dtype)
    return torch.cat([values.reshape(-1), meta.reshape(-1)]).reshape(M, -1)


class CsltSparseMMBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = CSLT_SPARSE_MM_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            M, K, N = shape
            A_sparse = _make_2to4(M, K, cur_dtype, self.device)
            if flag_gems.vendor_name == "enflame":
                compressed_A = _pack_2to4(A_sparse)
            else:
                compressed_A = torch._cslt_compress(A_sparse)
            B = torch.randn(K, N, dtype=cur_dtype, device=self.device)
            yield compressed_A, B

    def _measure_input(self, input, case_id=None, dtype=None):
        if flag_gems.vendor_name == "enflame":
            Config.skip_native = True
            Config.native_baseline_skip_reason = (
                "cuSPARSELt is unavailable on GCU, so the native "
                "torch._cslt_sparse_mm baseline cannot be timed"
            )
        return super()._measure_input(input, case_id=case_id, dtype=dtype)


@pytest.mark.skipif(
    (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9)
    and flag_gems.vendor_name != "enflame",
    reason=(
        "the Triton _cslt_sparse_mm decoder models the Hopper cuSPARSELt "
        "metadata layout; unsupported on this architecture"
    ),
)
@pytest.mark.cslt_sparse_mm
def test_cslt_sparse_mm_perf():
    """Benchmark native cuSPARSELt vs the FlagGems Triton _cslt_sparse_mm."""
    bench = CsltSparseMMBenchmark(
        op_name="cslt_sparse_mm",
        torch_op=torch._cslt_sparse_mm,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
