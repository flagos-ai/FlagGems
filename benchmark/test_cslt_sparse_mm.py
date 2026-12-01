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

The Triton implementation decodes the 2:4 compressed blob and runs a dense
matmul. The inputs are packed here from an exact 2:4 matrix instead of calling
``torch._cslt_compress``, so the workload keeps the same shape and decode work
without needing cuSPARSELt: the native ``torch._cslt_sparse_mm`` baseline is
skipped on vendors without cuSPARSELt and only the Triton latency is reported.
Vendors that do have cuSPARSELt keep the original native-vs-Triton comparison.
"""

import pytest
import torch

import flag_gems

from . import base

# cuSPARSELt sparse MM shapes (M, K, N)
CSLT_SPARSE_MM_SHAPES = [
    (64, 128, 64),
    (128, 256, 128),
    (256, 512, 256),
    (512, 1024, 512),
]

IS_ENFLAME = flag_gems.vendor_name == "enflame"


def _make_2to4_with_pattern(M, K, dtype, device):
    """Build a 2:4 matrix and return it with the kept columns of every group."""
    a = torch.randn(M, K, dtype=dtype, device=device).view(M, K // 4, 4)
    # The kept columns are stored ascending (p < q) so the packed value order is
    # deterministic even when two magnitudes tie.
    kept = a.abs().argsort(dim=-1)[..., 2:].sort(dim=-1).values
    mask = torch.zeros_like(a)
    mask.scatter_(-1, kept, 1.0)
    return (a * mask).view(M, K).contiguous(), kept


def _compress_2to4(dense_A, kept):
    """Pack a 2:4 matrix into the ``[values | metadata]`` blob layout.

    This mirrors the decode step of the Triton implementation: the values
    section holds the two nonzeros of every 4-column group in row-major order
    and each group's ``idx0 | idx1 << 2`` nibble lands at the tile-swizzled
    nibble slot the kernel reads.
    """
    M, K = dense_A.shape
    groups = K // 4
    a4 = dense_A.view(M, groups, 4)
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
    # 4 nibbles per uint16 word, then reinterpret as the compressed dtype so the
    # decoder's uint16 view reads the same words back.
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
            A_sparse, kept = _make_2to4_with_pattern(M, K, cur_dtype, self.device)
            compressed_A = _compress_2to4(A_sparse, kept)
            B = torch.randn(K, N, dtype=cur_dtype, device=self.device)
            yield compressed_A, B


# Vendors with a Hopper-class cuSPARSELt keep the native comparison; Enflame GCU
# has no cuSPARSELt, so it runs the packed-blob workload instead of skipping the
# whole file. Any other vendor keeps the original skip.
@pytest.mark.skipif(
    (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9)
    and not IS_ENFLAME,
    reason=(
        "the Triton _cslt_sparse_mm decoder models the Hopper cuSPARSELt "
        "metadata layout; unsupported on this architecture"
    ),
)
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "cuSPARSELt is unavailable on GCU, so the native torch._cslt_sparse_mm "
        "baseline cannot be timed and only the Triton latency is reported"
    ),
)
@pytest.mark.cslt_sparse_mm
def test_cslt_sparse_mm_perf():
    """Benchmark native cuSPARSELt vs the FlagGems Triton _cslt_sparse_mm."""
    bench = CsltSparseMMBenchmark(
        op_name="cslt_sparse_mm",
        torch_op=torch._cslt_sparse_mm,
        gems_op=getattr(flag_gems, "_cslt_sparse_mm", None),
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
