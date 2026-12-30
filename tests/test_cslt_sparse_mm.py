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

"""Accuracy tests for the Triton ``_cslt_sparse_mm`` implementation.

The cuSPARSELt compressed format is produced by ``torch._cslt_compress``,
which only runs on CUDA, so the reference is the native CUDA op rather than a
CPU path. The FlagGems Triton implementation decodes the compressed blob and
runs a dense matmul; results are compared against ``torch._cslt_sparse_mm``.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

CSLT_AVAILABLE = (
    torch.cuda.is_available()
    and hasattr(torch, "_cslt_compress")
    and getattr(torch.backends, "cusparselt", None) is not None
    and torch.backends.cusparselt.is_available()
)

# The cuSPARSELt compressed layout is vendor internal and differs per GPU
# architecture, so only exercise the decoder where its swizzle is known to be
# correct.
ARCH_SUPPORTED = CSLT_AVAILABLE and torch.cuda.get_device_capability()[0] == 9

pytestmark = [
    pytest.mark.skipif(
        utils.TO_CPU,
        reason="_cslt_sparse_mm has no CPU reference implementation",
    ),
    pytest.mark.skipif(
        not CSLT_AVAILABLE and flag_gems.vendor_name != "enflame",
        reason="cuSPARSELt not available on this device",
    ),
    pytest.mark.skipif(
        CSLT_AVAILABLE and not ARCH_SUPPORTED,
        reason=(
            "the Triton _cslt_sparse_mm decoder models the Hopper cuSPARSELt "
            "metadata layout; unsupported on this architecture"
        ),
    ),
]


def _make_2to4(M, K, dtype, device):
    """Build an M x K matrix with an exact 2:4 sparsity pattern."""
    a = torch.randn(M, K, dtype=dtype, device=device).view(M, K // 4, 4)
    # keep the 2 largest-magnitude of every group of 4, zero the other 2.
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


def _enflame_case(A, B, alpha=None, transpose_result=False):
    compressed_A = _pack_2to4(A)
    res_out = flag_gems._cslt_sparse_mm(
        compressed_A, B, alpha=alpha, transpose_result=transpose_result
    )
    ref_out = A.float() @ B.float()
    if alpha is not None:
        ref_out = ref_out * float(alpha)
    ref_out = ref_out.to(A.dtype)
    if transpose_result:
        ref_out = ref_out.t().contiguous()
    return res_out, ref_out


@pytest.mark.cslt_sparse_mm
@pytest.mark.parametrize("shape", [(32, 64, 16), (64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
    if flag_gems.vendor_name == "enflame":
        B = torch.randn(K, N, dtype=dtype, device=dev)
        res_out, ref_out = _enflame_case(A, B)
        utils.gems_assert_close(res_out, ref_out, dtype)
        return
    compressed_A = torch._cslt_compress(A)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    ref_compressed_A = utils.to_reference(compressed_A)
    ref_B = utils.to_reference(B)
    ref_out = torch._cslt_sparse_mm(ref_compressed_A, ref_B)
    res_out = flag_gems._cslt_sparse_mm(compressed_A, B)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cslt_sparse_mm
@pytest.mark.parametrize("shape", [(64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_accuracy_cslt_sparse_mm_with_alpha(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
    if flag_gems.vendor_name == "enflame":
        B = torch.randn(K, N, dtype=dtype, device=dev)
        alpha = torch.tensor(2.0, dtype=dtype, device=dev)
        res_out, ref_out = _enflame_case(A, B, alpha=alpha)
        utils.gems_assert_close(res_out, ref_out, dtype)
        return
    compressed_A = torch._cslt_compress(A)
    B = torch.randn(K, N, dtype=dtype, device=dev)
    alpha = torch.tensor(2.0, dtype=dtype, device=dev)

    ref_compressed_A = utils.to_reference(compressed_A)
    ref_B = utils.to_reference(B)
    ref_alpha = utils.to_reference(alpha)
    ref_out = torch._cslt_sparse_mm(ref_compressed_A, ref_B, alpha=ref_alpha)
    res_out = flag_gems._cslt_sparse_mm(compressed_A, B, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cslt_sparse_mm
@pytest.mark.parametrize("shape", [(64, 128, 32)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm_transpose(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
    if flag_gems.vendor_name == "enflame":
        B = torch.randn(K, N, dtype=dtype, device=dev)
        res_out, ref_out = _enflame_case(A, B, transpose_result=True)
        assert res_out.shape == ref_out.shape
        utils.gems_assert_close(res_out, ref_out, dtype)
        return
    compressed_A = torch._cslt_compress(A)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    ref_compressed_A = utils.to_reference(compressed_A)
    ref_B = utils.to_reference(B)
    ref_out = torch._cslt_sparse_mm(ref_compressed_A, ref_B, transpose_result=True)
    res_out = flag_gems._cslt_sparse_mm(compressed_A, B, transpose_result=True)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)
