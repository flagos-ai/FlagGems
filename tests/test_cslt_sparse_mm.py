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

The operator consumes the ``[values | metadata]`` blob produced by
``torch._cslt_compress``, so two kinds of cases are exercised:

* native-blob cases: the reference is ``torch._cslt_sparse_mm`` itself, which
  needs a CUDA device with cuSPARSELt and the compressed swizzle the decoder
  models (compute capability 9.x). They skip everywhere else.
* packed-blob cases: the blob is packed here from an exact 2:4 matrix with the
  same swizzle the decoder reads and the reference is the dense matmul of that
  matrix. They need no cuSPARSELt, so the Triton decode plus matmul stays
  covered on Enflame GCU, where cuSPARSELt is unavailable.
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

# The native-blob cases compare against torch._cslt_sparse_mm, which needs a
# Hopper device with cuSPARSELt and cannot move its reference to the CPU. This
# is the union of the three conditions the module used to skip on, applied per
# test so the packed-blob cases keep running where the native reference cannot.
native_blob_skip = pytest.mark.skipif(
    utils.TO_CPU or not ARCH_SUPPORTED,
    reason=(
        "the native cuSPARSELt reference needs a Hopper device with cuSPARSELt "
        "and runs on the device, not on the CPU"
    ),
)

# FlagGems vendor this backend runs as. The packed-blob cases exist to cover the
# backend whose device has no cuSPARSELt, so they stay scoped to it: every other
# vendor keeps exactly the native-blob coverage it had before.
IS_ENFLAME = flag_gems.vendor_name == "enflame"

packed_blob_only = pytest.mark.skipif(
    not IS_ENFLAME,
    reason=(
        "packed-blob coverage is enabled on Enflame GCU, where cuSPARSELt is "
        "unavailable; other vendors keep the native cuSPARSELt cases"
    ),
)


def _make_2to4(M, K, dtype, device):
    """Build an M x K matrix with an exact 2:4 sparsity pattern."""
    a = torch.randn(M, K, dtype=dtype, device=device).view(M, K // 4, 4)
    # keep the 2 largest-magnitude of every group of 4, zero the other 2.
    idx = a.abs().argsort(dim=-1)
    mask = torch.zeros_like(a)
    mask.scatter_(-1, idx[..., 2:], 1.0)
    return (a * mask).view(M, K).contiguous()


@pytest.mark.cslt_sparse_mm
@native_blob_skip
@pytest.mark.parametrize("shape", [(32, 64, 16), (64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
    compressed_A = torch._cslt_compress(A)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    ref_compressed_A = utils.to_reference(compressed_A)
    ref_B = utils.to_reference(B)
    ref_out = torch._cslt_sparse_mm(ref_compressed_A, ref_B)
    res_out = flag_gems._cslt_sparse_mm(compressed_A, B)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cslt_sparse_mm
@native_blob_skip
@pytest.mark.parametrize("shape", [(64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_accuracy_cslt_sparse_mm_with_alpha(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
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
@native_blob_skip
@pytest.mark.parametrize("shape", [(64, 128, 32)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm_transpose(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A = _make_2to4(M, K, dtype, dev)
    compressed_A = torch._cslt_compress(A)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    ref_compressed_A = utils.to_reference(compressed_A)
    ref_B = utils.to_reference(B)
    ref_out = torch._cslt_sparse_mm(ref_compressed_A, ref_B, transpose_result=True)
    res_out = flag_gems._cslt_sparse_mm(compressed_A, B, transpose_result=True)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)


def _make_2to4_with_pattern(M, K, dtype, device):
    """Build a 2:4 matrix and return it with the kept columns of every group."""
    a = torch.randn(M, K, dtype=dtype, device=device).view(M, K // 4, 4)
    # The kept columns are stored ascending (p < q) so the value order below is
    # deterministic even when two magnitudes tie.
    kept = a.abs().argsort(dim=-1)[..., 2:].sort(dim=-1).values
    mask = torch.zeros_like(a)
    mask.scatter_(-1, kept, 1.0)
    return (a * mask).view(M, K).contiguous(), kept


def _compress_2to4(dense_A, kept):
    """Pack a 2:4 matrix into the ``[values | metadata]`` blob layout.

    This is the inverse of the decode step in the Triton implementation, so it
    produces a cuSPARSELt-shaped blob without cuSPARSELt: the values section
    holds the two nonzeros of every 4-column group in row-major order, and each
    group's ``idx0 | idx1 << 2`` nibble is written at the nibble slot the decode
    kernel reads (same tile swizzle as the kernel).
    """
    M, K = dense_A.shape
    groups = K // 4
    a4 = dense_A.view(M, groups, 4)
    idx0 = kept[..., 0]
    idx1 = kept[..., 1]
    v0 = a4.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)
    v1 = a4.gather(-1, idx1.unsqueeze(-1)).squeeze(-1)
    values = torch.stack([v0, v1], dim=-1).reshape(M, groups * 2)

    # Nibble slot of every (row, group); mirrors the decode kernel so the blob
    # decodes back to dense_A on any device.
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
    # Pack 4 nibbles per uint16 word, then reinterpret as the compressed dtype
    # so the decoder's uint16 view reads the same words back.
    weights = torch.tensor([1, 16, 256, 4096], dtype=torch.int64, device=dense_A.device)
    words = (nibbles.view(-1, 4) * weights).sum(-1).to(torch.uint16)
    meta = words.view(dense_A.dtype)
    return torch.cat([values.reshape(-1), meta.reshape(-1)]).reshape(M, -1)


# The packed-blob cases need no cuSPARSELt: the blob is packed from an exact
# 2:4 matrix and the reference is that matrix's dense matmul, which keeps the
# Triton decoder and matmul covered where the native reference is unavailable.
@pytest.mark.cslt_sparse_mm
@packed_blob_only
@pytest.mark.parametrize("shape", [(32, 64, 16), (64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm_packed_blob(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A, kept = _make_2to4_with_pattern(M, K, dtype, dev)
    compressed_A = _compress_2to4(A, kept)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    res_out = flag_gems._cslt_sparse_mm(compressed_A, B)
    # Dense matmul of the known 2:4 matrix in fp32, cast back to the input dtype.
    ref_out = (A.float() @ B.float()).to(dtype)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cslt_sparse_mm
@packed_blob_only
@pytest.mark.parametrize("shape", [(64, 128, 32), (128, 256, 64)])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_accuracy_cslt_sparse_mm_packed_blob_with_alpha(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A, kept = _make_2to4_with_pattern(M, K, dtype, dev)
    compressed_A = _compress_2to4(A, kept)
    B = torch.randn(K, N, dtype=dtype, device=dev)
    alpha = torch.tensor(2.0, dtype=dtype, device=dev)

    res_out = flag_gems._cslt_sparse_mm(compressed_A, B, alpha=alpha)
    ref_out = ((A.float() @ B.float()) * 2.0).to(dtype)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cslt_sparse_mm
@packed_blob_only
@pytest.mark.parametrize("shape", [(64, 128, 32)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_cslt_sparse_mm_packed_blob_transpose(shape, dtype):
    M, K, N = shape
    dev = flag_gems.device
    A, kept = _make_2to4_with_pattern(M, K, dtype, dev)
    compressed_A = _compress_2to4(A, kept)
    B = torch.randn(K, N, dtype=dtype, device=dev)

    res_out = flag_gems._cslt_sparse_mm(compressed_A, B, transpose_result=True)
    ref_out = (A.float() @ B.float()).to(dtype).t().contiguous()

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)
