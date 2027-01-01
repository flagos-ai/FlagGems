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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

EMBEDDING_RENORM_SHAPES = (
    [(50, 64), (128, 256)]
    if QUICK_MODE
    else [(20, 32), (50, 64), (128, 256), (256, 512), (1024, 128)]
)
# ATen's CUDA embedding_renorm_ only agrees with the true p-norm for
# norm_type in {1, 2} (p=2 is nn.Embedding's default); other orders diverge
# from the CPU reference, so we validate the reliable, in-use cases.
EMBEDDING_RENORM_NORM_TYPE_LIST = [2.0] if QUICK_MODE else [1.0, 2.0]
EMBEDDING_RENORM_MAX_NORM_LIST = [1.0] if QUICK_MODE else [0.5, 1.0, 2.0]


@pytest.mark.embedding_renorm_
@pytest.mark.parametrize("shape", EMBEDDING_RENORM_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("norm_type", EMBEDDING_RENORM_NORM_TYPE_LIST)
@pytest.mark.parametrize("max_norm", EMBEDDING_RENORM_MAX_NORM_LIST)
def test_embedding_renorm_(shape, dtype, norm_type, max_norm):
    num_embeddings, embedding_dim = shape
    # Scale rows up so a good fraction exceed max_norm and get renormalized.
    inp = torch.randn(
        num_embeddings, embedding_dim, dtype=dtype, device=flag_gems.device
    )
    inp = inp * 1.5
    # Repeated indices exercise the dedup path; cover a subset of the rows.
    num_indices = max(1, num_embeddings // 2)
    indices = torch.randint(
        0, num_embeddings, (num_indices,), dtype=torch.long, device=flag_gems.device
    )

    if flag_gems.vendor_name == "kunlunxin":
        # P800 has no native embedding_renorm_. Use CPU opmath precision for
        # the norm reduction, with the same tolerance for the result dtype.
        ref_inp = inp.detach().to("cpu", copy=True)
        if dtype in (torch.float16, torch.bfloat16):
            ref_inp = ref_inp.float()
        ref_indices = indices.cpu()
    else:
        ref_inp = utils.to_reference(inp.clone(), True)
        ref_indices = utils.to_reference(indices)
    ref_out = torch.ops.aten.embedding_renorm_(
        ref_inp, ref_indices, max_norm, norm_type
    )
    res_out = flag_gems.embedding_renorm_(inp, indices, max_norm, norm_type)

    # embedding_renorm_ is in-place: validate both the returned handle and the
    # mutated input tensor against the reference.
    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.embedding_renorm_
def test_embedding_renorm_kunlunxin_requires_grad():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("KLX vendor override autograd bridge regression test")
    torch.manual_seed(0)
    num_embeddings, embedding_dim = 128, 256
    weight = torch.randn(
        num_embeddings, embedding_dim, dtype=torch.float32, device=flag_gems.device
    )
    weight = (weight * 1.5).requires_grad_(True)
    indices = torch.randint(
        0,
        num_embeddings,
        (num_embeddings // 2,),
        dtype=torch.long,
        device=flag_gems.device,
    )

    out = flag_gems.embedding_renorm_(weight, indices, 1.0, 2.0)
    assert out.grad_fn is not None
    assert "EmbeddingRenormFunction" in type(out.grad_fn).__name__

    grad_output = torch.randn(
        num_embeddings, embedding_dim, dtype=torch.float32, device=flag_gems.device
    )
    (grad_weight,) = torch.autograd.grad(out, weight, grad_output)
    assert grad_weight.shape == weight.shape
    assert torch.isfinite(grad_weight).all()


@pytest.mark.embedding_renorm_
def test_embedding_renorm_kunlunxin_strided_indices():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("KLX vendor override index-stride regression test")
    torch.manual_seed(0)
    weight = torch.randn(16, 4, dtype=torch.float32, device=flag_gems.device) * 1.5
    # Logical indices are [0, 2]; storage 99 must not be read by the dense path.
    indices = torch.tensor([0, 99, 2, 99], dtype=torch.long, device=flag_gems.device)[
        ::2
    ]
    ref_weight = weight.detach().cpu().clone()
    torch.ops.aten.embedding_renorm_(ref_weight, indices.cpu(), 1.0, 2.0)

    out = flag_gems.embedding_renorm_(weight, indices, 1.0, 2.0)
    assert out.data_ptr() == weight.data_ptr()
    utils.gems_assert_close(out, ref_weight, torch.float32)
    utils.gems_assert_close(weight, ref_weight, torch.float32)


@pytest.mark.embedding_renorm_
def test_embedding_renorm_kunlunxin_index_bounds():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("KLX vendor override index-bounds regression test")
    torch.manual_seed(1)
    weight = torch.randn(16, 4, dtype=torch.float32, device=flag_gems.device) * 1.5
    indices = torch.tensor([0, -1, -16, 15], dtype=torch.long, device=flag_gems.device)
    ref_weight = weight.detach().cpu().clone()
    torch.ops.aten.embedding_renorm_(ref_weight, indices.cpu(), 1.0, 2.0)

    flag_gems.embedding_renorm_(weight, indices, 1.0, 2.0)
    utils.gems_assert_close(weight, ref_weight, torch.float32)

    for bad_idx in (16, -17, 99):
        untouched = weight.detach().clone()
        with pytest.raises(IndexError):
            flag_gems.embedding_renorm_(
                weight,
                torch.tensor([0, bad_idx], dtype=torch.long, device=flag_gems.device),
                1.0,
                2.0,
            )
        assert torch.equal(weight, untouched)


def test_embedding_renorm_log(caplog):
    inp = torch.randn(32, 64, dtype=torch.float32, device=flag_gems.device) * 1.5
    indices = torch.randint(0, 32, (16,), dtype=torch.long, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)
    ref_indices = utils.to_reference(indices)
    ref_out = torch.ops.aten.embedding_renorm_(ref_inp, ref_indices, 1.0, 2.0)

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.embedding_renorm_)
    ):
        res_out = flag_gems.embedding_renorm_(inp, indices, 1.0, 2.0)

    assert (
        f"{utils.gems_log_prefix(flag_gems.embedding_renorm_)} EMBEDDING_RENORM_"
        in caplog.text
    )
    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.embedding_renorm_
@pytest.mark.parametrize(
    "case",
    [
        "empty_indices",
        "heavy_duplicates",
        "odd_dim",
        "wide_dim",
        "sparse_indices",
        "indices_2d_int32",
        "special_unindexed",
    ],
)
def test_embedding_renorm_edge_cases(case):
    dtype = torch.float32
    if case == "empty_indices":
        if flag_gems.vendor_name != "ascend":
            pytest.skip(
                "ATen CUDA embedding_renorm_ raises invalid argument on empty indices"
            )
        inp = torch.randn(32, 64, dtype=dtype, device=flag_gems.device) * 2.0
        indices = torch.empty((0,), dtype=torch.long, device=flag_gems.device)
    elif case == "heavy_duplicates":
        inp = torch.randn(64, 128, dtype=dtype, device=flag_gems.device) * 2.0
        indices = torch.tensor(
            [5, 5, 5, 17, 17, 5, 31, 17, 5], dtype=torch.long, device=flag_gems.device
        )
    elif case == "odd_dim":
        inp = torch.randn(128, 193, dtype=dtype, device=flag_gems.device) * 1.5
        indices = torch.randint(
            0, 128, (64,), dtype=torch.long, device=flag_gems.device
        )
    elif case == "wide_dim":
        inp = torch.randn(64, 2048, dtype=dtype, device=flag_gems.device) * 1.5
        indices = torch.randint(0, 64, (32,), dtype=torch.long, device=flag_gems.device)
    elif case == "sparse_indices":
        inp = torch.randn(4096, 128, dtype=dtype, device=flag_gems.device) * 1.5
        indices = torch.tensor(
            [0, 7, 1023, 4095, 7], dtype=torch.long, device=flag_gems.device
        )
    elif case == "indices_2d_int32":
        inp = torch.randn(128, 64, dtype=dtype, device=flag_gems.device) * 1.5
        indices = torch.randint(
            0, 128, (8, 8), dtype=torch.int32, device=flag_gems.device
        )
    else:
        inp = torch.randn(32, 64, dtype=dtype, device=flag_gems.device) * 2.0
        inp[0, 0] = float("nan")
        inp[1, 0] = float("inf")
        inp[2, 0] = -0.0
        indices = torch.tensor(
            [5, 10, 5, 15], dtype=torch.long, device=flag_gems.device
        )

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_indices = utils.to_reference(indices)
    ref_out = torch.ops.aten.embedding_renorm_(ref_inp, ref_indices, 1.0, 2.0)
    res_out = flag_gems.embedding_renorm_(inp, indices, 1.0, 2.0)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp, ref_inp, dtype, equal_nan=True)


@pytest.mark.embedding_renorm_
def test_embedding_renorm_negative_indices_and_rejects_out_of_range():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend vendor override index-bounds regression test")
    # Small table (general path) and dense table (2D pipelined path) both wrap
    # negative indices and reject out-of-range indices before mutating weight.
    # Evaluate the ATen reference on CPU because aclnnEmbeddingRenorm does not
    # accept negative indices on NPU.
    for shape, valid_idx, bad_indices in (
        ((2, 4), [-1, 0], (2, -3, 99)),
        ((16, 4), [0, -1, -16, 15], (16, -17, 99)),
    ):
        num_emb, dim = shape
        inp = (
            torch.arange(
                num_emb * dim, dtype=torch.float32, device=flag_gems.device
            ).reshape(num_emb, dim)
            + 1
        )
        indices = torch.tensor(valid_idx, dtype=torch.long, device=flag_gems.device)
        ref = inp.detach().cpu().clone()
        torch.ops.aten.embedding_renorm_(ref, indices.cpu(), 1.0, 2.0)
        result = flag_gems.embedding_renorm_(inp, indices, 1.0, 2.0)
        assert result is inp
        utils.gems_assert_close(result, ref, torch.float32)

        for bad_val in bad_indices:
            untouched = inp.detach().clone()
            bad = torch.tensor([0, bad_val], dtype=torch.long, device=flag_gems.device)
            with pytest.raises((IndexError, RuntimeError), match="out of range"):
                flag_gems.embedding_renorm_(inp, bad, 1.0, 2.0)
            assert torch.equal(inp, untouched)


@pytest.mark.embedding_renorm_
def test_embedding_renorm_backward_autograd_bridge_threshold():
    base = torch.randn((4, 8), dtype=torch.float32, device=flag_gems.device)
    weight = (base * 1.5).requires_grad_()
    indices = torch.tensor([0, 1, 3], dtype=torch.long, device=flag_gems.device)
    out = flag_gems.embedding_renorm_(weight, indices, 1.0, 2.0)
    assert "EmbeddingRenormFunction" in type(out.grad_fn).__name__
    out.sum().backward()
    assert weight.grad is not None
