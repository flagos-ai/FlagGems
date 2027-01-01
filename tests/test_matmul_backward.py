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

# (self_shape, other_shape) pairs covering the matmul broadcasting rules:
# 2D x 2D, batched (bmm), 1D vectors, and broadcasted batch dims.
MATMUL_SHAPES = [
    ((16, 32), (32, 24)),
    ((64, 128), (128, 64)),
    ((4, 16, 32), (4, 32, 24)),
    ((8, 32, 64), (8, 64, 16)),
    ((2, 3, 16, 32), (2, 3, 32, 24)),
    ((32,), (32,)),  # dot -> scalar
    ((32,), (32, 24)),  # vec @ mat
    ((16, 32), (32,)),  # mat @ vec
    ((4, 16, 32), (32, 24)),  # batched @ 2D
    ((16, 32), (4, 32, 24)),  # 2D @ batched
    ((5, 1, 16, 32), (1, 3, 32, 24)),  # broadcast batch dims
]


def _reference_grads(self_t, other_t, grad_t):
    self_t = self_t.detach().requires_grad_(True)
    other_t = other_t.detach().requires_grad_(True)
    out = torch.matmul(self_t, other_t)
    gs, go = torch.autograd.grad(out, [self_t, other_t], grad_t)
    return gs, go


@pytest.mark.matmul_backward
@pytest.mark.parametrize("self_shape, other_shape", MATMUL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_backward(self_shape, other_shape, dtype):
    self_t = torch.randn(self_shape, dtype=dtype, device=flag_gems.device)
    other_t = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    out = torch.matmul(self_t, other_t)
    grad = torch.randn_like(out)

    ref_self = utils.to_reference(self_t, True)
    ref_other = utils.to_reference(other_t, True)
    ref_grad = utils.to_reference(grad, True)
    ref_gs, ref_go = _reference_grads(ref_self, ref_other, ref_grad)

    res_gs, res_go = flag_gems.matmul_backward(grad, self_t, other_t, [True, True])

    utils.gems_assert_close(res_gs, ref_gs, dtype, reduce_dim=self_t.shape[-1])
    utils.gems_assert_close(res_go, ref_go, dtype, reduce_dim=self_t.shape[-1])


@pytest.mark.matmul_backward
@pytest.mark.parametrize("self_shape, other_shape", MATMUL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_backward_self_only(self_shape, other_shape, dtype):
    """output_mask = (True, False): only grad_self is computed."""
    self_t = torch.randn(self_shape, dtype=dtype, device=flag_gems.device)
    other_t = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    out = torch.matmul(self_t, other_t)
    grad = torch.randn_like(out)

    ref_self = utils.to_reference(self_t, True)
    ref_other = utils.to_reference(other_t, True)
    ref_grad = utils.to_reference(grad, True)
    ref_gs, _ = _reference_grads(ref_self, ref_other, ref_grad)

    res_gs, res_go = flag_gems.matmul_backward(grad, self_t, other_t, [True, False])

    assert res_go is None
    utils.gems_assert_close(res_gs, ref_gs, dtype, reduce_dim=self_t.shape[-1])


@pytest.mark.matmul_backward
@pytest.mark.parametrize("self_shape, other_shape", MATMUL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_backward_other_only(self_shape, other_shape, dtype):
    """output_mask = (False, True): only grad_other is computed."""
    self_t = torch.randn(self_shape, dtype=dtype, device=flag_gems.device)
    other_t = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    out = torch.matmul(self_t, other_t)
    grad = torch.randn_like(out)

    ref_self = utils.to_reference(self_t, True)
    ref_other = utils.to_reference(other_t, True)
    ref_grad = utils.to_reference(grad, True)
    _, ref_go = _reference_grads(ref_self, ref_other, ref_grad)

    res_gs, res_go = flag_gems.matmul_backward(grad, self_t, other_t, [False, True])

    assert res_gs is None
    utils.gems_assert_close(res_go, ref_go, dtype, reduce_dim=self_t.shape[-1])


# Tile-aligned 2-D cases covering the kunlunxin fast path in
# _kunlunxin.ops.matmul_backward: both GEMMs need extents divisible by the
# block sizes selected in _block_config (128 or 256).
KUNLUNXIN_TILE_ALIGNED_SHAPES = [
    ((256, 256), (256, 256)),
    ((512, 1024), (1024, 512)),
    ((256, 512), (512, 512)),
]
KUNLUNXIN_FAST_PATH_DTYPES = [torch.float16, torch.float32]
KUNLUNXIN_OUTPUT_MASKS = [
    [True, True],
    [True, False],
    [False, True],
]


@pytest.mark.matmul_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="kunlunxin tile-aligned fast path",
)
@pytest.mark.parametrize("output_mask", KUNLUNXIN_OUTPUT_MASKS)
@pytest.mark.parametrize("self_shape, other_shape", KUNLUNXIN_TILE_ALIGNED_SHAPES)
@pytest.mark.parametrize("dtype", KUNLUNXIN_FAST_PATH_DTYPES)
def test_matmul_backward_kunlunxin_tile_aligned(
    self_shape, other_shape, dtype, output_mask
):
    """Tile-aligned 2-D fp16/fp32 cases exercising the kunlunxin fast path."""
    self_t = torch.randn(self_shape, dtype=dtype, device=flag_gems.device)
    other_t = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    out = torch.matmul(self_t, other_t)
    grad = torch.randn_like(out)

    ref_self = utils.to_reference(self_t, True)
    ref_other = utils.to_reference(other_t, True)
    ref_grad = utils.to_reference(grad, True)
    ref_gs, ref_go = _reference_grads(ref_self, ref_other, ref_grad)

    res_gs, res_go = flag_gems.matmul_backward(grad, self_t, other_t, output_mask)

    if output_mask[0]:
        assert res_gs is not None
        utils.gems_assert_close(res_gs, ref_gs, dtype, reduce_dim=self_t.shape[-1])
    else:
        assert res_gs is None
    if output_mask[1]:
        assert res_go is not None
        utils.gems_assert_close(res_go, ref_go, dtype, reduce_dim=self_t.shape[-1])
    else:
        assert res_go is None


@pytest.mark.matmul_backward
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="KLX fast path")
def test_klx_matmul_backward_mismatched_gradient():
    x = torch.empty((256, 256), device=flag_gems.device)
    grad = torch.empty((256, 128), device=x.device)
    with pytest.raises(RuntimeError, match="incompatible matrix or gradient shape"):
        flag_gems.matmul_backward(grad, x, x, [True, False])
