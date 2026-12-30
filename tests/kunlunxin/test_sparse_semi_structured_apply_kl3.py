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
import triton

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    (flag_gems.vendor_name != "kunlunxin" and flag_gems.vendor_name != "enflame")
    or (
        flag_gems.vendor_name == "kunlunxin"
        and triton.runtime.driver.active.get_current_target().arch != 3
    ),
    reason="requires Kunlunxin KL3 or enflame GCU400",
)

APPLY_DTYPES = [torch.float16, torch.bfloat16]
APPLY_CASES = [(32, 64), (64, 128), (128, 64)]


def _pack_reference(data, mask):
    a, b, c, d = data.reshape(data.shape[0], -1, 4).unbind(-1)
    p, q, r, s = mask.reshape(mask.shape[0], -1, 4).unbind(-1)
    left = torch.where(r & s, c, torch.where(p, a, torch.where(q, b, 0)))
    right = torch.where(s, d, torch.where(r, c, torch.where(p & q, b, 0)))
    return torch.stack((left, right), -1).flatten(1)


def _apply_reference(x, mask):
    x, mask = x.cpu(), mask.cpu()
    rows, cols = mask.shape[:2]
    shifts = torch.arange(8, dtype=torch.uint8, device="cpu")
    bits = ((mask.unsqueeze(-1) >> shifts) & 1).bool()
    # Each 8x8 tile contains four 4x4 quadrants in packed byte order.
    tiles = bits.reshape(rows, cols, 2, 2, 4, 4)
    keep = tiles.permute(0, 2, 4, 1, 3, 5).reshape(rows * 8, cols * 8)
    return _pack_reference(x, keep), _pack_reference(x.T, keep.T)


@pytest.mark.sparse_semi_structured_apply
@pytest.mark.parametrize("M,K", APPLY_CASES)
@pytest.mark.parametrize("dtype", APPLY_DTYPES)
def test_sparse_semi_structured_apply_kl3(M, K, dtype):
    x = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    thread_masks = torch.randint(
        0, 256, (M // 8, K // 8, 8), dtype=torch.uint8, device=flag_gems.device
    )
    ref0, ref1 = _apply_reference(x, thread_masks)
    res0, res1 = flag_gems._sparse_semi_structured_apply(x, thread_masks)
    assert res0.shape == ref0.shape
    assert res1.shape == ref1.shape
    # selection is pure 16-bit data movement, so results must be bit-exact
    utils.gems_assert_equal(res0, ref0)
    utils.gems_assert_equal(res1, ref1)


@pytest.mark.sparse_semi_structured_apply
def test_sparse_semi_structured_apply_dispatch_kl3(caplog):
    """Smoke-test the dispatcher path."""
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame implementation logs GEMS_ENFLAME_GCU400, but this case "
            "asserts the Kunlunxin KL3 log token"
        )
    x = torch.randn(32, 64, dtype=torch.float16, device=flag_gems.device)
    tm = torch.randint(0, 256, (4, 8, 8), dtype=torch.uint8, device=flag_gems.device)
    ref0, ref1 = _apply_reference(x, tm)
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(
            lib=library,
            include=["_sparse_semi_structured_apply"],
            registrar=flag_gems.GeneralOpRegistrar,
        )
        with caplog.at_level(
            "DEBUG",
            logger=utils.gems_log_logger(flag_gems._sparse_semi_structured_apply),
        ):
            res0, res1 = torch.ops.aten._sparse_semi_structured_apply(x, tm)
        assert "GEMS_KUNLUNXIN SPARSE_SEMI_STRUCTURED_APPLY" in caplog.messages
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous
    utils.gems_assert_equal(res0.cpu(), ref0.cpu())
    utils.gems_assert_equal(res1.cpu(), ref1.cpu())


@pytest.mark.sparse_semi_structured_apply
@pytest.mark.parametrize("dtype", APPLY_DTYPES)
@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize(
    "strides",
    [(1, 96), (400, 2), (1, 104), (0, 1)],
    ids=["transpose", "sliced", "padded_transpose", "broadcast"],
)
def test_sparse_semi_structured_apply_strided_kl3(dtype, padding, strides, caplog):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame implementation logs GEMS_ENFLAME_GCU400, but this case "
            "asserts the Kunlunxin KL3 log token, and the broadcast input "
            "stride (0, 1) crashes the GCU kernel"
        )
    m, k = 96, 192
    sr, sc = strides
    size = 5 + (m - 1) * sr + (k - 1) * sc + 1
    gen = torch.Generator(device="cpu").manual_seed(12209)
    words = torch.randint(
        -32768, 32768, (size,), dtype=torch.int16, device="cpu", generator=gen
    )
    x = words.to(flag_gems.device).view(dtype).as_strided((m, k), strides, 5)

    # Native reads consecutive bytes from the offset, ignoring the row padding.
    offset = 11
    storage = torch.arange(offset + (m // 8) * (k + padding), device="cpu").byte()
    packed = storage[offset : offset + m * k // 8].view(m // 8, k // 8, 8)
    mask = storage.to(x.device).as_strided(packed.shape, (k + padding, 8, 1), offset)
    expected = _apply_reference(words.as_strided((m, k), strides, 5), packed)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems._sparse_semi_structured_apply)
    ):
        rows, cols = flag_gems._sparse_semi_structured_apply(x, mask)
    assert "GEMS_KUNLUNXIN SPARSE_SEMI_STRUCTURED_APPLY" in caplog.messages
    for out, ref in zip((rows, cols), expected):
        assert out.dtype == dtype and out.device == x.device
        utils.gems_assert_equal(out.cpu().view(torch.int16), ref)


@pytest.mark.sparse_semi_structured_apply
def test_sparse_semi_structured_apply_short_mask_kl3():
    x = torch.empty((32, 64), dtype=torch.float16, device=flag_gems.device)
    # The view is valid, but only 255 of the required 256 packed bytes remain.
    storage = torch.empty(256, dtype=torch.uint8, device=x.device)
    mask = storage.as_strided((4, 8, 8), (0, 8, 1), 1)
    with pytest.raises(RuntimeError, match="Not enough packed mask bytes"):
        flag_gems._sparse_semi_structured_apply(x, mask)


@pytest.mark.sparse_semi_structured_apply
def test_sparse_semi_structured_apply_device_mismatch_kl3():
    x = torch.empty((32, 64), dtype=torch.float16, device=flag_gems.device)
    mask = torch.empty((4, 8, 8), dtype=torch.uint8, device="cpu")
    with pytest.raises(
        RuntimeError, match="Expected input and mask on the same device"
    ):
        flag_gems._sparse_semi_structured_apply(x, mask)
