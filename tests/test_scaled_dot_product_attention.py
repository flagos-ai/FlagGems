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

import numpy as np
import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import random_utils

from . import accuracy_utils as utils
from . import conftest as cfg
from .conftest import QUICK_MODE

device = flag_gems.device

# The canonical direct test covers square/non-square inputs and 64/128 head sizes.
if QUICK_MODE:
    SCALED_DOT_PRODUCT_FLASH_ATTENTION_SHAPES = [(1, 2, 64, 64, 64)]
    LEGACY_SHAPES = [
        (4, 8, 8, 1024, 1024, 64, False),
    ]
    CAUSAL_CHOICES = [False]
    FLOAT_DTYPES = [torch.float16]
    HEAD_SIZES = [64]
    NONSQUARE_SHAPES = [(4, 8, 1024, 128)]
else:
    SCALED_DOT_PRODUCT_FLASH_ATTENTION_SHAPES = [
        (1, 2, 64, 96, 64),
        (2, 4, 128, 128, 128),
    ]
    LEGACY_SHAPES = [
        (4, 8, 8, 1024, 1024, 64, False),
        (4, 8, 8, 1024, 1024, 128, False),
        (4, 8, 8, 2048, 256, 64, False),
        (4, 8, 8, 2048, 256, 128, False),
        (4, 8, 8, 17, 1030, 64, False),
        (4, 8, 8, 17, 1030, 128, False),
        # adopted from FlagAttention `test_attention_fwd`:
        (2, 4, 4, 512, 612, 128, False),
        (2, 4, 4, 1024, 1034, 64, False),
        (2, 4, 4, 2048, 2048, 32, False),
        (2, 4, 4, 4096, 4096, 16, False),
        (2, 4, 4, 4001, 4001, 32, False),
        (2, 4, 4, 4001, 4096, 64, False),
        (2, 4, 4, 4096, 4000, 128, False),
        (1, 2, 2, 8192, 8202, 16, False),
        (1, 2, 2, 8192, 8192, 32, False),
        # test for mqa/gqa
        (2, 4, 2, 512, 612, 128, True),
        (2, 4, 1, 1024, 1034, 64, True),
        (2, 4, 2, 2048, 2048, 32, True),
        (2, 4, 1, 4096, 4096, 16, True),
        (2, 4, 2, 4001, 4001, 32, True),
        (2, 4, 1, 4001, 4096, 64, True),
        (2, 4, 2, 4096, 4000, 128, True),
        (1, 2, 1, 8192, 8202, 16, True),
        (1, 2, 1, 8192, 8192, 32, True),
    ]
    CAUSAL_CHOICES = [False, True]
    FLOAT_DTYPES = [torch.float16, torch.bfloat16]
    HEAD_SIZES = [64, 128, 192, 256]
    NONSQUARE_SHAPES = [(1, 1, 128, 2048), (4, 8, 1024, 128), (4, 8, 17, 1030)]

SQUARE_SHAPES = [(4, 8, 1024, 1024)]


def make_input(
    batch,
    num_head,
    num_head_k,
    q_seq_len,
    kv_seq_len,
    head_size,
    dtype,
    device,
    requires_grad=False,
):
    random_utils.set_philox_state(
        42 if flag_gems.vendor_name == "cambricon" else 1234567890, 0, device
    )
    q_shape = (batch, num_head, q_seq_len, head_size)
    kv_shape = (batch, num_head_k, kv_seq_len, head_size)
    q = torch.empty(q_shape, dtype=dtype, device=device).uniform_(-0.05, 0.05)
    k = torch.empty(kv_shape, dtype=dtype, device=device).uniform_(-0.05, 0.05)
    v = torch.empty(kv_shape, dtype=dtype, device=device).uniform_(-0.05, 0.05)
    if requires_grad:
        q.requires_grad_()
        k.requires_grad_()
        v.requires_grad_()
    return q, k, v


def scaled_dot_product_flash_attention_ref(q, k, v, scale, is_causal):
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if is_causal:
        q_index = torch.arange(q.shape[-2], device=q.device)[:, None]
        k_index = torch.arange(k.shape[-2], device=k.device)
        # The low-level ATen FlashAttention op uses a lower-right causal mask
        # (unlike functional SDPA's upper-left mask for nonsquare inputs).
        causal_mask = k_index > q_index + k.shape[-2] - q.shape[-2]
        scores.masked_fill_(causal_mask, float("-inf"))
    logsumexp = torch.logsumexp(scores, dim=-1)
    output = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    return output.to(q.dtype), logsumexp


@pytest.mark.scaled_dot_product_flash_attention
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="'BLOCK_M' autotune configs are all filtered out by keep() in generic code",
)
@pytest.mark.parametrize(
    "batch,num_head,q_seq_len,kv_seq_len,head_size",
    SCALED_DOT_PRODUCT_FLASH_ATTENTION_SHAPES,
)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_scaled_dot_product_flash_attention(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    dtype,
):
    current_device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch,
        num_head,
        num_head,
        q_seq_len,
        kv_seq_len,
        head_size,
        dtype,
        current_device,
    )
    scale = float(1.0 / np.sqrt(head_size))

    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    # These backends have no native ATen FlashAttention kernel (or a broken
    # one): use independent math instead of the native reference. The PR's
    # listed backends run that math on CPU; tsingmicro keeps master's
    # reference-device math.
    cpu_ref_vendors = {"ascend", "mthreads", "kunlunxin", "iluvatar", "enflame"}
    if cfg.TO_CPU or flag_gems.vendor_name in cpu_ref_vendors:
        ref_q, ref_k, ref_v = (x.cpu() for x in (ref_q, ref_k, ref_v))
    if cfg.TO_CPU or flag_gems.vendor_name in cpu_ref_vendors | {"tsingmicro"}:
        ref_out, ref_lse = scaled_dot_product_flash_attention_ref(
            ref_q, ref_k, ref_v, scale, is_causal
        )
    else:
        ref_result = torch.ops.aten._scaled_dot_product_flash_attention.default(
            ref_q, ref_k, ref_v, 0.0, is_causal, False, scale=scale
        )
        ref_out, ref_lse = ref_result[0], ref_result[1]
    input_specs = tuple(
        (x.device, x.dtype, tuple(x.shape), x.untyped_storage().data_ptr())
        for x in (q, k, v)
    )
    result = flag_gems._scaled_dot_product_flash_attention(
        q, k, v, 0.0, is_causal, False, scale=scale
    )

    for tensor, spec in zip((q, k, v), input_specs):
        assert (
            tensor.device,
            tensor.dtype,
            tuple(tensor.shape),
            tensor.untyped_storage().data_ptr(),
        ) == spec
    assert len(result) == 9
    assert result[0].device == q.device and result[0].dtype == q.dtype
    assert tuple(result[0].shape) == input_specs[0][2]
    assert result[1].device == q.device and result[1].dtype == torch.float32
    assert tuple(result[1].shape) == input_specs[0][2][:-1]
    utils.gems_assert_close(result[0].cpu(), ref_out.cpu(), dtype)
    utils.gems_assert_close(result[1].cpu(), ref_lse.cpu(), torch.float)
    assert result[2] is None
    assert result[3] is None
    assert result[4:6] == (q_seq_len, kv_seq_len)


@pytest.mark.scaled_dot_product_flash_attention
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dispatch regression"
)
@pytest.mark.parametrize(
    "batch,num_head,q_seq_len,kv_seq_len,head_size",
    SCALED_DOT_PRODUCT_FLASH_ATTENTION_SHAPES,
)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["bshd", "strided_head"])
def test_scaled_dot_product_flash_attention_ascend_dispatch(
    batch, num_head, q_seq_len, kv_seq_len, head_size, is_causal, dtype, layout, caplog
):
    inputs = make_input(
        batch,
        num_head,
        num_head,
        q_seq_len,
        kv_seq_len,
        head_size,
        dtype,
        torch_device_fn.current_device(),
    )
    if layout == "bshd":
        # Models commonly transpose a contiguous BSHD projection into BHSD.
        q, k, v = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in inputs]
    else:
        # Also exercise materialization when the last dimension is strided.
        q, k, v = [torch.stack((t, t), dim=-1)[..., 0] for t in inputs]
    assert all(not t.is_contiguous() for t in (q, k, v))
    scale = head_size**-0.5
    ref_out, ref_lse = scaled_dot_product_flash_attention_ref(
        utils.to_reference(q),
        utils.to_reference(k),
        utils.to_reference(v),
        scale,
        is_causal,
    )

    with caplog.at_level(
        "DEBUG",
        logger=utils.gems_log_logger(flag_gems._scaled_dot_product_flash_attention),
    ):
        direct = flag_gems._scaled_dot_product_flash_attention(
            q, k, v, 0.0, is_causal, False, scale=scale
        )
        # Scope the ATen registration to this case so subsequent reference
        # calls cannot accidentally execute the FlagGems candidate.
        previous_registrar = getattr(flag_gems, "current_work_registrar", None)
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(
                lib=lib, include=["_scaled_dot_product_flash_attention"]
            )
            registered = torch.ops.aten._scaled_dot_product_flash_attention.default(
                q, k, v, 0.0, is_causal, False, scale=scale
            )
        finally:
            lib._destroy()
            flag_gems.current_work_registrar = previous_registrar

    # Both public entry points must reach the specialized Ascend wrapper.
    assert (
        sum(
            record.getMessage() == "GEMS_ASCEND _SCALED_DOT_PRODUCT_FLASH_ATTENTION"
            for record in caplog.records
        )
        == 2
    )
    for result in (direct, registered):
        assert len(result) == 9
        assert result[0].shape == q.shape
        assert result[0].device == q.device
        assert result[1].shape == (batch, num_head, q_seq_len)
        assert result[1].device == q.device
        assert result[2:6] == (None, None, q_seq_len, kv_seq_len)
        assert all(isinstance(t, torch.Tensor) for t in result[6:])
        assert all(t.device == q.device for t in result[6:])
        utils.gems_assert_close(result[0], ref_out, dtype)
        utils.gems_assert_close(result[1], ref_lse, torch.float)
    torch.testing.assert_close(direct[0], registered[0], atol=0, rtol=0)
    torch.testing.assert_close(direct[1], registered[1], atol=0, rtol=0)


def torch_sdpa(q, k, v, scale, is_causal, enable_gqa=False):
    if torch.__version__ < "2.5":
        return torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
        )

    if flag_gems.vendor_name in ["cambricon", "iluvatar"] and cfg.TO_CPU:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        ctx = sdpa_kernel(backends=[SDPBackend.MATH])
    else:
        from contextlib import nullcontext

        ctx = nullcontext()

    with ctx:
        torch_result = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    return torch_result


@pytest.mark.skipif(
    torch.__version__ < "2.5", reason="Low Pytorch Version: enable_gqa not supported"
)
@pytest.mark.scaled_dot_product_attention_forward
@pytest.mark.parametrize(
    "batch, num_q_head, num_kv_head, q_seq_len, kv_seq_len, head_size, enable_gqa",
    LEGACY_SHAPES,
)
@pytest.mark.parametrize("is_causal", CAUSAL_CHOICES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_scaled_dot_product_attention_legacy(
    monkeypatch,
    batch,
    num_q_head,
    num_kv_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    dtype,
    enable_gqa,
):
    if flag_gems.vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")

    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch,
        num_q_head,
        num_kv_head,
        q_seq_len,
        kv_seq_len,
        head_size,
        dtype,
        device,
        requires_grad=True,
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))

    # forward
    torch_result = torch_sdpa(
        ref_q, ref_k, ref_v, scale, is_causal, enable_gqa=enable_gqa
    )

    if flag_gems.vendor_name in ["cambricon", "sunrise"]:
        gems_result = flag_gems.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    else:
        gems_result = flag_gems.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )

    utils.gems_assert_close(gems_result, torch_result, dtype)


@pytest.mark.skipif(flag_gems.vendor_name == "metax", reason="Issue #2849: Not working")
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin", reason="Issue #2849: Not working"
)
@pytest.mark.skipif(flag_gems.vendor_name == "sunrise", reason="Compiler Error")
@pytest.mark.skipif(
    torch.__version__ < "2.5", reason="Low Pytorch Version: enable_gqa not supported"
)
@pytest.mark.scaled_dot_product_attention_backward
@pytest.mark.parametrize(
    "batch, num_q_head, num_kv_head, q_seq_len, kv_seq_len, head_size, enable_gqa",
    LEGACY_SHAPES,
)
@pytest.mark.parametrize("is_causal", CAUSAL_CHOICES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_scaled_dot_product_attention_legacy_backward(
    batch,
    num_q_head,
    num_kv_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    dtype,
    enable_gqa,
):
    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch,
        num_q_head,
        num_kv_head,
        q_seq_len,
        kv_seq_len,
        head_size,
        dtype,
        device,
        requires_grad=True,
    )
    ref_q = utils.to_reference(q, False).detach().requires_grad_(True)
    ref_k = utils.to_reference(k, False).detach().requires_grad_(True)
    ref_v = utils.to_reference(v, False).detach().requires_grad_(True)
    scale = float(1.0 / np.sqrt(head_size))

    # forward
    torch_result = torch_sdpa(
        ref_q, ref_k, ref_v, scale, is_causal, enable_gqa=enable_gqa
    )

    if flag_gems.vendor_name in ["cambricon", "sunrise"]:
        gems_result = flag_gems.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    else:
        gems_result = flag_gems.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            scale=scale,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )

    utils.gems_assert_close(gems_result, torch_result, dtype)

    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    # backward
    ref_dout = torch.randn_like(ref_q)
    torch_result.backward(ref_dout)
    gems_result.backward(ref_dout.to(gems_result.device))
    torch_q_grad = ref_q.grad.clone() if ref_q.grad is not None else None
    torch_k_grad = ref_k.grad.clone() if ref_k.grad is not None else None
    torch_v_grad = ref_v.grad.clone() if ref_v.grad is not None else None
    gems_q_grad = q.grad.clone() if q.grad is not None else None
    gems_k_grad = k.grad.clone() if k.grad is not None else None
    gems_v_grad = v.grad.clone() if v.grad is not None else None

    # NOTE: NaN may arise in the gradients, this behavior aligns with PyTorch's SDPA
    utils.gems_assert_close(gems_q_grad, torch_q_grad, dtype, equal_nan=True)
    utils.gems_assert_close(gems_k_grad, torch_k_grad, dtype, equal_nan=True)

    # dV is more sensitive to softmax recomputation errors in flash attention backward
    # because it lacks the centering term (dP - D) that suppresses errors in dK/dQ.
    # The backward recomputes the softmax from the saved output rather than reusing
    # the forward's probabilities, so the error grows with the sequence length:
    # every extra KV position adds a rounding step to the recomputed row sum. The
    # tiers below are sized for the longest shapes (up to 8192), where the
    # short-sequence values are exceeded by roughly an order of magnitude on a
    # handful of elements out of millions.
    # GQA: different float accumulation order across Q heads vs PyTorch kernel
    # bf16: only 8 mantissa bits → largest recomputation error
    # fp16: 11 mantissa bits → moderate error
    is_gqa = enable_gqa and num_q_head != num_kv_head
    if is_gqa:
        if dtype == torch.bfloat16:
            v_atol = 2e-1
        elif dtype == torch.float16:
            v_atol = 4e-2
        else:
            v_atol = 5e-3
    else:
        if dtype == torch.bfloat16:
            v_atol = 1e-1 if flag_gems.vendor_name == "hygon" else 5e-2
        elif dtype == torch.float16:
            v_atol = 2e-2
        else:
            v_atol = 3e-3
    utils.gems_assert_close(
        gems_v_grad, torch_v_grad, dtype, equal_nan=True, atol=v_atol
    )


@pytest.mark.scaled_dot_product_attention
@pytest.mark.parametrize(
    ["batch", "num_head", "q_seq_len", "kv_seq_len"],
    SQUARE_SHAPES,
)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("is_causal", CAUSAL_CHOICES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_scaled_dot_product_attention_square_qk_even_mn(
    monkeypatch, batch, num_head, q_seq_len, kv_seq_len, head_size, is_causal, dtype
):
    device = torch_device_fn.current_device()

    q, k, v = make_input(
        batch, num_head, num_head, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))
    torch_result = torch_sdpa(ref_q, ref_k, ref_v, scale, is_causal)

    gems_result = torch_sdpa(q, k, v, scale, is_causal)

    utils.gems_assert_close(gems_result, torch_result, dtype)


@pytest.mark.scaled_dot_product_attention
@pytest.mark.parametrize(
    ["batch", "num_head", "q_seq_len", "kv_seq_len"],
    NONSQUARE_SHAPES,
)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("is_causal", [False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_scaled_dot_product_attention_nonsquare_qk(
    monkeypatch, batch, num_head, q_seq_len, kv_seq_len, head_size, is_causal, dtype
):
    if flag_gems.vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")

    device = torch_device_fn.current_device()

    q, k, v = make_input(
        batch, num_head, num_head, q_seq_len, kv_seq_len, head_size, dtype, device
    )

    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))
    torch_result = torch_sdpa(ref_q, ref_k, ref_v, scale, is_causal)

    gems_result = torch_sdpa(q, k, v, scale, is_causal)

    utils.gems_assert_close(gems_result, torch_result, dtype)


@pytest.mark.scaled_dot_product_attention_forward
@pytest.mark.scaled_dot_product_attention_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend D256 regression")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,heads,kv_heads,seq_len,scale",
    [
        (1, 6, 1, 128, None),
        (1, 2, 1, 256, 0.0),
        (1, 2, 2, 384, 0.17),
        (2, 4, 2, 512, -0.125),
        (1, 4, 1, 1024, None),
    ],
)
def test_scaled_dot_product_attention_ascend_d256_gradients(
    dtype, batch, heads, kv_heads, seq_len, scale
):
    # Exercise the first/last causal tiles, both supported traversal sizes,
    # multiple batches, and shared KV gradients against independent CPU math.
    generator = torch.Generator().manual_seed(20261110)
    inputs = [
        (torch.randn(batch, h, seq_len, 256, generator=generator) * 0.5).to(dtype)
        for h in (heads, kv_heads, kv_heads)
    ]
    grad = torch.randn(inputs[0].shape, generator=generator).to(dtype)
    ref_q, ref_k, ref_v = [x.double().requires_grad_() for x in inputs]
    group = heads // kv_heads
    ref_k_expanded = ref_k.repeat_interleave(group, dim=1)
    ref_v_expanded = ref_v.repeat_interleave(group, dim=1)
    scores = ref_q @ ref_k_expanded.transpose(-1, -2)
    scores = scores * (256**-0.5 if scale is None else scale)
    causal_mask = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
    probabilities = scores.masked_fill(causal_mask, -float("inf")).softmax(-1)
    expected = probabilities @ ref_v_expanded
    expected_grads = torch.autograd.grad(expected, (ref_q, ref_k, ref_v), grad.double())

    q, k, v = [x.to(device).requires_grad_() for x in inputs]
    actual = flag_gems.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale, enable_gqa=group > 1
    )
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad.to(device))
    tolerance = 0.006 if dtype == torch.float16 else 0.04
    for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
        torch.testing.assert_close(
            result.cpu().float(),
            reference.to(dtype).float(),
            atol=tolerance,
            rtol=tolerance,
        )


@pytest.mark.scaled_dot_product_attention_forward
@pytest.mark.scaled_dot_product_attention_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend D256 regression")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_dot_product_attention_ascend_d256_cached_gradients(dtype):
    import torch_npu

    # Exercise score-buffer reuse across batches and GQA heads at the lower
    # dispatch boundary. Compare all gradients with the native fused operator.
    generator = torch.Generator().manual_seed(20261111)
    inputs = [
        (torch.randn(2, heads, 4096, 256, generator=generator) * 0.5)
        .to(dtype)
        .to(device)
        for heads in (8, 2, 2)
    ]
    grad = torch.randn(inputs[0].shape, generator=generator).to(dtype).to(device)
    reference_inputs = [x.detach().requires_grad_() for x in inputs]
    causal_mask = torch.ones((2048, 2048), dtype=torch.bool).triu(1).to(device)
    expected = torch_npu.npu_fusion_attention(
        *reference_inputs,
        8,
        "BNSD",
        atten_mask=causal_mask,
        scale=1 / 16,
        keep_prob=1.0,
        pre_tockens=2147483647,
        next_tockens=0,
        sparse_mode=2,
    )[0]
    expected_grads = torch.autograd.grad(expected, reference_inputs, grad)
    q, k, v = [x.detach().requires_grad_() for x in inputs]
    actual = flag_gems.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True
    )
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
    tolerance = 0.006 if dtype == torch.float16 else 0.04
    for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
        torch.testing.assert_close(
            result.cpu().float(),
            reference.cpu().float(),
            atol=tolerance,
            rtol=tolerance,
        )


@pytest.mark.scaled_dot_product_attention_forward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend attn_mask regression"
)
@pytest.mark.parametrize("head_dim,seq_len", [(64, 64), (256, 128)])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    "mask_kind", ["additive", "bool", "all_masked_additive", "all_masked_bool"]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_dot_product_attention_ascend_attn_mask(
    head_dim, seq_len, is_causal, mask_kind, dtype
):
    batch, heads = 1, 2
    scale = head_dim**-0.5
    generator = torch.Generator().manual_seed(20261229)
    q = (torch.randn(batch, heads, seq_len, head_dim, generator=generator) * 0.5).to(
        dtype
    )
    k = (torch.randn(batch, heads, seq_len, head_dim, generator=generator) * 0.5).to(
        dtype
    )
    v = (torch.randn(batch, heads, seq_len, head_dim, generator=generator) * 0.5).to(
        dtype
    )

    if mask_kind == "additive":
        mask = (torch.randn(seq_len, seq_len, generator=generator) * 2.0).to(
            torch.float32
        )
    elif mask_kind == "bool":
        # Keep the first key unmasked for every row so standard rows stay valid.
        mask = torch.rand(seq_len, seq_len, generator=generator) > 0.4
        mask[:, 0] = True
    elif mask_kind == "all_masked_additive":
        mask = torch.zeros(seq_len, seq_len, dtype=torch.float32)
        mask[0, :] = float("-inf")
    else:
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool)
        mask[0, :] = False

    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    if mask.dtype == torch.bool:
        scores = scores.masked_fill(~mask, float("-inf"))
    else:
        scores = scores + mask
    if is_causal:
        causal = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))

    all_masked_rows = torch.isinf(scores).all(dim=-1)
    safe_scores = scores.masked_fill(all_masked_rows.unsqueeze(-1), 0.0)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = probs.masked_fill(all_masked_rows.unsqueeze(-1), 0.0)
    expected = (probs @ v.float()).to(dtype)

    actual = flag_gems.scaled_dot_product_attention(
        q.to(device),
        k.to(device),
        v.to(device),
        attn_mask=mask.to(device),
        is_causal=is_causal,
        scale=scale,
    ).cpu()

    assert torch.isfinite(actual).all()
    if all_masked_rows.any():
        assert torch.all(actual[all_masked_rows] == 0)
    utils.gems_assert_close(actual, expected, dtype, reduce_dim=seq_len)
