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

import math

import numpy as np
import pytest
import torch
import triton

import flag_gems
from flag_gems.ops import flash_api
from flag_gems.ops.flash_kernel import flash_fwd_splitkv_combine_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import random_utils

from . import accuracy_utils as utils
from . import conftest as cfg

device = flag_gems.device
vendor_name = flag_gems.vendor_name

# Enflame/GCU has no native ATen FlashAttention reference kernel; route the
# dense reference through the local implementation like ascend/kunlunxin.
# tsingmicro needs the dense reference for the same reason.
ENFLAME_DENSE_REF = vendor_name in ("ascend", "kunlunxin", "enflame", "tsingmicro")

# Generic `ops/flash_kernel.py` splitkv combine kernels fail to compile on the
# XPU backend (TritonXPUCoreTiling / TritonToLinalgExperimental), so skip the
# three splitkv layout tests there until the generic kernel is fixed.
KUNLUNXIN_SPLITKV_SKIP = pytest.mark.skipif(
    vendor_name == "kunlunxin",
    reason=(
        "generic flash_kernel splitkv combine fails to compile on the XPU "
        "backend (TritonXPUCoreTiling/TritonToLinalgExperimental: uni_sram / "
        "linalg.matmul shape mismatch); tracked upstream"
    ),
)

# Representative dense configs cover square/non-square inputs and 64/128 head sizes.
# Other shape families below keep their existing QUICK_MODE reductions.
if cfg.QUICK_MODE:
    FLASH_ATTENTION_FORWARD_CONFIGS = [(1, 2, 128, 128, 64)]
    SPARSE_ATTN_CONFIGS = [
        (64, 1, 128, 128, 16, 512, 2025),
    ]
    NONSQUARE_QK_CONFIGS = [(1, 1, 128, 2048)]
    NONSQUARE_HEAD_SIZES = [128]
    GQA_ALIBI_SOFTCAP_CONFIGS = [(4, 8, 2, 1024, 1024)]
    GQA_ALIBI_SOFTCAP_HEAD_SIZES = [128]
    SPLITKV_CONFIGS = [(1, 4, 1, 1, 1024)]
    SPLITKV_HEAD_SIZES = [128]
    SWA_CONFIGS = [(1, 1, 128, 2048)]
    SWA_HEAD_SIZES = [128]
    SWA_WINDOW_SIZES = [(256, 0)]
else:
    FLASH_ATTENTION_FORWARD_CONFIGS = [
        (1, 2, 128, 128, 64),
        (2, 4, 64, 96, 128),
    ]
    SPARSE_ATTN_CONFIGS = [
        (64, 1, 128, 128, 16, 512, 2025),
        (64, 1, 400, 392, 16, 512, 2026),
        (16, 1, 168, 165, 16, 512, 2027),
        (1, 240, 240, 128, 8, 512, 2028),
        (64, 1, 144, 137, 16, 512, 2029),
        (64, 1, 640, 598, 16, 512, 2030),
        (1, 1, 264, 257, 16, 512, 2031),
        (1, 240, 240, 128, 4, 512, 2032),
    ]
    NONSQUARE_QK_CONFIGS = [(1, 1, 128, 2048), (4, 8, 1024, 128), (4, 8, 17, 1030)]
    NONSQUARE_HEAD_SIZES = [64, 128, 192, 256]
    GQA_ALIBI_SOFTCAP_CONFIGS = [(4, 8, 2, 1024, 1024), (4, 4, 4, 1, 519)]
    GQA_ALIBI_SOFTCAP_HEAD_SIZES = [128, 192]
    SPLITKV_CONFIGS = [(1, 4, 1, 1, 1024), (4, 4, 4, 1, 519)]
    SPLITKV_HEAD_SIZES = [128, 192]
    SWA_CONFIGS = [
        (1, 1, 128, 2048),
        (8, 32, 1024, 1024),
        (8, 32, 1024, 128),
        (8, 32, 17, 1030),
    ]
    SWA_HEAD_SIZES = [128, 192]
    SWA_WINDOW_SIZES = [(256, 0), (128, 128)]
DROPOUT_CONFIGS = [(1, 1, 1024, 1024)]
HYGON_FP32_FLASH_CONFIGS = [
    (1, 2, 129, 64),
    (1, 2, 129, 128),
]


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
    random_utils.set_philox_state(1234567890, 0, device)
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


def torch_flash_fwd(
    q, k, v, scale, is_causal, dropout_p=0, return_debug_mask=False, **extra_kwargs
):
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    if vendor_name == "ascend":
        # The native ATen FlashAttention reference is unavailable on Ascend.
        window_size = (
            extra_kwargs.get("window_size_left", -1),
            extra_kwargs.get("window_size_right", -1),
        )
        # FlashAttention treats windows covering the KV sequence as unlimited.
        window_size = tuple(-1 if size >= k.shape[1] else size for size in window_size)
        out, lse = dense_flash_attention_ref(
            q,
            k,
            v,
            scale,
            is_causal,
            window_size=window_size,
        )
        # FlashAttention uses +inf as the LSE sentinel for fully masked rows.
        lse = lse.masked_fill(torch.isneginf(lse), float("inf"))
        return out.to(q.dtype), lse, None, None, None

    (
        out,
        lse,
        seed,
        offset,
        debug_softmax,
    ) = torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        None,
        None,
        q.shape[-3],
        k.shape[-3],
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
        **extra_kwargs,
    )

    return out, lse, seed, offset, debug_softmax


def gems_flash_fwd(
    q, k, v, scale, is_causal, dropout_p=0, return_debug_mask=False, **extra_kwargs
):
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    (
        out,
        lse,
        seed,
        offset,
        debug_softmax,
    ) = flag_gems.flash_attention_forward(
        q,
        k,
        v,
        None,
        None,
        q.shape[-3],
        k.shape[-3],
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
        **extra_kwargs,
    )

    return out, lse, seed, offset, debug_softmax


def dense_flash_attention_ref(q, k, v, scale, is_causal, window_size=(-1, -1)):
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    if is_causal:
        window_size = (window_size[0], 0)
    if window_size[0] >= 0 or window_size[1] >= 0:
        mask = construct_local_mask(
            q.shape[1], k.shape[1], window_size, device=q.device
        )
        scores.masked_fill_(mask, float("-inf"))
    softmax_lse = torch.logsumexp(scores, dim=-1)
    attention = torch.softmax(scores, dim=-1)
    # Non-square local attention can have query rows with no visible keys.
    attention = attention.masked_fill(softmax_lse[..., None] == -float("inf"), 0.0)
    output = torch.einsum("bhqk,bkhd->bqhd", attention, v.float())
    return output.to(q.dtype), softmax_lse


@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="'BLOCK_M' autotune configs are all filtered out by keep() in generic code",
)
@pytest.mark.underscore_flash_attention_forward
@pytest.mark.parametrize(
    "batch,num_head,q_seq_len,kv_seq_len,head_size",
    FLASH_ATTENTION_FORWARD_CONFIGS,
)
@pytest.mark.parametrize("is_causal", [False, True])
# FlashAttention supports CUDA float16 and bfloat16 inputs.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test__flash_attention_forward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    dtype,
    caplog,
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
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    scale = float(1.0 / np.sqrt(head_size))

    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    # Ascend does not provide the native ATen FlashAttention reference.
    # Kunlunxin's torch_xmlir build dispatches the op to CPU and raises
    # NotImplementedError even for XPU inputs, so use the dense reference too.
    if cfg.TO_CPU or ENFLAME_DENSE_REF:
        ref_out, ref_lse = dense_flash_attention_ref(
            ref_q, ref_k, ref_v, scale, is_causal
        )
    else:
        ref_result = torch.ops.aten._flash_attention_forward.default(
            ref_q,
            ref_k,
            ref_v,
            None,
            None,
            ref_q.shape[-3],
            ref_k.shape[-3],
            0.0,
            is_causal,
            False,
            scale=scale,
        )
        ref_out = ref_result[0]
        # The vendor-native op is not a trustworthy reference for softmax_lse:
        # some backends (e.g. Iluvatar corex) return it in a different
        # base/sign convention (-log2 instead of ln). Use the dense reference,
        # which follows the FlashAttention convention (natural log).
        _, ref_lse = dense_flash_attention_ref(ref_q, ref_k, ref_v, scale, is_causal)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems._flash_attention_forward)
    ):
        result = flag_gems._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            q.shape[-3],
            k.shape[-3],
            0.0,
            is_causal,
            False,
            scale=scale,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems._flash_attention_forward)} _FLASH_ATTENTION_FORWARD"
        in caplog.text
    )
    assert len(result) == 5
    utils.gems_assert_close(result[0], ref_out, dtype)
    utils.gems_assert_close(result[1], ref_lse, torch.float)


@pytest.mark.skipif(vendor_name != "hygon", reason="Hygon-specific FP32 path")
@pytest.mark.underscore_flash_attention_forward
@pytest.mark.parametrize("batch,num_head,seq_len,head_size", HYGON_FP32_FLASH_CONFIGS)
@pytest.mark.parametrize("is_causal", [False, True])
def test_hygon_fp32_flash_attention_forward(
    batch, num_head, seq_len, head_size, is_causal, caplog
):
    current_device = flag_gems.device
    shape = (batch, seq_len, num_head, head_size)
    q = torch.empty(shape, dtype=torch.float32).uniform_(-0.05, 0.05).to(current_device)
    k = torch.empty(shape, dtype=torch.float32).uniform_(-0.05, 0.05).to(current_device)
    v = torch.empty(shape, dtype=torch.float32).uniform_(-0.05, 0.05).to(current_device)
    scale = float(1.0 / np.sqrt(head_size))
    ref_out, ref_lse = dense_flash_attention_ref(
        utils.to_reference(q, False),
        utils.to_reference(k, False),
        utils.to_reference(v, False),
        scale,
        is_causal,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems._flash_attention_forward)
    ):
        result = flag_gems._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            seq_len,
            seq_len,
            0.0,
            is_causal,
            False,
            scale=scale,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems._flash_attention_forward)} "
        "_FLASH_ATTENTION_FORWARD" in caplog.text
    )
    assert len(result) == 5
    utils.gems_assert_close(result[0], ref_out, torch.float, atol=3e-4)
    utils.gems_assert_close(result[1], ref_lse, torch.float, atol=3e-4)


@pytest.mark.skipif(vendor_name != "hygon", reason="Hygon-specific FP32 path")
@pytest.mark.underscore_flash_attention_forward
def test_hygon_fp32_flash_attention_negative_logit_sentinel():
    current_device = flag_gems.device
    seq_len, head_size = 16, 64
    shape = (1, seq_len, 1, head_size)
    q = torch.full(shape, 4.0e14, dtype=torch.float32).to(current_device)
    k = torch.full(shape, -4.0e14, dtype=torch.float32).to(current_device)
    v = (
        torch.arange(seq_len * head_size, dtype=torch.float32)
        .reshape(shape)
        .to(current_device)
    )
    scale = float(1.0 / np.sqrt(head_size))

    result = flag_gems._flash_attention_forward(
        q,
        k,
        v,
        None,
        None,
        seq_len,
        seq_len,
        0.0,
        False,
        False,
        scale=scale,
    )

    expected = v.mean(dim=1, keepdim=True).expand_as(v)
    torch.testing.assert_close(result[0], expected, rtol=1e-5, atol=1e-4)


def sparse_attention_ref(q, kv, attn_sink, topk_idxs, scale):
    batch, seq_len, heads, dim = q.shape
    topk = topk_idxs.shape[-1]

    kv_expanded = kv[:, None, :, :].expand(batch, seq_len, -1, dim)
    idx_expanded = topk_idxs[:, :, :, None].expand(batch, seq_len, topk, dim).long()
    gathered_kv = torch.gather(kv_expanded, 2, idx_expanded)

    scores = torch.einsum("bmhd,bmtd->bmht", q.float(), gathered_kv.float()) * scale
    sink = attn_sink[None, None, :, None].expand(batch, seq_len, heads, 1)
    attn = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)

    out = torch.einsum("bmht,bmtd->bmhd", attn[:, :, :, :-1], gathered_kv.float())
    return out.to(q.dtype)


@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.sparse_attn_triton
@pytest.mark.parametrize(
    "batch, seq_len, kv_len, topk, heads, dim, seed",
    SPARSE_ATTN_CONFIGS,
)
def test_sparse_attention(batch, seq_len, kv_len, topk, heads, dim, seed):
    device = torch_device_fn.current_device()
    utils.init_seed(seed)

    q = torch.empty((batch, seq_len, heads, dim), device=device, dtype=torch.bfloat16)
    q.uniform_(-0.05, 0.05)
    kv = torch.empty((batch, kv_len, dim), device=device, dtype=torch.bfloat16)
    kv.uniform_(-0.05, 0.05)
    attn_sink = torch.empty((heads,), device=device, dtype=torch.float32)
    attn_sink.uniform_(-0.1, 0.1)
    topk_idxs = torch.randint(
        0,
        kv_len,
        (batch, seq_len, topk),
        device=device,
        dtype=torch.int32,
    )
    scale = float(1.0 / np.sqrt(dim))

    ref_q = utils.to_reference(q, False)
    ref_kv = utils.to_reference(kv, False)
    ref_attn_sink = utils.to_reference(attn_sink, False)
    ref_topk_idxs = utils.to_reference(topk_idxs, False)

    torch_result = sparse_attention_ref(
        ref_q, ref_kv, ref_attn_sink, ref_topk_idxs, scale
    )
    gems_result = flag_gems.sparse_attn_triton(q, kv, attn_sink, topk_idxs, scale)

    utils.gems_assert_close(gems_result, torch_result, torch.bfloat16, atol=1e-3)


def attn_bias_from_alibi_slopes(slopes, seqlen_q, seqlen_k, causal=False):
    # batch, nheads = slopes.shape
    device = slopes.device
    slopes = slopes.unsqueeze(-1).unsqueeze(-1)
    if causal:
        return (
            torch.arange(-seqlen_k + 1, 1, device=device, dtype=torch.float32) * slopes
        )

    row_idx = torch.arange(seqlen_q, device=device, dtype=torch.long).unsqueeze(-1)
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    relative_pos = torch.abs(row_idx + seqlen_k - seqlen_q - col_idx)
    return -slopes * relative_pos.to(dtype=slopes.dtype)


@pytest.mark.flash_attention_forward
@pytest.mark.skip(
    reason="Issue #2809: The operator fails this test on Nvidia at least."
)
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name == "metax", reason="Issue #2811: Not supported")
@pytest.mark.skipif(vendor_name == "mthreads", reason="Issue #2812: Not working")
@pytest.mark.skipif(vendor_name == "tsingmicro", reason="Issue #4083: Not working")
@pytest.mark.parametrize(
    ["batch", "num_head", "q_seq_len", "kv_seq_len"],
    NONSQUARE_QK_CONFIGS,
)
@pytest.mark.parametrize("head_size", NONSQUARE_HEAD_SIZES)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attention_foward_nonsquare_qk(
    batch, num_head, q_seq_len, kv_seq_len, head_size, is_causal, dtype
):
    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch, num_head, num_head, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))

    torch_out, torch_lse, _, _, _ = torch_flash_fwd(
        ref_q, ref_k, ref_v, scale, is_causal
    )
    gems_out, gems_lse, _, _, _ = gems_flash_fwd(q, k, v, scale, is_causal)

    utils.gems_assert_close(gems_out, torch_out, dtype)
    # TODO(Iluvatar): Don't return prematurily here.
    if vendor_name == "iluvatar":
        return
    utils.gems_assert_close(gems_lse, torch_lse, torch.float)


# Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/tests/test_flash_attn.py
def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),  # -1 means infinite window size
    query_padding_mask=None,
    key_padding_mask=None,
    device=None,
    key_leftpad=None,
):
    # row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
    row_idx = torch.arange(seqlen_q, device=device, dtype=torch.long)[:, None]
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        # key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        key_leftpad = key_leftpad[:, None, None, None]
        # col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = col_idx.repeat(key_leftpad.shape[0], 1, 1, 1)
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        # else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
        else key_padding_mask.sum(-1)[:, None, None, None]
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        # else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
        else query_padding_mask.sum(-1)[:, None, None, None]
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            col_idx < row_idx + sk - sq - window_size[0],
        )


def attention_ref(
    q,
    k,
    v,
    scale,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads_k, head_dim)
        v: (batch_size, seqlen_k, nheads_k, head_dim)
        scale: float
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        window_size: (int, int), left and right window size
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling q, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    q *= scale

    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    g = q.shape[2] // k.shape[2]
    # k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    # v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    k = k.repeat_interleave(g, dim=2)
    v = v.repeat_interleave(g, dim=2)
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))

    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap

    if key_padding_mask is not None:
        scores.masked_fill_((~key_padding_mask)[:, None, None, :], float("-inf"))

    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
            key_leftpad=key_leftpad,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0
        )
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        mask = (~query_padding_mask)[:, None, :, None]
        attention = attention.masked_fill(mask, 0.0)

    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_((~query_padding_mask)[:, :, None, None], 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name == "mthreads", reason="Issue #2812: Not supported")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2814: Not supported")
@pytest.mark.skipif(vendor_name == "tsingmicro", reason="Issue #4083: Not working")
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize(
    ["batch", "num_head", "num_head_k", "q_seq_len", "kv_seq_len"],
    GQA_ALIBI_SOFTCAP_CONFIGS,
)
@pytest.mark.parametrize("head_size", GQA_ALIBI_SOFTCAP_HEAD_SIZES)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("soft_cap", [None, 10.0, 50.0])
@pytest.mark.parametrize("alibi", [True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attention_forward_gqa_alibi_softcap(
    batch,
    num_head,
    num_head_k,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    soft_cap,
    alibi,
    dtype,
):
    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch, num_head, num_head_k, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))

    if alibi:
        # alibi_slopes = torch.rand(batch, num_head, device=device, dtype=torch.float32) * 0.3
        alibi_slopes = (
            torch.ones(batch, num_head, device=device, dtype=torch.float32) * 0.3
        )
        attn_bias = attn_bias_from_alibi_slopes(
            alibi_slopes, q_seq_len, kv_seq_len, causal=is_causal
        )
    else:
        alibi_slopes, attn_bias = None, None

    torch_out, _ = attention_ref(
        ref_q,
        ref_k,
        ref_v,
        scale,
        None,
        None,
        attn_bias,
        0.0,
        None,
        causal=is_causal,
        window_size=(-1, -1),
        softcap=soft_cap if soft_cap is not None else 0,
    )

    gems_out, _, _, _, _ = gems_flash_fwd(
        q,
        k,
        v,
        scale,
        is_causal,
        alibi_slopes=alibi_slopes,
        softcap=soft_cap if soft_cap is not None else 0,
        disable_splitkv=True,
    )

    utils.gems_assert_close(gems_out, torch_out, dtype)


@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name == "metax", reason="Issue #2811: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="Issue #2812: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2814: Not working")
@pytest.mark.skipif(vendor_name == "tsingmicro", reason="Issue #4083: Not working")
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize(
    ["batch", "num_head", "num_head_k", "q_seq_len", "kv_seq_len"],
    SPLITKV_CONFIGS,
)
@pytest.mark.parametrize("head_size", SPLITKV_HEAD_SIZES)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("soft_cap", [None, 10.0, 50.0])
@pytest.mark.parametrize("alibi", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attention_foward_splitkv(
    batch,
    num_head,
    num_head_k,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    soft_cap,
    alibi,
    dtype,
):
    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch, num_head, num_head_k, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))

    if alibi:
        # alibi_slopes = torch.rand(batch, num_head, device=device, dtype=torch.float32) * 0.3
        alibi_slopes = (
            torch.ones(batch, num_head, device=device, dtype=torch.float32) * 0.3
        )
        attn_bias = attn_bias_from_alibi_slopes(
            alibi_slopes, q_seq_len, kv_seq_len, causal=is_causal
        )
    else:
        alibi_slopes, attn_bias = None, None

    torch_out, _ = attention_ref(
        ref_q,
        ref_k,
        ref_v,
        scale,
        None,
        None,
        attn_bias,
        0.0,
        None,
        causal=is_causal,
        window_size=(-1, -1),
        softcap=soft_cap if soft_cap is not None else 0,
    )

    gems_out, gems_lse, _, _, _ = gems_flash_fwd(
        q,
        k,
        v,
        scale,
        is_causal,
        alibi_slopes=alibi_slopes,
        softcap=soft_cap if soft_cap is not None else 0,
    )

    utils.gems_assert_close(gems_out, torch_out, dtype)


@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name == "metax", reason="Issue #2811: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="Issue #2812: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2814: Not working")
@pytest.mark.skipif(vendor_name == "cambricon", reason="Issue #5254: Not supported")
@pytest.mark.skipif(vendor_name == "tsingmicro", reason="Issue #4083: Not working")
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize(
    ["batch", "num_head", "q_seq_len", "kv_seq_len"],
    SWA_CONFIGS,
)
@pytest.mark.parametrize("head_size", SWA_HEAD_SIZES)
@pytest.mark.parametrize(["window_size_left", "window_size_right"], SWA_WINDOW_SIZES)
@pytest.mark.parametrize("is_causal", [False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attention_foward_swa(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    window_size_left,
    window_size_right,
    dtype,
):
    # An unlimited right window with window_size_left smaller than the query
    # length leaves trailing query rows with no visible key.  The GCU kernel
    # writes the FlashAttention +inf LSE sentinel for those rows while the
    # torch_gcu reference writes -inf, so only the LSE assertion would fail.
    if (
        vendor_name == "enflame"
        and window_size_right == 0
        and q_seq_len > kv_seq_len + window_size_left
    ):
        pytest.skip(
            "GCU flash attention reports the empty-window LSE as +inf while the "
            "torch_gcu reference reports -inf"
        )

    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch, num_head, num_head, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    ref_q = utils.to_reference(q, False)
    ref_k = utils.to_reference(k, False)
    ref_v = utils.to_reference(v, False)
    scale = float(1.0 / np.sqrt(head_size))

    torch_out, torch_lse, _, _, _ = torch_flash_fwd(
        ref_q,
        ref_k,
        ref_v,
        scale,
        is_causal,
        dropout_p=0,
        return_debug_mask=False,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
    )
    gems_out, gems_lse, _, _, _ = gems_flash_fwd(
        q,
        k,
        v,
        scale,
        is_causal,
        dropout_p=0,
        return_debug_mask=False,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
    )

    utils.gems_assert_close(gems_out, torch_out, dtype)
    # TODO(Iluvatar): Don't return early here.
    if vendor_name == "iluvatar":
        return
    utils.gems_assert_close(gems_lse, torch_lse, torch.float)


@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(triton.__version__ < "3.1", reason="RequiresTriton >= 3.1")
@pytest.mark.skipif(vendor_name == "mthreads", reason="Issue #2812: Not supported")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2814: Not supported")
@pytest.mark.skipif(
    vendor_name == "enflame",
    reason=(
        "GCU flash attention forward does not apply dropout: debug_softmax "
        "contains no dropped entries, so dropout_ratio is 0 instead of dropout_p"
    ),
)
@pytest.mark.skipif(
    vendor_name == "tsingmicro",
    reason="dropout prune leaves no autotune configs (all tuned configs are num_warps=1)",
)
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize(
    ["batch", "num_head", "q_seq_len", "kv_seq_len"], DROPOUT_CONFIGS
)
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_fwd_dropout(
    batch, num_head, q_seq_len, kv_seq_len, head_size, is_causal, dtype
):
    device = torch_device_fn.current_device()
    q, k, v = make_input(
        batch, num_head, num_head, q_seq_len, kv_seq_len, head_size, dtype, device
    )
    scale = float(1.0 / np.sqrt(head_size))
    dropout_p = 0.2
    _, _, _, _, debug_softmax = gems_flash_fwd(
        q, k, v, scale, is_causal, dropout_p=dropout_p, return_debug_mask=True
    )

    dropout_ratio = torch.sum(debug_softmax < 0) / torch.sum(debug_softmax != 0)
    dropout_ratio = dropout_ratio.to("cpu")
    if vendor_name == "cambricon":
        dropout_ratio = dropout_ratio.item()
    np.testing.assert_allclose(dropout_ratio, dropout_p, rtol=5e-2)


# ---------------------------------------------------------------------------
# split-KV combine output addressing (Issue #6872)
#
# The combine grid flattens [batch, head, query] while the output is a BSHD view
# whose storage order is independent of that flattening. The tests below run the
# combine kernel directly on several valid output layouts, and through the public
# mha_fwd split path, checking both the numerical result and that no store
# escapes the logical output view.
# ---------------------------------------------------------------------------

SENTINEL = -123.0
DTYPES = [torch.float16, torch.bfloat16]
LAYOUTS = ["bshd", "bhsd_storage", "gapped"]


def _strides(layout, batch, seq, heads, dim):
    if layout == "bshd":
        return (seq * heads * dim, heads * dim, dim, 1)
    if layout == "bhsd_storage":
        # Head-major storage exposed as BSHD.
        return (heads * seq * dim, dim, seq * dim, 1)
    # Contiguous rows separated by a hole plus a leading offset.
    return (seq * (heads * dim + 16) + 32, heads * dim + 16, dim, 1)


def make_output(batch, seq, heads, dim, dtype, layout):
    strides = _strides(layout, batch, seq, heads, dim)
    extent = (
        (batch - 1) * strides[0]
        + (seq - 1) * strides[1]
        + (heads - 1) * strides[2]
        + dim
    )
    # Pad the backing allocation so that the old, incorrect stores stay inside
    # it; holes and the trailing guard are checked afterwards.
    size = extent + batch * heads * seq * dim + 16 * strides[1]
    backing = torch.full((size,), SENTINEL, dtype=dtype, device=flag_gems.device)
    out = backing.as_strided((batch, seq, heads, dim), strides)
    occupied = torch.zeros(size, dtype=torch.bool)
    occupied.as_strided((batch, seq, heads, dim), strides).fill_(True)
    return out, backing, occupied


def assert_no_stray_writes(backing, occupied):
    assert torch.all(backing.cpu()[~occupied] == SENTINEL)


def make_splits(batch, seq, heads, dim, splits):
    generator = torch.Generator().manual_seed(17)
    partial = torch.randn((splits, batch, heads, seq, dim), generator=generator)
    lse = torch.randn((splits, batch, heads, seq), generator=generator)
    # An empty KV partition must contribute zero to the weighted output.
    lse[-1, ..., 0] = -float("inf")
    return partial, lse


def combine_reference(partial, lse):
    weights = torch.softmax(lse, dim=0)
    out = (partial * weights[..., None]).sum(0).permute(0, 2, 1, 3)
    return out, torch.logsumexp(lse, dim=0)


def launch_combine(out, final_lse, partial, lse, block_m):
    splits, batch, heads, seq, dim = partial.shape
    flash_fwd_splitkv_combine_kernel[((batch * heads * seq + block_m - 1) // block_m,)](
        out_ptr=out,
        lse_ptr=final_lse,
        out_splits_ptr=partial,
        lse_splits_ptr=lse,
        head_size=dim,
        out_split_stride=partial.stride(0),
        lse_split_stride=lse.stride(0),
        out_b_stride=out.stride(0),
        out_s_stride=out.stride(1),
        out_h_stride=out.stride(2),
        n_splits=splits,
        BLOCK_M=block_m,
        BLOCK_K=triton.next_power_of_2(dim),
        q_total=batch * heads * seq,
        MAX_N_SPLITS=triton.next_power_of_2(splits),
        num_heads=heads,
        seqlen_q=seq,
    )


# `flash_kernel`/`flash_api` also name the implementation files these tests
# cover, so tools/test-op.sh can select them by marker when ops/flash_kernel.py
# or ops/flash_api.py changes.
@KUNLUNXIN_SPLITKV_SKIP
@pytest.mark.flash_kernel
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "batch,seq,heads,dim,splits,block_m",
    [
        (1, 256, 16, 96, 2, 8),
        (2, 17, 3, 64, 3, 8),
        (2, 5, 3, 32, 5, 16),
        (1, 9, 2, 128, 2, 4),
    ],
)
def test_splitkv_combine_output_layout(
    batch, seq, heads, dim, splits, block_m, layout, dtype
):
    partial_cpu, lse_cpu = make_splits(batch, seq, heads, dim, splits)
    expected, expected_lse = combine_reference(partial_cpu, lse_cpu)

    out, backing, occupied = make_output(batch, seq, heads, dim, dtype, layout)
    partial = partial_cpu.to(flag_gems.device)
    lse = lse_cpu.to(flag_gems.device)
    final_lse = torch.empty((batch, heads, seq), device=flag_gems.device)

    launch_combine(out, final_lse, partial, lse, block_m)

    torch.testing.assert_close(out.cpu(), expected.to(dtype), atol=0.016, rtol=0.016)
    torch.testing.assert_close(final_lse.cpu(), expected_lse, atol=1e-5, rtol=1e-5)
    assert_no_stray_writes(backing, occupied)


@KUNLUNXIN_SPLITKV_SKIP
@pytest.mark.flash_kernel
@pytest.mark.flash_attention_forward
@pytest.mark.skipif(
    flag_gems.device != "cuda", reason="Requires CUDA-compatible graphs"
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["bshd", "bhsd_storage"])
def test_splitkv_combine_graph_replay(layout, dtype):
    partial_cpu, lse_cpu = make_splits(2, 17, 3, 96, 3)
    partial, lse = [x.to(flag_gems.device) for x in (partial_cpu, lse_cpu)]
    out, backing, occupied = make_output(2, 17, 3, 96, dtype, layout)
    final_lse = torch.empty((2, 3, 17), device=flag_gems.device)

    # Compile outside capture and warm up on the capture stream.
    launch_combine(out, final_lse, partial, lse, 8)
    stream = torch_device_fn.Stream()
    stream.wait_stream(torch_device_fn.current_stream())
    with torch_device_fn.stream(stream):
        launch_combine(out, final_lse, partial, lse, 8)
    torch_device_fn.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_combine(out, final_lse, partial, lse, 8)

    for step in range(2):
        changed_partial = partial_cpu + step + 1
        changed_lse = lse_cpu.clone()
        changed_lse[0] += step + 0.5
        partial.copy_(changed_partial)
        lse.copy_(changed_lse)
        backing.fill_(SENTINEL)
        graph.replay()
        stream.synchronize()

        expected, expected_lse = combine_reference(changed_partial, changed_lse)
        torch.testing.assert_close(
            out.cpu(), expected.to(dtype), atol=0.016, rtol=0.016
        )
        torch.testing.assert_close(final_lse.cpu(), expected_lse, atol=1e-5, rtol=1e-5)
        assert_no_stray_writes(backing, occupied)


@KUNLUNXIN_SPLITKV_SKIP
@pytest.mark.flash_api
@pytest.mark.flash_attention_forward
@pytest.mark.skipif(
    vendor_name == "ascend",
    reason="Generic mha_fwd requires CUDA device properties and pipeline support",
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_splitkv_mha_output_layout(monkeypatch, layout, dtype):
    """`mha_fwd` selects split-KV on its own; only the device SM count is
    overridden so that the choice is deterministic. The real split and combine
    kernels still run.
    """
    batch, seq, heads, dim, kv_seq = 2, 17, 3, 96, 256
    generator = torch.Generator().manual_seed(23)
    q_cpu = torch.randn((batch, seq, heads, dim), generator=generator).to(dtype)
    k_cpu = torch.randn((batch, kv_seq, heads, dim), generator=generator).to(dtype)
    v_cpu = torch.randn((batch, kv_seq, heads, dim), generator=generator).to(dtype)
    q, k, v = [x.to(flag_gems.device) for x in (q_cpu, k_cpu, v_cpu)]
    out, backing, occupied = make_output(batch, seq, heads, dim, dtype, layout)

    tasks = batch * heads * triton.cdiv(seq, flash_api.block_m_splitkv_heuristic(dim))
    get_properties = flash_api.torch_device_fn.get_device_properties

    class DeviceProperties:
        # Force at least two KV splits without depending on the device SM count.
        multi_processor_count = tasks * 2

        def __init__(self, properties):
            self.properties = properties

        def __getattr__(self, name):
            return getattr(self.properties, name)

    monkeypatch.setattr(
        flash_api.torch_device_fn,
        "get_device_properties",
        lambda *args, **kwargs: DeviceProperties(get_properties(*args, **kwargs)),
    )

    observed_splits = []
    original = flash_api.flash_fwd_splitkv_combine_kernel

    class ObserveCombine:
        def __getitem__(self, grid):
            def run(**kwargs):
                observed_splits.append(kwargs["n_splits"])
                return original[grid](**kwargs)

            return run

    monkeypatch.setattr(flash_api, "flash_fwd_splitkv_combine_kernel", ObserveCombine())

    result = flash_api.mha_fwd(
        q, k, v, out, None, 0.0, dim**-0.5, False, -1, -1, 0.0, False
    )
    assert observed_splits and all(n > 1 for n in observed_splits)

    scores = torch.einsum("bqhd,bkhd->bhqk", q_cpu.float(), k_cpu.float()) * dim**-0.5
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v_cpu.float())
    torch.testing.assert_close(
        result[0].cpu(), expected.to(dtype), atol=0.02, rtol=0.02
    )
    torch.testing.assert_close(
        result[4].cpu(), scores.logsumexp(-1), atol=0.02, rtol=0.02
    )
    assert result[0].data_ptr() == out.data_ptr()
    assert_no_stray_writes(backing, occupied)


@KUNLUNXIN_SPLITKV_SKIP
@pytest.mark.flash_kernel
@pytest.mark.flash_attention_forward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["bshd", "gapped"])
def test_splitkv_combine_all_masked_rows(layout, dtype):
    """Rows whose KV splits are all empty (LSE == -inf) must emit 0 output and
    -inf LSE instead of NaN from (-inf) - (-inf) and 0 / 0, while leaving
    partially-masked and fully-valid peer rows unaffected.
    """
    batch, seq, heads, dim, splits, block_m = 2, 17, 3, 64, 4, 8
    partial_cpu, lse_cpu = make_splits(batch, seq, heads, dim, splits)
    # Mark batch 0 completely masked (all splits -inf) and batch 1 partially masked
    # on selected queries so one launch exercises all-masked, partial, and full rows.
    lse_cpu[:, 0, :, :] = float("-inf")
    lse_cpu[:, 1, 0, :5] = float("-inf")
    lse_cpu[1:, 1, 1, 5:10] = float("-inf")

    # Compute exact reference: masked rows have zero output and -inf LSE.
    all_masked = torch.isneginf(lse_cpu).all(dim=0)
    safe_lse = lse_cpu.masked_fill(all_masked.unsqueeze(0), 0.0)
    weights = torch.softmax(safe_lse.double(), dim=0)
    weights = weights.masked_fill(all_masked.unsqueeze(0), 0.0)
    expected = (partial_cpu.double() * weights[..., None]).sum(0).permute(0, 2, 1, 3)
    expected_lse = torch.logsumexp(lse_cpu.double(), dim=0).float()

    out, backing, occupied = make_output(batch, seq, heads, dim, dtype, layout)
    partial = partial_cpu.to(flag_gems.device)
    lse = lse_cpu.to(flag_gems.device)
    final_lse = torch.empty((batch, heads, seq), device=flag_gems.device)

    launch_combine(out, final_lse, partial, lse, block_m)

    out_cpu = out.cpu()
    lse_out_cpu = final_lse.cpu()
    assert not torch.isnan(out_cpu).any()
    assert not torch.isnan(lse_out_cpu).any()
    torch.testing.assert_close(out_cpu, expected.to(dtype), atol=0.016, rtol=0.016)
    masked_bshd = all_masked.permute(0, 2, 1).unsqueeze(-1).expand_as(out_cpu)
    assert torch.all(out_cpu[masked_bshd] == 0)
    assert torch.all(torch.isneginf(lse_out_cpu[all_masked]))
    torch.testing.assert_close(
        lse_out_cpu[~all_masked], expected_lse[~all_masked], atol=1e-5, rtol=1e-5
    )
    assert_no_stray_writes(backing, occupied)


@KUNLUNXIN_SPLITKV_SKIP
@pytest.mark.flash_api
@pytest.mark.flash_attention_forward
@pytest.mark.skipif(
    vendor_name == "ascend",
    reason="Generic mha_fwd requires CUDA device properties and pipeline support",
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_splitkv_mha_causal_all_masked_rows(monkeypatch, dtype):
    """End-to-end `mha_fwd(..., is_causal=True)` with seqlen_q > seqlen_k:
    bottom-right causal masking leaves the leading `seqlen_q - seqlen_k` query
    rows with zero visible keys across every KV split, exercising the all-`-inf`
    guard inside `flash_fwd_splitkv_combine_kernel`.
    """
    batch, seq, heads, dim, kv_seq = 2, 288, 2, 64, 256
    generator = torch.Generator().manual_seed(31)
    q_cpu = torch.randn((batch, seq, heads, dim), generator=generator).to(dtype)
    k_cpu = torch.randn((batch, kv_seq, heads, dim), generator=generator).to(dtype)
    v_cpu = torch.randn((batch, kv_seq, heads, dim), generator=generator).to(dtype)
    q, k, v = [x.to(flag_gems.device) for x in (q_cpu, k_cpu, v_cpu)]
    out, backing, occupied = make_output(batch, seq, heads, dim, dtype, "bshd")

    tasks = batch * heads * triton.cdiv(seq, flash_api.block_m_splitkv_heuristic(dim))
    get_properties = flash_api.torch_device_fn.get_device_properties

    class DeviceProperties:
        # Force at least two KV splits deterministically across devices.
        multi_processor_count = tasks * 2

        def __init__(self, properties):
            self.properties = properties

        def __getattr__(self, name):
            return getattr(self.properties, name)

    monkeypatch.setattr(
        flash_api.torch_device_fn,
        "get_device_properties",
        lambda *args, **kwargs: DeviceProperties(get_properties(*args, **kwargs)),
    )

    observed_splits = []
    original = flash_api.flash_fwd_splitkv_combine_kernel

    class ObserveCombine:
        def __getitem__(self, grid):
            def run(**kwargs):
                observed_splits.append(kwargs["n_splits"])
                return original[grid](**kwargs)

            return run

    monkeypatch.setattr(flash_api, "flash_fwd_splitkv_combine_kernel", ObserveCombine())

    result = flash_api.mha_fwd(
        q, k, v, out, None, 0.0, dim**-0.5, True, -1, -1, 0.0, False
    )
    assert observed_splits and all(n > 1 for n in observed_splits)

    expected_out, expected_lse = dense_flash_attention_ref(
        q_cpu, k_cpu, v_cpu, dim**-0.5, is_causal=True
    )
    actual_out = result[0].cpu()
    actual_lse = result[4].cpu()
    assert not torch.isnan(actual_out).any()
    assert not torch.isnan(actual_lse).any()
    assert torch.all(actual_out[:, : seq - kv_seq] == 0)
    assert torch.all(torch.isneginf(actual_lse[:, :, : seq - kv_seq]))
    torch.testing.assert_close(actual_out, expected_out.to(dtype), atol=0.02, rtol=0.02)
    torch.testing.assert_close(
        actual_lse[:, :, seq - kv_seq :],
        expected_lse[:, :, seq - kv_seq :],
        atol=0.02,
        rtol=0.02,
    )
    assert_no_stray_writes(backing, occupied)


# Ascend attention regressions for UB limits, padded heads, and tail handling.


@pytest.mark.flash_attn_varlen_func
@pytest.mark.flash_attention_backward
@pytest.mark.flash_api
@pytest.mark.flash_kernel
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend attention regression")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 72, 128, 256])
def test_ascend_varlen_forward_backward_padded_heads(dtype, causal, head_dim):
    # Irregular lengths exercise both masked and interior KV tiles, plus the
    # early return for shorter sequences. Four query heads also exercise GQA.
    lengths = [7, 65, 257]
    heads, kv_heads = 4, 2
    torch.manual_seed(17)
    total = sum(lengths)
    cpu_inputs = [
        torch.randn(total, h, head_dim).to(dtype).float().requires_grad_()
        for h in (heads, kv_heads, kv_heads)
    ]
    q, k, v = [x.detach().to(device=flag_gems.device, dtype=dtype) for x in cpu_inputs]
    cu_cpu = torch.tensor([0, 7, 72, total], dtype=torch.int32)
    cu = cu_cpu.to(flag_gems.device)
    out, lse = flag_gems.flash_attn_varlen_func(
        q,
        k,
        v,
        max(lengths),
        cu,
        max(lengths),
        cu,
        causal=causal,
        return_softmax_lse=True,
    )

    ref_out, ref_lse = [], []
    for start, end in zip(cu_cpu.tolist()[:-1], cu_cpu.tolist()[1:]):
        qr, kr, vr = [x[start:end].transpose(0, 1) for x in cpu_inputs]
        kr = kr.repeat_interleave(heads // kv_heads, dim=0)
        vr = vr.repeat_interleave(heads // kv_heads, dim=0)
        scores = qr @ kr.transpose(-1, -2) * head_dim**-0.5
        if causal:
            mask = torch.ones(end - start, end - start, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        ref_out.append((scores.softmax(-1) @ vr).transpose(0, 1))
        ref_lse.append(scores.logsumexp(-1))
    ref_out = torch.cat(ref_out)
    ref_lse = torch.cat(ref_lse, dim=1)
    atol, rtol = (0.02, 0.02) if dtype == torch.bfloat16 else (0.003, 0.003)
    torch.testing.assert_close(out.cpu().float(), ref_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=0.002, rtol=0.002)

    grad_cpu = torch.randn_like(ref_out).to(dtype).float()
    ref_out.backward(grad_cpu)
    grads = flag_gems.flash_attention_backward(
        grad_cpu.to(device=flag_gems.device, dtype=dtype),
        q,
        k,
        v,
        out,
        lse.contiguous(),
        cu,
        cu,
        max(lengths),
        max(lengths),
        0.0,
        causal,
        None,
        None,
        scale=head_dim**-0.5,
    )
    for name, actual, source in zip(("dq", "dk", "dv"), grads, cpu_inputs):
        torch.testing.assert_close(
            actual.cpu().float(),
            source.grad,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"{name}: {msg}",
        )


@pytest.mark.scaled_dot_product_attention_forward
@pytest.mark.scaled_dot_product_attention_backward
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend attention regression")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "head_dim,seq_len,heads,kv_heads",
    [
        (16, 65, 2, 2),
        (64, 65, 4, 2),
        (128, 65, 4, 2),
        (256, 65, 6, 1),
        (256, 256, 6, 1),
    ],
)
def test_ascend_dense_forward_backward(
    dtype, causal, head_dim, seq_len, heads, kv_heads
):
    # Qwen's local text heads are Q:KV=6:1 with D=256. Tail lengths also
    # exercise masked dO loads in the backward diagonal and interior tiles.
    torch.manual_seed(29)
    cpu_inputs = [
        torch.randn(1, h, seq_len, head_dim).to(dtype).float().requires_grad_()
        for h in (heads, kv_heads, kv_heads)
    ]
    q, k, v = [x.detach().to(device=flag_gems.device, dtype=dtype) for x in cpu_inputs]
    out, lse_log2 = flag_gems.scaled_dot_product_attention_forward(
        q, k, v, is_causal=causal, enable_gqa=True
    )
    qr, kr, vr = cpu_inputs
    kr = kr.repeat_interleave(heads // kv_heads, dim=1)
    vr = vr.repeat_interleave(heads // kv_heads, dim=1)
    scores = qr @ kr.transpose(-1, -2) * head_dim**-0.5
    if causal:
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    ref_out = scores.softmax(-1) @ vr
    atol, rtol = (0.03, 0.03) if dtype == torch.bfloat16 else (0.004, 0.004)
    torch.testing.assert_close(out.cpu().float(), ref_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        lse_log2.cpu() * math.log(2), scores.logsumexp(-1), atol=0.002, rtol=0.002
    )
    grad_cpu = torch.randn_like(ref_out).to(dtype).float()
    ref_out.backward(grad_cpu)
    grads = flag_gems.scaled_dot_product_attention_backward(
        grad_cpu.to(device=flag_gems.device, dtype=dtype),
        q,
        k,
        v,
        out,
        lse_log2,
        is_causal=causal,
        enable_gqa=True,
    )
    for name, actual, source in zip(("dq", "dk", "dv"), grads, cpu_inputs):
        torch.testing.assert_close(
            actual.cpu().float(),
            source.grad,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"{name}: {msg}",
        )


if vendor_name == "enflame":
    # tools/run_tests.py selects tests by the operator-id marker.
    _enflame_flash_attention_mark = pytest.mark.flash_attention.mark
    for _test_fn in (
        test__flash_attention_forward,
        test_hygon_fp32_flash_attention_forward,
        test_hygon_fp32_flash_attention_negative_logit_sentinel,
        test_sparse_attention,
        test_flash_attention_foward_nonsquare_qk,
        test_flash_attention_forward_gqa_alibi_softcap,
        test_flash_attention_foward_splitkv,
        test_flash_attention_foward_swa,
        test_flash_fwd_dropout,
        test_splitkv_combine_output_layout,
        test_splitkv_combine_graph_replay,
        test_splitkv_mha_output_layout,
        test_ascend_varlen_forward_backward_padded_heads,
        test_ascend_dense_forward_backward,
    ):
        _test_fn.pytestmark.insert(0, _enflame_flash_attention_mark)


@pytest.mark.underscore_flash_attention_forward
@pytest.mark.skipif(vendor_name != "hygon", reason="Torch-FL Hygon device alias")
def test_hygon_boxed_flash_device(monkeypatch):
    from types import SimpleNamespace

    from flag_gems.runtime.backend._hygon.ops.flash_api import CHECK_DEVICE

    monkeypatch.setattr(flag_gems, "device", "flagos")
    for device in ("flagos", "cuda"):
        CHECK_DEVICE(SimpleNamespace(device=SimpleNamespace(type=device, index=1)))
    with pytest.raises(AssertionError):
        CHECK_DEVICE(torch.empty(1, device="cpu"))
