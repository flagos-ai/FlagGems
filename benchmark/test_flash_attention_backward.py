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

import json
import logging
import math
from functools import lru_cache
from importlib.metadata import version

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import set_philox_state

from . import base

_SAFE_HEAD_SIZES = (64, 128)
_NATIVE_SDPA_BHSD = flag_gems.vendor_name in ("hygon", "thead")
# torch_gcu ships no GCU kernel for aten::_efficient_attention_forward; only a
# CPU fallback is registered, so the native saved-state forward is unavailable.
_ENFLAME_NO_ATEN_EFFICIENT_FORWARD = flag_gems.vendor_name == "enflame"


def _is_unsafe_decode_causal(seq_len: int, is_causal: bool) -> bool:
    return seq_len == 1 and is_causal


def _device_index(device) -> int:
    if isinstance(device, int):
        return device
    d = torch.device(device)
    if d.index is not None:
        return d.index
    return torch_device_fn.current_device()


def _ascend_missing_flash_kernel(op):
    return flag_gems.vendor_name == "ascend" and not (
        torch._C._dispatch_has_kernel_for_dispatch_key(f"aten::_{op}", "PrivateUse1")
    )


@lru_cache(None)
def _metax_flash_unavailable():
    # MACA can register the ATen symbol even in builds without FlashAttention.
    q = torch.zeros((1, 128, 4, 64), dtype=torch.float16, device=flag_gems.device)
    try:
        torch.ops.aten._flash_attention_forward.default(
            q, q, q, None, None, 128, 128, 0.0, False, False
        )
    except RuntimeError as exc:
        if "USE_FLASH_ATTENTION was not enabled for build" not in str(exc):
            raise
        return str(exc)
    return None


@pytest.fixture
def flash_backward_baseline(monkeypatch):
    if flag_gems.vendor_name == "metax" and _metax_flash_unavailable():
        monkeypatch.setattr(base.Config, "skip_native", True)
        monkeypatch.setattr(
            base.Config, "native_baseline_skip_reason", _metax_flash_unavailable()
        )
        return
    if flag_gems.vendor_name == "enflame":
        monkeypatch.setattr(base.Config, "skip_native", True)
        monkeypatch.setattr(
            base.Config,
            "native_baseline_skip_reason",
            "torch_gcu has no PrivateUse1 kernel for "
            "aten::_flash_attention_backward, so only the Triton candidate "
            "is benchmarked",
        )
        return
    for op in ("flash_attention_forward", "flash_attention_backward"):
        if _ascend_missing_flash_kernel(op):
            monkeypatch.setattr(base.Config, "skip_native", True)
            monkeypatch.setattr(
                base.Config,
                "native_baseline_skip_reason",
                f"No Ascend kernel for aten::_{op}",
            )
            break


if flag_gems.vendor_name == "metax":
    import triton
    import triton.language as tl

    from flag_gems.runtime.backend._metax.ops.flash_attention_backward import (
        _metax_keep,
    )
    from flag_gems.utils.random_utils import philox_backend_seed_offset

    @triton.jit
    def _metax_dropout_mask(rng, dst, b, sq, sk, heads: tl.constexpr, threshold):
        h = tl.program_id(0)
        m = tl.program_id(1) * 32 + tl.arange(0, 32)
        n = tl.program_id(2) * 32 + tl.arange(0, 32)
        keep = _metax_keep(rng, b, h, m, n, sk, heads, threshold)
        tl.store(
            dst + (h * sq + m[:, None]) * sk + n[None, :],
            keep,
            (m[:, None] < sq) & (n[None, :] < sk),
        )


def _metax_saved_state(
    q,
    k,
    v,
    cu_q,
    cu_k,
    max_q,
    max_k,
    dropout,
    causal,
    debug,
    *,
    scale,
    window_size_left=None,
    window_size_right=None,
):
    # Build the state on device before entering the backward timer.
    heads = q.shape[-2]
    batch = q.shape[0] if cu_q is None else cu_q.numel() - 1
    rng = torch.tensor(
        philox_backend_seed_offset(batch * heads * 32 if dropout else 0),
        device=q.device,
        dtype=torch.int64,
    )
    unused = torch.empty((), dtype=torch.int64, device=q.device)
    if cu_q is None:
        parts = zip(q, k, v)
    else:
        qlens, klens = (cu.diff().tolist() for cu in (cu_q, cu_k))
        parts = zip(q.split(qlens), k.split(klens), v.split(klens))
    outputs, stats = [], []
    for b, (qb, kb, vb) in enumerate(parts):
        sq, sk = len(qb), len(kb)
        group = heads // kb.shape[1]
        keys, values = (
            x.transpose(0, 1).float().repeat_interleave(group, 0) for x in (kb, vb)
        )
        if dropout:
            keep = torch.empty((heads, sq, sk), device=q.device, dtype=torch.float32)
            _metax_dropout_mask[(heads, triton.cdiv(sq, 32), triton.cdiv(sk, 32))](
                rng, keep, b, sq, sk, heads, math.floor((1 - dropout) * 255)
            )
        # Bound temporary score storage for S8192. Keep probabilities in
        # FP32 through the value product, including BF16 cancellation cases.
        rows = torch.arange(sq, device=q.device) + sk - sq
        cols = torch.arange(sk, device=q.device)
        out_parts, lse_parts = [], []
        for start in range(0, sq, 512):
            block = slice(start, start + 512)
            scores = qb[block].transpose(0, 1).float() @ keys.transpose(1, 2) * scale
            if window_size_left is not None:
                scores.masked_fill_(
                    cols < rows[block, None] - window_size_left, -torch.inf
                )
            if causal or window_size_right is not None:
                right = 0 if causal else window_size_right
                scores.masked_fill_(cols > rows[block, None] + right, -torch.inf)
            lse = torch.logsumexp(scores, -1)
            lse.masked_fill_(lse == -torch.inf, torch.inf)
            probs = torch.exp(scores - lse.unsqueeze(-1))
            if dropout:
                probs *= keep[:, block] / (1 - dropout)
            out_parts.append((probs @ values).transpose(0, 1).to(q.dtype))
            lse_parts.append(lse)
        outputs.append(torch.cat(out_parts))
        stats.append(torch.cat(lse_parts, 1))
    if cu_q is None:
        return torch.stack(outputs), torch.stack(stats), rng, unused, None
    return torch.cat(outputs), torch.cat(stats, 1), rng, unused, None


def _flash_backward_saved_forward(*args, **kwargs):
    if flag_gems.vendor_name == "metax" and _metax_flash_unavailable():
        return _metax_saved_state(*args, **kwargs)
    if _ascend_missing_flash_kernel("flash_attention_forward"):
        return flag_gems.flash_attention_forward(*args, **kwargs)
    return torch.ops.aten._flash_attention_forward.default(*args, **kwargs)


def flash_attn_forward_native(
    Q,
    K,
    V,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
    window_size_left=-1,
    window_size_right=-1,
):
    scale = (
        softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(Q.shape[-1]))
    )

    kwargs = dict(scale=scale)
    if window_size_left >= 0:
        kwargs["window_size_left"] = window_size_left
    if window_size_right >= 0:
        kwargs["window_size_right"] = window_size_right

    output, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
        Q,
        K,
        V,
        None,
        None,
        Q.shape[2] if flag_gems.vendor_name == "mthreads" else Q.shape[1],
        K.shape[2] if flag_gems.vendor_name == "mthreads" else K.shape[1],
        dropout_p,
        is_causal,
        False,
        **kwargs,
    )
    return output, lse, rng_state, unused


def sdp_flash_attn_forward_native(
    Q,
    K,
    V,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
):
    B, H, S_q, D = Q.shape
    _, _, S_k, _ = K.shape

    Q_fa = Q.transpose(1, 2).contiguous()
    K_fa = K.transpose(1, 2).contiguous()
    V_fa = V.transpose(1, 2).contiguous()

    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(D))

    # GCU aten _flash_attention_forward returns rng_state=None, so use the
    # FlagGems forward to build the saved backward state on enflame.
    if flag_gems.vendor_name == "enflame":
        forward = flag_gems.flash_attention_forward
    else:
        forward = torch.ops.aten._flash_attention_forward
    output, lse, rng_state, philox_offset, _ = forward(
        Q_fa,
        K_fa,
        V_fa,
        None,
        None,
        S_q,
        S_k,
        dropout_p,
        is_causal,
        False,
        scale=scale,
    )
    if flag_gems.vendor_name == "iluvatar" and rng_state.ndim == 0:
        # CoreX returns the scalar seed and offset in separate slots.
        philox_seed = rng_state
    else:
        philox_seed, philox_offset = rng_state[0], rng_state[1]

    out = output.transpose(1, 2).contiguous()
    return out, lse.float(), philox_seed, philox_offset


def cudnn_attn_forward_native(
    Q,
    K,
    V,
    attn_bias=None,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
):
    scale = (
        softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(Q.shape[-1]))
    )

    results = torch.ops.aten._scaled_dot_product_cudnn_attention(
        Q,
        K,
        V,
        attn_bias,
        compute_log_sumexp=True,
        dropout_p=dropout_p,
        is_causal=is_causal,
        return_debug_mask=False,
        scale=scale,
    )
    out = results[0]
    lse_4d = results[1]
    philox_seed = results[2]
    philox_offset = results[3]

    lse = lse_4d.float()
    return out, lse, philox_seed, philox_offset


def efficient_attn_forward_native(
    Q,
    K,
    V,
    bias=None,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
):
    Q_fa = Q.permute(0, 2, 1, 3).contiguous()
    K_fa = K.permute(0, 2, 1, 3).contiguous()
    V_fa = V.permute(0, 2, 1, 3).contiguous()

    scale = (
        softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(Q.shape[-1]))
    )

    results = torch.ops.aten._efficient_attention_forward(
        Q_fa,
        K_fa,
        V_fa,
        bias,
        None,
        None,
        Q.shape[2],
        K.shape[2],
        dropout_p=dropout_p,
        custom_mask_type=1 if is_causal else 0,
        compute_log_sumexp=True,
        scale=scale,
    )
    out_fa = results[0]
    lse_aligned = results[1]
    philox_seed = results[2]
    philox_offset = results[3]

    out = out_fa.permute(0, 2, 1, 3).contiguous()
    lse = lse_aligned[:, :, : Q.shape[2]].float()
    return out, lse_aligned.float(), lse, philox_seed, philox_offset


def efficient_attn_sdp_forward_native(
    Q,
    K,
    V,
    attn_bias=None,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
):
    scale = (
        softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(Q.shape[-1]))
    )

    results = torch.ops.aten._scaled_dot_product_efficient_attention(
        Q,
        K,
        V,
        attn_bias,
        compute_log_sumexp=True,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )
    out = results[0]
    lse = results[1]
    philox_seed = results[2]
    philox_offset = results[3]

    actual_seq_len = Q.shape[2]
    lse_clipped = lse[:, :, :actual_seq_len].float().contiguous()
    return out, lse_clipped, philox_seed, philox_offset


def _missing_attention_baseline(exc):
    detail = str(exc)
    return any(
        message in detail
        for message in (
            "USE_FLASH_ATTENTION was not enabled",
            "USE_MEM_EFF_ATTENTION was not enabled",
            "not compiled with cuDNN Flash Attention enabled",
        )
    ) or (
        isinstance(exc, NotImplementedError)
        and detail.startswith(
            (
                "Could not run 'aten::_flash_attention_",
                "Could not run 'aten::_efficient_attention_",
                "Could not run 'aten::_scaled_dot_product_flash_attention",
                "Could not run 'aten::_scaled_dot_product_cudnn_attention",
                "Could not run 'aten::_scaled_dot_product_efficient_attention",
            )
        )
    )


class _AttentionBackwardBenchmark(base.GenericBenchmark):
    def get_input_iter(self, dtype):
        inputs = super().get_input_iter(dtype)
        ppu_cudnn = (
            flag_gems.vendor_name == "thead"
            and self.op_name == "scaled_dot_product_cudnn_attention_backward"
        )
        if flag_gems.vendor_name not in ("metax", "hygon") and not ppu_cudnn:
            yield from inputs
            return

        # A native forward is required to construct the saved backward state.
        # Probe the matching backward separately, outside the timed section.
        while True:
            try:
                sample = next(inputs)
            except StopIteration:
                return
            except RuntimeError as exc:
                unsupported_descriptor = ppu_cudnn and (
                    "SetAttribute CUDNN_ATTR_TENSOR_IS_BY_VALUE Failed cudnn_status: "
                    "ACDNN_STATUS_BAD_PARAM" in str(exc)
                )
                if not (unsupported_descriptor or _missing_attention_baseline(exc)):
                    raise
                pytest.skip(
                    f"Native baseline: N/A (saved forward state unavailable: {exc})"
                )

            if not base.Config.skip_native:
                args, kwargs = self.unpack_to_args_kwargs(sample)
                try:
                    self.torch_op(*args, **kwargs)
                except RuntimeError as exc:
                    if not _missing_attention_baseline(exc):
                        raise
                    with pytest.MonkeyPatch.context() as local:
                        local.setattr(base.Config, "skip_native", True)
                        local.setattr(
                            base.Config, "native_baseline_skip_reason", str(exc)
                        )
                        yield sample
                    continue
            yield sample


class FlashAttentionBackwardBenchmark(_AttentionBackwardBenchmark):
    aggregate_results_by_dtype = True

    def record_shapes(self, *args, **kwargs):
        query = args[1]
        case = [query.size(0), query.size(2), args[8], args[9], query.size(3), args[11]]
        # MThreads builds BHSD tensors; the other input factories use BSHD.
        if flag_gems.vendor_name == "mthreads":
            case[1] = query.size(1)
        return {
            "case": case,
            "baseline_key": json.dumps({"case": case}, sort_keys=True),
        }

    def __init__(self, *args, causal, head_size, **kwargs):
        self.causal = causal
        self.head_size = head_size
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = []

        for head_size in _SAFE_HEAD_SIZES:
            for is_causal in (False, True):
                self.shapes.append((4, 16, 1024, 1024, head_size, is_causal))
                self.shapes.append((2, 16, 2048, 2048, head_size, is_causal))

        for seq_len in (1024, 2048, 4096, 8192):
            self.shapes.append((2, 16, seq_len, seq_len, 128, False))
            self.shapes.append((2, 16, seq_len, seq_len, 128, True))

        for num_heads in (8, 16, 32, 64):
            self.shapes.append((2, num_heads, 2048, 2048, 128, False))
            self.shapes.append((2, num_heads, 2048, 2048, 128, True))

        for batch in (1, 2, 4, 8):
            self.shapes.append((batch, 16, 2048, 2048, 128, False))

        self.shapes.append((1, 8, 4096, 4096, 128, False))
        self.shapes.append((1, 8, 4096, 4096, 128, True))
        self.shapes.append((2, 16, 4096, 4096, 128, False))
        self.shapes.append((2, 16, 4096, 4096, 128, True))
        self.shapes.append((4, 16, 4096, 4096, 128, False))
        self.shapes.append((4, 16, 4096, 4096, 128, True))
        self.shapes.append((1, 32, 4096, 4096, 128, False))
        self.shapes.append((2, 32, 2048, 2048, 64, False))
        self.shapes = [
            shape
            for shape in self.shapes
            if shape[-2:] == (self.head_size, self.causal)
        ]

    def set_more_shapes(self):
        return None


def flash_attention_backward_input_fn(config, dtype, device):
    batch, num_heads, q_seq_len, kv_seq_len, head_size, is_causal = config
    scale = 1.0 / math.sqrt(head_size)

    dev_idx = _device_index(device)
    set_philox_state(1234567890, 0, dev_idx)

    Q = torch.empty(
        batch, q_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K = torch.empty(
        batch, kv_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V = torch.empty(
        batch, kv_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    dOut = torch.randn(
        batch, q_seq_len, num_heads, head_size, dtype=dtype, device=device
    )
    if flag_gems.vendor_name == "mthreads":
        Q, K, V, dOut = (t.transpose(1, 2).contiguous() for t in (Q, K, V, dOut))

    out, lse, rng_state, unused, _ = _flash_backward_saved_forward(
        Q, K, V, None, None, q_seq_len, kv_seq_len, 0.0, is_causal, False, scale=scale
    )
    yield (
        dOut,
        Q,
        K,
        V,
        out,
        lse,
        None,
        None,
        q_seq_len,
        kv_seq_len,
        0.0,
        is_causal,
        rng_state,
        unused,
        {"scale": scale},
    )


def _flash_attn_bwd_gems(
    dOut_bshd,
    Q_bshd,
    K_bshd,
    V_bshd,
    out_bshd,
    lse,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    rng_state,
    unused,
    scale=None,
):
    return flag_gems.flash_attention_backward(
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        out_bshd,
        lse,
        cum_seq_q=cum_seq_q,
        cum_seq_k=cum_seq_k,
        max_q=max_q,
        max_k=max_k,
        dropout_p=dropout_p,
        is_causal=is_causal,
        rng_state=rng_state,
        unused=unused,
        scale=scale,
    )


@pytest.mark.usefixtures("flash_backward_baseline")
@pytest.mark.flash_attention_backward
@pytest.mark.parametrize("causal", (False, True), ids=("noncausal", "causal"))
@pytest.mark.parametrize("head_size", _SAFE_HEAD_SIZES, ids=lambda dim: f"d{dim}")
def test_perf_flash_attention_backward(causal, head_size):
    bench = FlashAttentionBackwardBenchmark(
        op_name="flash_attention_backward",
        input_fn=flash_attention_backward_input_fn,
        torch_op=torch.ops.aten._flash_attention_backward.default,
        dtypes=[torch.float16, torch.bfloat16],
        causal=causal,
        head_size=head_size,
    )
    bench.set_gems(_flash_attn_bwd_gems)
    bench.run()


_FLASH_BWD_NATIVE_FAMILIES = {
    "dense-p0": [
        ("dense", (128,), (128,), 4, 4, 64, 0.0, False, None, None),
        ("dense", (256,), (256,), 8, 2, 80, 0.0, True, None, None),
    ],
    "dense-dropout": [
        ("dense", (128,), (128,), 4, 4, 64, 0.25, False, None, None),
        ("dense", (128,), (256,), 8, 2, 80, 0.25, True, None, None),
    ],
    "varlen-p0": [
        ("varlen", (64, 128), (128, 64), 4, 2, 64, 0.0, False, None, None),
        ("varlen", (65, 127), (127, 65), 8, 2, 80, 0.0, False, 2, 5),
    ],
    "varlen-dropout": [
        ("varlen", (64, 128), (128, 64), 4, 2, 64, 0.25, False, None, None),
        ("varlen", (65, 127), (127, 65), 8, 2, 80, 0.25, False, 2, 5),
    ],
}


class FlashAttentionBackwardNativeFamilyBenchmark(_AttentionBackwardBenchmark):
    aggregate_results_by_dtype = True

    def __init__(self, *args, family, case_index, **kwargs):
        self.family = family
        self.case_index = case_index
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [_FLASH_BWD_NATIVE_FAMILIES[self.family][self.case_index]]

    def set_more_shapes(self):
        return None


class _IxFlashBackwardBenchmark(FlashAttentionBackwardNativeFamilyBenchmark):
    def get_input_iter(self, dtype):
        # Each family node measures one input per dtype. The generator's
        # temporary native setting is gone by the time _emit_result runs.
        self._native_reason = None
        for sample in super().get_input_iter(dtype):
            self._native_reason = base.Config.native_baseline_skip_reason
            yield sample

    def _emit_result(self, dtype, metrics):
        if not self._native_reason:
            return super()._emit_result(dtype, metrics)
        with pytest.MonkeyPatch.context() as local:
            local.setattr(
                base.Config, "native_baseline_skip_reason", self._native_reason
            )
            return super()._emit_result(dtype, metrics)


if flag_gems.vendor_name == "iluvatar":
    import triton
    import triton.language as tl

    from flag_gems.runtime.backend._iluvatar.ops.flash_attention_backward import (
        _corex_flash_dropout,
    )

    @triton.jit
    def _ix_local_dropout_mask(
        seed, offset, dst, batch, sq, sk, heads: tl.constexpr, prob, inv_keep
    ):
        h = tl.program_id(0)
        m = tl.program_id(1) * 32 + tl.arange(0, 32)
        n = tl.program_id(2) * 32 + tl.arange(0, 32)
        keep = _corex_flash_dropout(
            seed, offset, batch, h, m, n, sk, heads, prob, inv_keep
        )
        tl.store(
            dst + (h * sq + m[:, None]) * sk + n[None, :],
            keep,
            (m[:, None] < sq) & (n[None, :] < sk),
        )


def _ix_local_saved_state(q, k, v, q_lengths, k_lengths, left, right, dropout_p):
    """Build unpadded local state on device when IxAttn rejects the window."""
    seed = torch.tensor(12345, device=q.device, dtype=torch.int64)
    offset = torch.zeros_like(seed)
    heads, dim = q.shape[1:]
    group = heads // k.shape[1]
    outputs, stats = [], []
    for b, (qb, kb, vb) in enumerate(
        zip(q.split(q_lengths), k.split(k_lengths), v.split(k_lengths))
    ):
        sq, sk = qb.shape[0], kb.shape[0]
        rows = torch.arange(sq, device=q.device)[:, None] + sk - sq
        cols = torch.arange(sk, device=q.device)[None, :]
        valid = (cols >= rows - left) & (cols <= rows + right)
        keys = kb.transpose(0, 1).float().repeat_interleave(group, dim=0)
        values = vb.transpose(0, 1).float().repeat_interleave(group, dim=0)
        scores = (qb.transpose(0, 1).float() @ keys.transpose(1, 2)) * dim**-0.5
        scores.masked_fill_(~valid, -torch.inf)
        lse = torch.logsumexp(scores, dim=-1).masked_fill(~valid.any(-1), torch.inf)
        probs = torch.exp(scores - lse.unsqueeze(-1))
        if dropout_p:
            mask = torch.empty_like(probs)
            _ix_local_dropout_mask[(heads, triton.cdiv(sq, 32), triton.cdiv(sk, 32))](
                seed, offset, mask, b, sq, sk, heads, dropout_p, 1.0 / (1.0 - dropout_p)
            )
            probs *= mask
        outputs.append((probs @ values).transpose(0, 1).to(q.dtype))
        stats.append(-lse * math.log2(math.e))
    return torch.cat(outputs), torch.cat(stats, dim=1), seed, offset


def flash_attention_backward_native_family_input_fn(config, dtype, device):
    layout, q_lengths, k_lengths, hq, hkv, dim, dropout_p, causal, left, right = config
    packed = layout == "varlen"
    q_shape = (sum(q_lengths), hq, dim) if packed else (1, q_lengths[0], hq, dim)
    kv_shape = (sum(k_lengths), hkv, dim) if packed else (1, k_lengths[0], hkv, dim)
    Q = torch.randn(q_shape, dtype=dtype, device=device) * 0.1
    K = torch.randn(kv_shape, dtype=dtype, device=device) * 0.1
    V = torch.randn(kv_shape, dtype=dtype, device=device) * 0.1
    dOut = torch.randn(q_shape, dtype=dtype, device=device)
    if not packed and flag_gems.vendor_name == "mthreads":
        Q, K, V, dOut = (t.transpose(1, 2).contiguous() for t in (Q, K, V, dOut))
    cu_q = cu_k = None
    if packed:
        cu_q = torch.tensor(
            (0, *torch.tensor(q_lengths).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        cu_k = torch.tensor(
            (0, *torch.tensor(k_lengths).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
    kwargs = {"scale": dim**-0.5}
    if left is not None:
        kwargs["window_size_left"] = left
    if right is not None:
        kwargs["window_size_right"] = right
    with pytest.MonkeyPatch.context() as local:
        try:
            out, lse, rng_state, unused, _ = _flash_backward_saved_forward(
                Q,
                K,
                V,
                cu_q,
                cu_k,
                max(q_lengths),
                max(k_lengths),
                dropout_p,
                causal,
                False,
                **kwargs,
            )
        except RuntimeError as exc:
            if not (
                flag_gems.vendor_name == "iluvatar"
                and packed
                and not causal
                and left is not None
                and right is not None
                and str(exc).startswith(
                    "Ixattnbkd error,  when calling `ixAttnBkdFlashAttnForward("
                )
            ):
                raise
            torch_device_fn.synchronize()
            local.setattr(base.Config, "skip_native", True)
            reason = "IxAttn rejected unpadded local forward state"
            local.setattr(base.Config, "native_baseline_skip_reason", reason)
            logging.getLogger(__name__).warning(
                "Native baseline N/A (%s): %s", dtype, reason
            )
            out, lse, rng_state, unused = _ix_local_saved_state(
                Q, K, V, q_lengths, k_lengths, left, right, dropout_p
            )
        yield (
            dOut,
            Q,
            K,
            V,
            out,
            lse,
            cu_q,
            cu_k,
            max(q_lengths),
            max(k_lengths),
            dropout_p,
            causal,
            rng_state,
            unused,
            kwargs,
        )


def _flash_family_param(family, index, case):
    marks = ()
    if flag_gems.vendor_name == "mthreads" and family == "dense-dropout":
        from torch_musa.core import mudnn

        q_heads, kv_heads = case[3:5]
        if (
            q_heads != kv_heads
            and mudnn.version() == 3400
            and "S5000" in torch.musa.get_device_name()
        ):
            marks = pytest.mark.skip_native(
                vendors="mthreads",
                reason="MuDNN 3400 dense GQA dropout backward returns incorrect gradients on S5000",
            )
    return pytest.param(family, index, id=f"{family}-case{index}", marks=marks)


@pytest.mark.flash_attention_backward
@pytest.mark.usefixtures("flash_backward_baseline")
@pytest.mark.parametrize(
    "family,case_index",
    [
        _flash_family_param(family, index, case)
        for family, cases in _FLASH_BWD_NATIVE_FAMILIES.items()
        for index, case in enumerate(cases)
    ],
)
def test_perf_flash_attention_backward_native_families(family, case_index):
    if flag_gems.vendor_name == "ascend" and family.endswith("dropout"):
        pytest.skip("Ascend flash backward has no saved dropout RNG mapping")
    if (
        flag_gems.vendor_name == "hygon"
        and "dtk2604" in version("torch")
        and family.startswith("varlen")
    ):
        pytest.skip("DTK 26.04 native varlen forward SIGSEGV in isolated probe")
    if flag_gems.vendor_name == "mthreads" and family.startswith("varlen"):
        if family == "varlen-dropout":
            pytest.skip("torch_musa 2.9.1 MuDNN native varlen dropout fails")
        if case_index == 1:
            pytest.skip("torch_musa 2.9.1 native FlashAttention rejects local windows")
    if (
        flag_gems.vendor_name == "iluvatar"
        and torch.__version__ == "2.7.1"
        and family == "varlen-p0"
        and case_index == 1
    ):
        pytest.skip("CoreX 4.4 native unpadded FlashAttention rejects local windows")
    benchmark_cls = (
        _IxFlashBackwardBenchmark
        if flag_gems.vendor_name == "iluvatar"
        else FlashAttentionBackwardNativeFamilyBenchmark
    )
    bench = benchmark_cls(
        op_name="flash_attention_backward",
        input_fn=flash_attention_backward_native_family_input_fn,
        torch_op=torch.ops.aten._flash_attention_backward.default,
        dtypes=[torch.float16, torch.bfloat16],
        family=family,
        case_index=case_index,
    )
    bench.set_gems(flag_gems.flash_attention_backward)
    bench.run()


class SdpFlashAttentionBackwardBenchmark(_AttentionBackwardBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = []
        for head_size in _SAFE_HEAD_SIZES:
            for is_causal in (False, True):
                self.shapes.append((4, 8, 1024, head_size, is_causal))
        for batch, num_heads, seq_len in (
            (1, 1, 128),
            (2, 4, 256),
            (4, 8, 512),
            (2, 16, 512),
            (1, 32, 1024),
            (8, 8, 256),
            (1, 8, 2048),
        ):
            self.shapes.append((batch, num_heads, seq_len, 128, False))
            self.shapes.append((batch, num_heads, seq_len, 128, True))
        for num_heads in (8, 16, 32):
            self.shapes.append((1, num_heads, 1, 128, False))
            self.shapes.append((4, num_heads, 1, 128, False))
        for seq_len in (17, 65, 129, 513, 1025):
            self.shapes.append((2, 8, seq_len, 64, False))

    def set_more_shapes(self):
        return None


def sdp_flash_attn_bwd_input_fn(config, dtype, device):
    batch, num_heads, seq_len, head_size, is_causal = config
    if _is_unsafe_decode_causal(seq_len, is_causal):
        return
    scale = 1.0 / math.sqrt(head_size)

    dev_idx = _device_index(device)
    set_philox_state(1234567890, 0, dev_idx)

    Q = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    dOut = torch.randn(batch, num_heads, seq_len, head_size, dtype=dtype, device=device)

    if _NATIVE_SDPA_BHSD:
        # Keep the matching SDPA producer's output layout and RNG ABI.
        saved = torch.ops.aten._scaled_dot_product_flash_attention(
            Q, K, V, 0.0, is_causal, False, scale=scale
        )
        out, lse, cum_seq_q, cum_seq_k = saved[:4]
        philox_seed, philox_offset = saved[6:8]
    else:
        cum_seq_q = cum_seq_k = None
        out, lse, philox_seed, philox_offset = sdp_flash_attn_forward_native(
            Q,
            K,
            V,
            is_causal=is_causal,
            softmax_scale=scale,
        )

    Q_bshd = Q.transpose(1, 2).contiguous()
    K_bshd = K.transpose(1, 2).contiguous()
    V_bshd = V.transpose(1, 2).contiguous()
    out_bshd = out.transpose(1, 2)
    if not _NATIVE_SDPA_BHSD:
        out_bshd = out_bshd.contiguous()
    dOut_bshd = dOut.transpose(1, 2).contiguous()

    yield (
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        out_bshd,
        lse,
        cum_seq_q,
        cum_seq_k,
        seq_len,
        seq_len,
        0.0,
        is_causal,
        philox_seed,
        philox_offset,
        {"scale": scale},
    )


def _sdp_flash_attn_bwd_aten(
    dOut_bshd,
    Q_bshd,
    K_bshd,
    V_bshd,
    out_bshd,
    lse,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    philox_seed,
    philox_offset,
    scale=None,
):
    inputs = (dOut_bshd, Q_bshd, K_bshd, V_bshd, out_bshd)
    if _NATIVE_SDPA_BHSD or flag_gems.vendor_name == "enflame":
        # GCU aten SDPA flash backward expects the canonical BHSD layout.
        inputs = tuple(tensor.transpose(1, 2) for tensor in inputs)
    return torch.ops.aten._scaled_dot_product_flash_attention_backward(
        *inputs,
        lse,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        philox_seed,
        philox_offset,
        scale=scale,
    )


def _sdp_flash_attn_bwd_gems(
    dOut_bshd,
    Q_bshd,
    K_bshd,
    V_bshd,
    out_bshd,
    lse,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    philox_seed,
    philox_offset,
    scale=None,
):
    return flag_gems.ops.scaled_dot_product_flash_attention_backward(
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        out_bshd,
        lse,
        cum_seq_q=None,
        cum_seq_k=None,
        max_q=max_q,
        max_k=max_k,
        dropout_p=dropout_p,
        is_causal=is_causal,
        philox_seed=philox_seed,
        philox_offset=philox_offset,
        scale=scale,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.scaled_dot_product_flash_attention_backward
@pytest.mark.parametrize("is_causal", [False, True])
def test_perf_scaled_dot_product_flash_attention_backward(is_causal):
    def input_fn(config, dtype, device):
        batch, num_heads, seq_len, head_size, _ = config
        if _is_unsafe_decode_causal(seq_len, is_causal):
            return
        yield from sdp_flash_attn_bwd_input_fn(
            (batch, num_heads, seq_len, head_size, is_causal), dtype, device
        )

    bench = SdpFlashAttentionBackwardBenchmark(
        op_name="scaled_dot_product_flash_attention_backward",
        input_fn=input_fn,
        torch_op=_sdp_flash_attn_bwd_aten,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(_sdp_flash_attn_bwd_gems)
    bench.run()


class CudnnAttentionBackwardBenchmark(_AttentionBackwardBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = []

        for head_size in _SAFE_HEAD_SIZES:
            for is_causal in (False, True):
                self.shapes.append((4, 16, 1024, head_size, is_causal, False))
                self.shapes.append((2, 16, 2048, head_size, is_causal, False))

        for head_size in (64, 128):
            self.shapes.append((2, 8, 512, head_size, False, True))
            self.shapes.append((2, 8, 1024, head_size, False, True))

        for batch, num_heads, seq_len in (
            (4, 8, 512),
            (2, 16, 512),
            (4, 16, 1024),
            (1, 32, 1024),
            (8, 8, 1024),
            (1, 8, 2048),
            (2, 16, 2048),
        ):
            self.shapes.append((batch, num_heads, seq_len, 128, False, False))
            self.shapes.append((batch, num_heads, seq_len, 128, True, False))

        self.shapes.append((1, 8, 4096, 64, False, False))
        self.shapes.append((1, 8, 4096, 128, False, False))
        self.shapes.append((1, 8, 4096, 128, True, False))
        self.shapes.append((2, 16, 4096, 128, False, False))
        self.shapes.append((4, 16, 4096, 128, False, False))

    def set_more_shapes(self):
        return None


def cudnn_attn_bwd_input_fn(config, dtype, device):
    batch, num_heads, seq_len, head_size, is_causal, has_bias = config
    if _is_unsafe_decode_causal(seq_len, is_causal):
        return
    scale = 1.0 / math.sqrt(head_size)

    dev_idx = _device_index(device)
    set_philox_state(1234567890, 0, dev_idx)

    Q_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    dOut_bhsd = torch.randn(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    )
    bias = (
        torch.randn(batch, num_heads, seq_len, seq_len, device=device, dtype=dtype)
        * 0.1
        if has_bias
        else None
    )

    out_bhsd, lse, philox_seed, philox_offset = cudnn_attn_forward_native(
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias=bias,
        is_causal=is_causal,
        softmax_scale=scale,
    )

    yield (
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        out_bhsd,
        lse,
        philox_seed,
        philox_offset,
        bias,
        None,
        None,
        seq_len,
        seq_len,
        0.0,
        is_causal,
        {"scale": scale},
    )


def _cudnn_attn_bwd_aten(
    dOut_bhsd,
    Q_bhsd,
    K_bhsd,
    V_bhsd,
    out_bhsd,
    lse,
    philox_seed,
    philox_offset,
    attn_bias,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    scale=None,
):
    return torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        out_bhsd,
        lse,
        philox_seed,
        philox_offset,
        attn_bias,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        scale=scale,
    )


def _cudnn_attn_bwd_gems(
    dOut_bhsd,
    Q_bhsd,
    K_bhsd,
    V_bhsd,
    out_bhsd,
    lse,
    philox_seed,
    philox_offset,
    attn_bias,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    scale=None,
):
    # FlagGems Triton kernel expects 3-D lse (B, H, S); the forward now
    # returns the raw 4-D tensor so that the aten reference (cuDNN) is happy.
    lse_3d = lse.squeeze(-1) if lse.dim() == 4 else lse
    return flag_gems.ops.scaled_dot_product_cudnn_attention_backward(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        out_bhsd,
        lse_3d,
        philox_seed,
        philox_offset,
        attn_bias,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        scale=scale,
        bias_requires_grad=(attn_bias is not None),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for "
        "aten::_scaled_dot_product_cudnn_attention_backward, so only the Triton "
        "candidate is benchmarked"
    ),
)
@pytest.mark.scaled_dot_product_cudnn_attention_backward
def test_perf_scaled_dot_product_cudnn_attention_backward():
    bench = CudnnAttentionBackwardBenchmark(
        op_name="scaled_dot_product_cudnn_attention_backward",
        input_fn=cudnn_attn_bwd_input_fn,
        torch_op=_cudnn_attn_bwd_aten,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(_cudnn_attn_bwd_gems)
    bench.run()


class EfficientAttentionBackwardBenchmark(_AttentionBackwardBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = []

        for head_size in _SAFE_HEAD_SIZES:
            self.shapes.append((4, 16, 1024, head_size, 0, False, False))
            self.shapes.append((4, 16, 1024, head_size, 1, False, False))
            self.shapes.append((2, 16, 2048, head_size, 0, False, False))
            self.shapes.append((2, 16, 2048, head_size, 1, False, False))

        for head_size in (64, 128):
            self.shapes.append((2, 8, 512, head_size, 0, True, False))
            self.shapes.append((2, 8, 1024, head_size, 0, True, False))

        for batch, num_heads, seq_len in (
            (2, 16, 512),
            (4, 16, 1024),
            (1, 32, 1024),
            (8, 8, 1024),
            (1, 8, 2048),
            (2, 16, 2048),
        ):
            self.shapes.append((batch, num_heads, seq_len, 128, 0, False, False))
            self.shapes.append((batch, num_heads, seq_len, 128, 1, False, False))

        self.shapes.append((1, 8, 4096, 128, 0, False, False))
        self.shapes.append((1, 8, 4096, 64, 1, False, False))
        self.shapes.append((2, 16, 4096, 128, 0, False, False))
        self.shapes.append((4, 16, 4096, 128, 0, False, False))

    def set_more_shapes(self):
        return None


def efficient_attn_bwd_input_fn(config, dtype, device):
    batch, num_heads, seq_len, head_size, custom_mask_type, has_bias, _ = config
    is_causal = custom_mask_type == 1
    if _is_unsafe_decode_causal(seq_len, is_causal):
        return
    scale = 1.0 / math.sqrt(head_size)

    dev_idx = _device_index(device)
    set_philox_state(1234567890, 0, dev_idx)

    Q_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V_bhsd = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    bias = (
        torch.randn(batch, num_heads, seq_len, seq_len, device=device, dtype=dtype)
        * 0.1
        if has_bias
        else None
    )
    dOut_bhsd = torch.randn(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    )

    Q_bshd = Q_bhsd.permute(0, 2, 1, 3).contiguous()
    K_bshd = K_bhsd.permute(0, 2, 1, 3).contiguous()
    V_bshd = V_bhsd.permute(0, 2, 1, 3).contiguous()

    if _ENFLAME_NO_ATEN_EFFICIENT_FORWARD:
        # Only a CPU fallback is registered for the efficient-attention forward
        # on this vendor, so the saved state is produced by the flash forward
        # FlagGems implements here. It already returns BSHD output with an
        # (B, H, S) log-sum-exp, which is exactly what the Triton backward
        # consumes. The fused bias is not part of that forward; the backward
        # still sees it, and the measured work is unchanged.
        out_bshd, lse_aligned, rng_state, _ = flash_attn_forward_native(
            Q_bshd,
            K_bshd,
            V_bshd,
            is_causal=is_causal,
            softmax_scale=scale,
        )
        lse = lse_aligned
        # dropout_p is 0 here, so the backward never consumes the RNG state and
        # the forward reports None for it.
        philox_seed, philox_offset = (
            (None, None) if rng_state is None else (rng_state[0], rng_state[1])
        )
    else:
        (
            out_bhsd_tmp,
            lse_aligned,
            lse,
            philox_seed,
            philox_offset,
        ) = efficient_attn_forward_native(
            Q_bhsd,
            K_bhsd,
            V_bhsd,
            bias=bias,
            is_causal=is_causal,
            softmax_scale=scale,
        )
        out_bshd = out_bhsd_tmp.permute(0, 2, 1, 3).contiguous()

    dOut_bshd = dOut_bhsd.permute(0, 2, 1, 3).contiguous()

    yield (
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        bias,
        out_bshd,
        None,
        None,
        seq_len,
        seq_len,
        lse_aligned,
        0.0,
        philox_seed,
        philox_offset,
        custom_mask_type,
        has_bias,
        lse,
        {"scale": scale},
    )


def _efficient_attn_bwd_aten(
    dOut_bshd,
    Q_bshd,
    K_bshd,
    V_bshd,
    attn_bias,
    out_bshd,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    lse_aligned,
    dropout_p,
    philox_seed,
    philox_offset,
    custom_mask_type,
    bias_requires_grad,
    lse,
    scale=None,
):
    return torch.ops.aten._efficient_attention_backward(
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        attn_bias,
        out_bshd,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        lse_aligned,
        dropout_p,
        philox_seed,
        philox_offset,
        custom_mask_type,
        bias_requires_grad,
        scale=scale,
        num_splits_key=0,
    )


def _efficient_attn_bwd_gems(
    dOut_bshd,
    Q_bshd,
    K_bshd,
    V_bshd,
    attn_bias,
    out_bshd,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    lse_aligned,
    dropout_p,
    philox_seed,
    philox_offset,
    custom_mask_type,
    bias_requires_grad,
    lse,
    scale=None,
):
    return flag_gems.ops.efficient_attention_backward(
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        attn_bias,
        out_bshd,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        logsumexp=lse,
        dropout_p=dropout_p,
        philox_seed=philox_seed,
        philox_offset=philox_offset,
        custom_mask_type=custom_mask_type,
        bias_requires_grad=bias_requires_grad,
        scale=scale,
        num_splits_key=None,
        window_size=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for "
        "aten::_efficient_attention_backward, so the native baseline leg cannot "
        "run on this vendor"
    ),
)
@pytest.mark.efficient_attention_backward
def test_perf_efficient_attention_backward():
    bench = EfficientAttentionBackwardBenchmark(
        op_name="efficient_attention_backward",
        input_fn=efficient_attn_bwd_input_fn,
        torch_op=_efficient_attn_bwd_aten,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(_efficient_attn_bwd_gems)
    bench.run()


class SdpEfficientAttentionBackwardBenchmark(_AttentionBackwardBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = []
        _full_grad = (True, True, True, False)
        _bias_grad = (True, True, True, True)

        for head_size in _SAFE_HEAD_SIZES:
            for is_causal in (False, True):
                self.shapes.append(
                    (4, 16, 16, 1024, head_size, is_causal, False, _full_grad)
                )
                self.shapes.append(
                    (2, 16, 16, 2048, head_size, is_causal, False, _full_grad)
                )

        for mask in (
            (True, False, False, False),
            (False, True, False, False),
            (False, False, True, False),
            (True, True, False, False),
            (True, False, True, False),
            (False, True, True, False),
        ):
            self.shapes.append((2, 16, 16, 1024, 64, False, False, mask))

        for num_heads in (8, 16, 32):
            self.shapes.append(
                (2, num_heads, num_heads, 1024, 64, False, False, _full_grad)
            )
            self.shapes.append(
                (2, num_heads, num_heads, 1024, 128, True, False, _full_grad)
            )

        for seq_len in (512, 1024):
            self.shapes.append((2, 8, 8, seq_len, 64, False, True, _bias_grad))
            self.shapes.append((2, 8, 8, seq_len, 128, False, True, _bias_grad))

        for batch, num_heads, seq_len in (
            (2, 16, 512),
            (4, 16, 1024),
            (1, 32, 1024),
            (8, 8, 1024),
            (1, 8, 2048),
            (2, 16, 2048),
        ):
            self.shapes.append(
                (batch, num_heads, num_heads, seq_len, 128, False, False, _full_grad)
            )

        self.shapes.append((1, 8, 8, 4096, 128, False, False, _full_grad))
        self.shapes.append((1, 8, 8, 4096, 64, True, False, _full_grad))
        self.shapes.append((2, 16, 16, 4096, 128, False, False, _full_grad))
        self.shapes.append((4, 16, 16, 4096, 128, False, False, _full_grad))
        self.shapes.append((1, 32, 32, 4096, 128, False, False, _full_grad))

    def set_more_shapes(self):
        return None


def sdp_eff_attn_bwd_input_fn(config, dtype, device):
    batch, H_q, H_k, seq_len, head_size, is_causal, has_bias, grad_input_mask = config
    if _is_unsafe_decode_causal(seq_len, is_causal):
        return
    if H_q != H_k:
        return
    scale = 1.0 / math.sqrt(head_size)

    dev_idx = _device_index(device)
    set_philox_state(1234567890, 0, dev_idx)

    Q_bhsd = torch.empty(
        batch, H_q, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K_bhsd = torch.empty(
        batch, H_k, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V_bhsd = torch.empty(
        batch, H_k, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    dOut_bhsd = torch.randn(batch, H_q, seq_len, head_size, dtype=dtype, device=device)
    bias = (
        torch.randn(batch, H_q, seq_len, seq_len, device=device, dtype=dtype) * 0.1
        if has_bias
        else None
    )

    out_bhsd, lse, philox_seed, philox_offset = efficient_attn_sdp_forward_native(
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias=bias,
        is_causal=is_causal,
        softmax_scale=scale,
    )

    yield (
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        bias,
        out_bhsd,
        lse,
        philox_seed,
        philox_offset,
        0.0,
        list(grad_input_mask),
        is_causal,
        {"scale": scale},
    )


def _sdp_eff_attn_bwd_aten(
    dOut_bhsd,
    Q_bhsd,
    K_bhsd,
    V_bhsd,
    attn_bias,
    out_bhsd,
    logsumexp,
    philox_seed,
    philox_offset,
    dropout_p,
    grad_input_mask,
    is_causal,
    scale=None,
):
    return torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias,
        out_bhsd,
        logsumexp,
        philox_seed,
        philox_offset,
        dropout_p,
        list(grad_input_mask),
        is_causal,
        scale=scale,
    )


def _sdp_eff_attn_bwd_gems(
    dOut_bhsd,
    Q_bhsd,
    K_bhsd,
    V_bhsd,
    attn_bias,
    out_bhsd,
    logsumexp,
    philox_seed,
    philox_offset,
    dropout_p,
    grad_input_mask,
    is_causal,
    scale=None,
):
    return flag_gems.ops.scaled_dot_product_efficient_attention_backward(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias,
        out_bhsd,
        logsumexp,
        philox_seed=philox_seed,
        philox_offset=philox_offset,
        dropout_p=dropout_p,
        grad_input_mask=grad_input_mask,
        is_causal=is_causal,
        scale=scale,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.scaled_dot_product_efficient_attention_backward
def test_perf_scaled_dot_product_efficient_attention_backward():
    bench = SdpEfficientAttentionBackwardBenchmark(
        op_name="scaled_dot_product_efficient_attention_backward",
        input_fn=sdp_eff_attn_bwd_input_fn,
        torch_op=_sdp_eff_attn_bwd_aten,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(_sdp_eff_attn_bwd_gems)
    bench.run()
