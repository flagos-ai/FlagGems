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

import logging
from typing import Optional

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops._ctc_loss import _prepare
from flag_gems.ops.ctc_loss import (
    _REDUCTION_NONE,
    _REDUCTION_SUM,
    _lengths_to_tensor,
    _logaddexp,
    _logaddexp3,
    _reduction_enum,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _ctc_loss_bar(dummy):
    # XPU cluster SMEM barrier: SM-scoped mfence + set sync group + sync_group.
    # (The default tl.debug_barrier on this backend lowers to a full mfence(7) +
    # csr_set_sync_group which is several us slower per call; SM-scoped sync is
    # sufficient for the on-chip alpha double buffer and lets the GM output
    # stores/copies overlap instead of being drained every step.)
    tl.inline_asm_elementwise(
        asm="mfence { sm }; csr_set csr3, $1; sync_group; add.s $0, $1, $1;",
        constraints="=r,r",
        args=[dummy],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ctc_loss_forward_kernel(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    target_offsets,
    neg_log_likelihood,
    log_alpha_desc,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """CTC forward alpha recursion, one program per batch.

    The alpha[t] row is kept in a shared-memory (SMEM) double buffer.  State s
    only reads alpha[t-1][s], [s-1], [s-2], so the t-loop is the only serial
    dependency; the state dimension is processed in parallel by the program's
    cores.  Cross-iteration visibility of the SMEM buffer is guaranteed by the
    SM-scoped barrier (see ``_ctc_loss_bar``).  The full log_alpha lattice is
    streamed out with TMA bulk copies (``tle.gpu.copy``) instead of per-element
    GM stores.
    """
    batch = tl.program_id(0)
    states = tl.arange(0, BLOCK_S)

    input_len = tl.load(input_lengths + batch).to(tl.int32)
    target_len = tl.load(target_lengths + batch).to(tl.int32)
    state_count = target_len * 2 + 1
    valid = states < state_count

    is_blank_state = (states % 2) == 0
    target_index = (states - 1) // 2
    target_mask = (target_index >= 0) & (target_index < target_len)
    tsafe = tl.where(target_mask, target_index, 0)

    if TARGET_1D:
        target_origin = tl.load(target_offsets + batch).to(tl.int32)
    else:
        target_origin = batch * MAX_TARGET

    tv = tl.load(targets + target_origin + tsafe)
    tv = tl.where(target_mask, tv, BLANK)
    labels = tl.where(is_blank_state, BLANK, tv).to(tl.int32)

    ti_prev = tl.maximum(target_index - 1, 0)
    tv_prev = tl.load(targets + target_origin + ti_prev)
    tv_prev = tl.where(target_index > 0, tv_prev, BLANK)
    skip_allowed = (~is_blank_state) & (target_index > 0) & (tv != tv_prev)

    bar_dummy = tl.full((BLOCK_S,), 65535, tl.int32)
    buf0 = tle.gpu.alloc([BLOCK_S], tl.float32, layout=None, scope=tle.gpu.smem)
    buf1 = tle.gpu.alloc([BLOCK_S], tl.float32, layout=None, scope=tle.gpu.smem)
    row_base = batch * T * BLOCK_S

    init = (states == 0) | ((states == 1) & (target_len > 0))
    logp0 = tl.load(log_probs + batch * C + labels).to(tl.float32)
    alpha0 = tl.where(init & (input_len > 0), logp0, -float("inf"))
    tl.store(tle.gpu.local_ptr(buf0, (states,)), alpha0)
    _ctc_loss_bar(bar_dummy)
    tle.gpu.copy(buf0, log_alpha_desc, [BLOCK_S], [row_base])
    _ctc_loss_bar(bar_dummy)

    alpha_prev = alpha0
    for tp in tl.range(1, input_len, 2):
        s1 = states - 1
        a1 = tl.load(tle.gpu.local_ptr(buf0, (tl.maximum(s1, 0),))).to(tl.float32)
        a1 = tl.where(s1 >= 0, a1, -float("inf"))
        s2 = states - 2
        a2 = tl.load(tle.gpu.local_ptr(buf0, (tl.maximum(s2, 0),))).to(tl.float32)
        a2 = tl.where(s2 >= 0, a2, -float("inf"))
        acc = _logaddexp3(alpha_prev, a1, a2, skip_allowed)
        logp = tl.load(log_probs + tp * N * C + batch * C + labels).to(tl.float32)
        alpha = tl.where(valid & (tp < input_len), acc + logp, -float("inf"))
        tl.store(tle.gpu.local_ptr(buf1, (states,)), alpha)
        _ctc_loss_bar(bar_dummy)
        tle.gpu.copy(buf1, log_alpha_desc, [BLOCK_S], [row_base + tp * BLOCK_S])
        _ctc_loss_bar(bar_dummy)
        alpha_prev = alpha
        if tp + 1 < input_len:
            a1 = tl.load(tle.gpu.local_ptr(buf1, (tl.maximum(s1, 0),))).to(tl.float32)
            a1 = tl.where(s1 >= 0, a1, -float("inf"))
            a2 = tl.load(tle.gpu.local_ptr(buf1, (tl.maximum(s2, 0),))).to(tl.float32)
            a2 = tl.where(s2 >= 0, a2, -float("inf"))
            acc = _logaddexp3(alpha_prev, a1, a2, skip_allowed)
            logp = tl.load(log_probs + (tp + 1) * N * C + batch * C + labels).to(
                tl.float32
            )
            alpha = tl.where(valid & (tp + 1 < input_len), acc + logp, -float("inf"))
            tl.store(tle.gpu.local_ptr(buf0, (states,)), alpha)
            _ctc_loss_bar(bar_dummy)
            tle.gpu.copy(
                buf0, log_alpha_desc, [BLOCK_S], [row_base + (tp + 1) * BLOCK_S]
            )
            _ctc_loss_bar(bar_dummy)
            alpha_prev = alpha

    if input_len <= 0:
        loss = tl.where(target_len == 0, 0.0, float("inf"))
    else:
        use_buf0 = ((input_len - 1) % 2) == 0
        row0 = tl.load(tle.gpu.local_ptr(buf0, (states,))).to(tl.float32)
        row1 = tl.load(tle.gpu.local_ptr(buf1, (states,))).to(tl.float32)
        last_row = tl.where(use_buf0, row0, row1)
        last = tl.sum(tl.where(states == state_count - 1, last_row, 0.0), axis=0)
        prev_last = tl.sum(tl.where(states == state_count - 2, last_row, 0.0), axis=0)
        prev_last = tl.where(target_len > 0, prev_last, -float("inf"))
        loss = -_logaddexp(last, prev_last)
    tl.store(neg_log_likelihood + batch, loss)


@triton.jit
def _ctc_loss_forward_kernel_scalar(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    target_offsets,
    neg_log_likelihood,
    log_alpha,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Scalar fallback (per-(t,s) serial), used only for tiny state spaces."""
    batch = tl.program_id(0)

    input_len = tl.load(input_lengths + batch).to(tl.int32)
    target_len = tl.load(target_lengths + batch).to(tl.int32)
    state_count = target_len * 2 + 1

    if TARGET_1D:
        target_origin = tl.load(target_offsets + batch).to(tl.int32)
    else:
        target_origin = batch * MAX_TARGET

    alpha_base = log_alpha + batch * T * STATE_COUNT_MAX

    for s in tl.range(0, STATE_COUNT_MAX):
        if s < state_count:
            is_blank = (s % 2) == 0
            ti = (s - 1) // 2
            tmask = (ti >= 0) & (ti < target_len)
            tsafe = tl.where(tmask, ti, 0)
            tv = tl.load(targets + target_origin + tsafe)
            tv = tl.where(tmask, tv, BLANK)
            label_s = tl.where(is_blank, BLANK, tv).to(tl.int32)

            init = (s == 0) | ((s == 1) & (target_len > 0))
            logp0 = tl.load(log_probs + batch * C + label_s).to(tl.float32)
            alpha0 = tl.where(init & (input_len > 0), logp0, -float("inf"))
            tl.store(alpha_base + s, alpha0)

    for t in tl.range(1, input_len):
        for s in tl.range(0, STATE_COUNT_MAX):
            if s < state_count:
                is_blank = (s % 2) == 0
                ti = (s - 1) // 2
                tmask = (ti >= 0) & (ti < target_len)
                tsafe = tl.where(tmask, ti, 0)
                tv = tl.load(targets + target_origin + tsafe)
                tv = tl.where(tmask, tv, BLANK)
                label_s = tl.where(is_blank, BLANK, tv).to(tl.int32)

                a0 = tl.load(alpha_base + (t - 1) * STATE_COUNT_MAX + s).to(tl.float32)

                s1 = s - 1
                a1 = tl.load(
                    alpha_base + (t - 1) * STATE_COUNT_MAX + tl.maximum(s1, 0)
                ).to(tl.float32)
                a1 = tl.where(s1 >= 0, a1, -float("inf"))

                s2 = s - 2
                ti2 = ti - 1
                tmask2 = (ti2 >= 0) & (ti2 < target_len)
                tsafe2 = tl.where(tmask2, ti2, 0)
                tv2 = tl.load(targets + target_origin + tsafe2)
                tv2 = tl.where(tmask2, tv2, BLANK)
                skip_allowed = (~is_blank) & (ti > 0) & (tv != tv2)
                a2 = tl.load(
                    alpha_base + (t - 1) * STATE_COUNT_MAX + tl.maximum(s2, 0)
                ).to(tl.float32)
                a2 = tl.where(s2 >= 0, a2, -float("inf"))

                acc = _logaddexp3(a0, a1, a2, skip_allowed)
                logp = tl.load(log_probs + t * N * C + batch * C + label_s).to(
                    tl.float32
                )
                tl.store(alpha_base + t * STATE_COUNT_MAX + s, acc + logp)

    if input_len <= 0:
        loss = tl.where(target_len == 0, 0.0, float("inf"))
    else:
        last_t = input_len - 1
        last_s = state_count - 1
        last = tl.load(alpha_base + last_t * STATE_COUNT_MAX + last_s).to(tl.float32)
        prev_s = state_count - 2
        prev_last = tl.load(alpha_base + last_t * STATE_COUNT_MAX + prev_s).to(
            tl.float32
        )
        prev_last = tl.where(target_len > 0, prev_last, -float("inf"))
        loss = -_logaddexp(last, prev_last)

    tl.store(neg_log_likelihood + batch, loss)


@triton.jit
def _zero_inf_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Zero out infinite entries (``zero_infinity`` semantics, mirrors ATen's
    ``masked_fill(loss.isinf(), 0)``) without host-side torch compute calls."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(tl.abs(x) == float("inf"), 0.0, x)
    tl.store(out_ptr + offs, x, mask=mask)


def _ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = 0,
    zero_infinity: bool = False,
):
    logger.debug("GEMS_KUNLUNXIN _CTC_LOSS")

    setup = _prepare(log_probs, targets, input_lengths, target_lengths, blank)
    batch_size = setup.batch_size
    original_dtype = setup.original_dtype
    unbatched = setup.unbatched
    state_count_max = setup.state_count_max
    work_log_probs = setup.work_log_probs
    work_targets = setup.work_targets
    work_input_lengths = setup.work_input_lengths
    work_target_lengths = setup.work_target_lengths
    work_target_offsets = setup.work_target_offsets
    target_stride = setup.target_stride
    target_1d = setup.target_1d
    block_s = setup.block_s
    T = work_log_probs.shape[0]

    raw_neg_log_likelihood = torch.empty(
        (batch_size,), dtype=torch.float32, device=log_probs.device
    )

    with torch_device_fn.device(log_probs.device):
        if block_s >= 32:
            # Fast path: SMEM double-buffered recursion + TMA log_alpha output.
            log_alpha = torch.empty(
                (batch_size, T, block_s),
                dtype=torch.float32,
                device=log_probs.device,
            )
            log_alpha_desc = TensorDescriptor.from_tensor(
                log_alpha.view(-1), block_shape=[block_s]
            )
            _ctc_loss_forward_kernel[(batch_size,)](
                work_log_probs,
                work_targets,
                work_input_lengths,
                work_target_lengths,
                work_target_offsets,
                raw_neg_log_likelihood,
                log_alpha_desc,
                T,
                batch_size,
                work_log_probs.shape[2],
                target_stride,
                state_count_max,
                blank,
                target_1d,
                block_s,
                num_warps=1,
            )
            # log_alpha here is a non-contiguous slice of the padded scratch
            # buffer, while the scalar fallback below returns contiguous
            # storage.  Backward tolerates the layout only through
            # _prepare_backward's silent copy; a large-target
            # (block_s >= 32) forward+backward case would pin this contract.
            log_alpha = log_alpha[:, :, :state_count_max]
        else:
            # Tiny state space fallback (scalar kernel, exact-size storage).
            log_alpha = torch.empty(
                (batch_size, T, state_count_max),
                dtype=torch.float32,
                device=log_probs.device,
            )
            _ctc_loss_forward_kernel_scalar[(batch_size,)](
                work_log_probs,
                work_targets,
                work_input_lengths,
                work_target_lengths,
                work_target_offsets,
                raw_neg_log_likelihood,
                log_alpha,
                T,
                batch_size,
                work_log_probs.shape[2],
                target_stride,
                state_count_max,
                blank,
                target_1d,
                block_s,
            )

    neg_log_likelihood = raw_neg_log_likelihood

    if unbatched:
        neg_log_likelihood = neg_log_likelihood.squeeze(0)
        log_alpha = log_alpha.squeeze(0)

    if neg_log_likelihood.dtype != original_dtype:
        neg_log_likelihood = neg_log_likelihood.to(original_dtype)
    if log_alpha.dtype != original_dtype:
        log_alpha = log_alpha.to(original_dtype)

    return neg_log_likelihood, log_alpha


def _ctc_loss_out(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = 0,
    zero_infinity: bool = False,
    *,
    out0: Optional[torch.Tensor] = None,
    out1: Optional[torch.Tensor] = None,
):
    logger.debug("GEMS_KUNLUNXIN _CTC_LOSS_OUT")

    neg_log_likelihood, log_alpha = _ctc_loss(
        log_probs, targets, input_lengths, target_lengths, blank, zero_infinity
    )
    if zero_infinity:
        # mirror ctc_loss(): _ctc_loss itself leaves -inf losses untouched, so
        # the out overload must apply the same zeroing here.
        zeroed = torch.empty_like(neg_log_likelihood)
        n_el = neg_log_likelihood.numel()
        with torch_device_fn.device(neg_log_likelihood.device):
            _zero_inf_kernel[((n_el + 1023) // 1024,)](
                neg_log_likelihood, zeroed, n_el, BLOCK=1024
            )
        neg_log_likelihood = zeroed

    if out0 is not None:
        if out0.shape != neg_log_likelihood.shape:
            out0.resize_(neg_log_likelihood.shape)
        out0.copy_(neg_log_likelihood)
    else:
        out0 = neg_log_likelihood

    if out1 is not None:
        if out1.shape != log_alpha.shape:
            out1.resize_(log_alpha.shape)
        out1.copy_(log_alpha)
    else:
        out1 = log_alpha

    return out0, out1


class _CtcLossFunctionXPU(torch.autograd.Function):
    """XPU CTC loss autograd Function."""

    @staticmethod
    def forward(
        ctx,
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction="mean",
        zero_infinity=False,
    ):
        reduction_enum = _reduction_enum(reduction)
        # save_for_backward only accepts tensors, so normalize the int[] length
        # overloads to device tensors before anything is stashed on ctx.
        input_lengths = _lengths_to_tensor(
            input_lengths, log_probs.device, "input_lengths"
        )
        target_lengths = _lengths_to_tensor(
            target_lengths, log_probs.device, "target_lengths"
        )
        neg_log_likelihood, log_alpha = _ctc_loss(
            log_probs, targets, input_lengths, target_lengths, blank, zero_infinity
        )
        raw_nll = neg_log_likelihood
        if zero_infinity:
            zeroed = torch.empty_like(neg_log_likelihood)
            n_el = neg_log_likelihood.numel()
            with torch_device_fn.device(neg_log_likelihood.device):
                _zero_inf_kernel[((n_el + 1023) // 1024,)](
                    neg_log_likelihood, zeroed, n_el, BLOCK=1024
                )
            neg_log_likelihood = zeroed
        if reduction_enum == _REDUCTION_NONE:
            output = neg_log_likelihood
        elif reduction_enum == _REDUCTION_SUM:
            output = neg_log_likelihood.sum()
        else:
            setup = _prepare(log_probs, targets, input_lengths, target_lengths, blank)
            denom = setup.work_target_lengths.clamp_min(1).to(neg_log_likelihood.dtype)
            output = (neg_log_likelihood / denom).mean()
        ctx.save_for_backward(
            log_probs, targets, input_lengths, target_lengths, raw_nll, log_alpha
        )
        ctx.blank = blank
        ctx.reduction = reduction_enum
        ctx.zero_infinity = zero_infinity
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from ._ctc_loss_backward import _ctc_loss_backward

        log_probs, targets, input_lengths, target_lengths, raw_nll, log_alpha = (
            ctx.saved_tensors
        )
        grad_output = grad_output.contiguous()
        if ctx.reduction == _REDUCTION_NONE:
            grad = grad_output
        elif ctx.reduction == _REDUCTION_SUM:
            grad = grad_output.expand(raw_nll.numel()).contiguous()
        else:
            setup = _prepare(
                log_probs, targets, input_lengths, target_lengths, ctx.blank
            )
            N = log_probs.shape[1] if log_probs.ndim == 3 else 1
            denom = setup.work_target_lengths.clamp_min(1).to(torch.float32) * N
            grad = (grad_output / denom).contiguous()
        grad_log_probs = _ctc_loss_backward(
            grad,
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            raw_nll,
            log_alpha,
            ctx.blank,
            ctx.zero_infinity,
        )
        return grad_log_probs, None, None, None, None, None, None


def ctc_loss(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    blank=0,
    reduction="mean",
    zero_infinity=False,
):
    logger.debug("GEMS_KUNLUNXIN CTC_LOSS")
    return _CtcLossFunctionXPU.apply(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank,
        reduction,
        zero_infinity,
    )
