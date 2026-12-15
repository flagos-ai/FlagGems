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

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


_REDUCTION_NONE = 0
# Upper bound for the per-state posterior scratch of the backward pass (see
# _ctc_loss_grad_reduce_kernel). Larger problems keep the in-kernel atomic accumulation.
_POST_SCRATCH_BYTES = 256 * 1024 * 1024
# Class chunk of the posterior->class reduction tile.
_POST_REDUCE_BLOCK_C = 32
# 24 SIPs per GCU400 die; two CTAs per SIP hides the drain latency of the row loop.
_NUM_SIPS = 24
_REDUCTION_MEAN = 1
_REDUCTION_SUM = 2
_LENGTH_STATS_CACHE = {}
_LENGTH_STATS_CACHE_LIMIT = 256


if hasattr(tl, "debug_barrier"):
    _debug_barrier = tl.debug_barrier
else:

    @triton.jit
    def _debug_barrier():
        return


@triton.jit
def _logaddexp(a, b):
    max_ab = tl.maximum(a, b)
    min_ab = tl.minimum(a, b)
    return tl.where(
        max_ab == -float("inf"),
        -float("inf"),
        max_ab + tl.log(1.0 + tl.exp(min_ab - max_ab)),
    )


@triton.jit
def _logaddexp3(a, b, c, use_c):
    c = tl.where(use_c, c, -float("inf"))
    max_abc = tl.maximum(tl.maximum(a, b), c)
    # All-minus-inf is handled algebraically: safe_max=0 makes exp_sum=0,
    # log(0)=-inf and max_abc + (-inf) stays -inf. Dropping the extra where
    # saves one select plus a compare on the hot T-step loop.
    safe_max = tl.where(max_abc == -float("inf"), 0.0, max_abc)
    exp_sum = tl.exp(a - safe_max) + tl.exp(b - safe_max) + tl.exp(c - safe_max)
    return tl.where(
        max_abc == -float("inf"),
        -float("inf"),
        max_abc + tl.log(exp_sum),
    )


@libentry()
@triton.jit
def _ctc_loss_forward_kernel(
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
    batch = tl.program_id(0)
    states = tl.arange(0, BLOCK_S)

    input_len = tl.load(input_lengths + batch)
    target_len = tl.load(target_lengths + batch)
    state_count = target_len * 2 + 1
    valid_state = states < state_count
    stored_state = states < STATE_COUNT_MAX

    is_blank_state = (states % 2) == 0
    target_index = (states - 1) // 2
    target_mask = (target_index >= 0) & (target_index < target_len)
    target_safe_index = tl.where(target_mask, target_index, 0)

    if TARGET_1D:
        # Host already materializes the exclusive prefix sum of target lengths;
        # recomputing it with an O(N) loop per program is both redundant and a
        # serial dependency at the start of every forward program.
        target_origin = tl.load(target_offsets + batch)
        target_ptrs = targets + target_origin + target_safe_index
    else:
        target_origin = batch * MAX_TARGET
        target_ptrs = targets + target_origin + target_safe_index

    target_value = tl.load(target_ptrs, mask=target_mask, other=BLANK)
    labels = tl.where(is_blank_state, BLANK, target_value)

    t0_active = input_len > 0
    init_state = (states == 0) | ((states == 1) & (target_len > 0))
    init_logp = tl.load(
        log_probs + batch * C + labels,
        mask=init_state & stored_state & t0_active,
        other=0.0,
    ).to(tl.float32)
    alpha = tl.where(init_state & valid_state & t0_active, init_logp, -float("inf"))
    tl.store(
        log_alpha + batch * T * STATE_COUNT_MAX + states,
        alpha,
        mask=stored_state,
    )
    _debug_barrier()

    for t in tl.range(1, T, num_stages=1, loop_unroll_factor=2):
        prev_base = log_alpha + batch * T * STATE_COUNT_MAX + (t - 1) * STATE_COUNT_MAX
        prev0 = tl.load(prev_base + states, mask=stored_state, other=-float("inf")).to(
            tl.float32
        )
        prev1 = tl.load(
            prev_base + tl.where(states > 0, states - 1, 0),
            mask=(states > 0) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)
        prev2 = tl.load(
            prev_base + tl.where(states > 1, states - 2, 0),
            mask=(states > 1) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)

        prev_target_index = tl.where(target_index > 0, target_index - 1, 0)
        prev_target_value = tl.load(
            targets + target_origin + prev_target_index,
            mask=target_mask & (target_index > 0),
            other=BLANK,
        )
        skip_allowed = (
            (~is_blank_state) & (target_index > 0) & (target_value != prev_target_value)
        )

        acc = _logaddexp3(prev0, prev1, prev2, skip_allowed)

        logp = tl.load(
            log_probs + t * N * C + batch * C + labels,
            mask=valid_state & (t < input_len),
            other=0.0,
        ).to(tl.float32)
        alpha = tl.where(valid_state & (t < input_len), acc + logp, -float("inf"))
        tl.store(
            log_alpha + batch * T * STATE_COUNT_MAX + t * STATE_COUNT_MAX + states,
            alpha,
            mask=stored_state,
        )
        _debug_barrier()

    if input_len <= 0:
        loss = tl.where(target_len == 0, 0.0, float("inf"))
    else:
        _debug_barrier()
        final_base = (
            log_alpha + batch * T * STATE_COUNT_MAX + (input_len - 1) * STATE_COUNT_MAX
        )
        last = tl.load(final_base + state_count - 1).to(tl.float32)
        prev_last = tl.load(
            final_base + tl.where(target_len > 0, state_count - 2, 0),
            mask=target_len > 0,
            other=-float("inf"),
        ).to(tl.float32)
        log_likelihood = _logaddexp(last, prev_last)
        loss = -log_likelihood

    tl.store(neg_log_likelihood + batch, loss)


@libentry()
@triton.jit
def _ctc_loss_forward_no_grad_kernel(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    target_offsets,
    neg_log_likelihood,
    scratch_alpha,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    batch = tl.program_id(0)
    states = tl.arange(0, BLOCK_S)

    target_len = tl.load(target_lengths + batch)
    state_count = target_len * 2 + 1
    valid_state = states < state_count
    stored_state = states < STATE_COUNT_MAX

    is_blank_state = (states % 2) == 0
    target_index = (states - 1) // 2
    target_mask = (target_index >= 0) & (target_index < target_len)
    target_safe_index = tl.where(target_mask, target_index, 0)

    if TARGET_1D:
        target_origin = tl.load(target_offsets + batch)
        target_ptrs = targets + target_origin + target_safe_index
    else:
        target_origin = batch * MAX_TARGET
        target_ptrs = targets + target_origin + target_safe_index

    target_value = tl.load(target_ptrs, mask=target_mask, other=BLANK)
    labels = tl.where(is_blank_state, BLANK, target_value)

    input_len = tl.load(input_lengths + batch)
    init_state = (states == 0) | ((states == 1) & (target_len > 0))
    init_logp = tl.load(
        log_probs + batch * C + labels,
        mask=init_state & stored_state & (input_len > 0),
        other=0.0,
    ).to(tl.float32)
    alpha = tl.where(
        init_state & valid_state & (input_len > 0), init_logp, -float("inf")
    )
    scratch_batch = scratch_alpha + batch * 2 * STATE_COUNT_MAX
    tl.store(scratch_batch + states, alpha, mask=stored_state)
    _debug_barrier()

    for t in tl.range(1, T, num_stages=1, loop_unroll_factor=2):
        prev_base = scratch_batch + ((t - 1) % 2) * STATE_COUNT_MAX
        cur_base = scratch_batch + (t % 2) * STATE_COUNT_MAX
        prev0 = tl.load(prev_base + states, mask=stored_state, other=-float("inf")).to(
            tl.float32
        )
        prev1 = tl.load(
            prev_base + tl.where(states > 0, states - 1, 0),
            mask=(states > 0) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)
        prev2 = tl.load(
            prev_base + tl.where(states > 1, states - 2, 0),
            mask=(states > 1) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)

        prev_target_index = tl.where(target_index > 0, target_index - 1, 0)
        prev_target_value = tl.load(
            targets + target_origin + prev_target_index,
            mask=target_mask & (target_index > 0),
            other=BLANK,
        )
        skip_allowed = (
            (~is_blank_state) & (target_index > 0) & (target_value != prev_target_value)
        )

        acc = _logaddexp3(prev0, prev1, prev2, skip_allowed)
        logp = tl.load(
            log_probs + t * N * C + batch * C + labels,
            mask=valid_state & (t < input_len),
            other=0.0,
        ).to(tl.float32)
        alpha = tl.where(valid_state & (t < input_len), acc + logp, -float("inf"))
        tl.store(cur_base + states, alpha, mask=stored_state & (t < input_len))
        _debug_barrier()

    if input_len <= 0:
        loss = tl.where(target_len == 0, 0.0, float("inf"))
    else:
        _debug_barrier()
        final_base = scratch_batch + ((input_len - 1) % 2) * STATE_COUNT_MAX
        last = tl.load(final_base + state_count - 1).to(tl.float32)
        prev_last = tl.load(
            final_base + tl.where(target_len > 0, state_count - 2, 0),
            mask=target_len > 0,
            other=-float("inf"),
        ).to(tl.float32)
        loss = -_logaddexp(last, prev_last)

    tl.store(neg_log_likelihood + batch, loss)


@libentry()
@triton.jit
def _ctc_loss_forward_full_length_reduce_kernel(
    log_probs,
    targets,
    target_lengths,
    target_offsets,
    contrib,
    scratch_alpha,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    REDUCTION: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    batch = tl.program_id(0)
    states = tl.arange(0, BLOCK_S)

    target_len = tl.load(target_lengths + batch)
    state_count = target_len * 2 + 1
    valid_state = states < state_count
    stored_state = states < STATE_COUNT_MAX

    is_blank_state = (states % 2) == 0
    target_index = (states - 1) // 2
    target_mask = (target_index >= 0) & (target_index < target_len)
    target_safe_index = tl.where(target_mask, target_index, 0)

    if TARGET_1D:
        target_origin = tl.load(target_offsets + batch)
        target_ptrs = targets + target_origin + target_safe_index
    else:
        target_origin = batch * MAX_TARGET
        target_ptrs = targets + target_origin + target_safe_index

    target_value = tl.load(target_ptrs, mask=target_mask, other=BLANK)
    labels = tl.where(is_blank_state, BLANK, target_value)

    init_state = (states == 0) | ((states == 1) & (target_len > 0))
    init_logp = tl.load(
        log_probs + batch * C + labels,
        mask=init_state & stored_state,
        other=0.0,
    ).to(tl.float32)
    alpha = tl.where(init_state & valid_state, init_logp, -float("inf"))
    scratch_batch = scratch_alpha + batch * 2 * STATE_COUNT_MAX
    tl.store(scratch_batch + states, alpha, mask=stored_state)
    _debug_barrier()

    for t in tl.range(1, T, num_stages=1, loop_unroll_factor=2):
        prev_base = scratch_batch + ((t - 1) % 2) * STATE_COUNT_MAX
        cur_base = scratch_batch + (t % 2) * STATE_COUNT_MAX
        prev0 = tl.load(prev_base + states, mask=stored_state, other=-float("inf")).to(
            tl.float32
        )
        prev1 = tl.load(
            prev_base + tl.where(states > 0, states - 1, 0),
            mask=(states > 0) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)
        prev2 = tl.load(
            prev_base + tl.where(states > 1, states - 2, 0),
            mask=(states > 1) & stored_state,
            other=-float("inf"),
        ).to(tl.float32)

        prev_target_index = tl.where(target_index > 0, target_index - 1, 0)
        prev_target_value = tl.load(
            targets + target_origin + prev_target_index,
            mask=target_mask & (target_index > 0),
            other=BLANK,
        )
        skip_allowed = (
            (~is_blank_state) & (target_index > 0) & (target_value != prev_target_value)
        )

        acc = _logaddexp3(prev0, prev1, prev2, skip_allowed)
        logp = tl.load(
            log_probs + t * N * C + batch * C + labels,
            mask=valid_state,
            other=0.0,
        ).to(tl.float32)
        alpha = tl.where(valid_state, acc + logp, -float("inf"))
        tl.store(cur_base + states, alpha, mask=stored_state)
        _debug_barrier()

    if T <= 0:
        loss = tl.where(target_len == 0, 0.0, float("inf"))
    else:
        _debug_barrier()
        final_base = scratch_batch + ((T - 1) % 2) * STATE_COUNT_MAX
        last = tl.load(final_base + state_count - 1).to(tl.float32)
        prev_last = tl.load(
            final_base + tl.where(target_len > 0, state_count - 2, 0),
            mask=target_len > 0,
            other=-float("inf"),
        ).to(tl.float32)
        loss = -_logaddexp(last, prev_last)

    if REDUCTION == 1:
        loss = loss / tl.maximum(target_len, 1).to(tl.float32) / N
    tl.store(contrib + batch, loss)


@libentry()
@triton.jit
def _ctc_loss_init_grad_kernel(
    log_probs,
    input_lengths,
    target_lengths,
    neg_log_likelihood,
    grad_output,
    grad_input,
    total: tl.constexpr,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    REDUCTION: tl.constexpr,
    ZERO_INFINITY: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    # Persistent fixed-size grid: the flat elementwise sweep used to launch one CTA per
    # BLOCK elements (16384 CTAs for T=1024/N=32/C=128), and the per-CTA drain cost was
    # most of this kernel's time. Each CTA now strides over the flat range instead.
    pid = tl.program_id(0)
    for block_start in tl.range(pid * BLOCK, total, GRID * BLOCK, num_stages=1):
        offsets = block_start + tl.arange(0, BLOCK)
        mask = offsets < total
        batch = (offsets // C) % N
        t = offsets // (N * C)

        input_len = tl.load(input_lengths + batch, mask=mask, other=0)
        target_len = tl.load(target_lengths + batch, mask=mask, other=1)
        nll = tl.load(neg_log_likelihood + batch, mask=mask, other=0.0).to(tl.float32)

        if REDUCTION == 0:
            scale = tl.load(grad_output + batch, mask=mask, other=0.0).to(tl.float32)
        else:
            scale = tl.load(grad_output).to(tl.float32)
            if REDUCTION == 1:
                denom = tl.maximum(target_len, 1).to(tl.float32) * N
                scale = scale / denom

        if ZERO_INFINITY:
            scale = tl.where(nll == float("inf"), 0.0, scale)

        logp = tl.load(log_probs + offsets, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        grad = tl.where((t < input_len) & mask, tl.exp(logp) * scale, 0.0)
        nan_grad = float("nan")
        grad = tl.where(
            (t < input_len) & mask & (scale != 0.0) & (logp == -float("inf")),
            nan_grad,
            grad,
        )
        if not ZERO_INFINITY:
            grad = tl.where(
                (t < input_len) & mask & (nll == float("inf")), nan_grad, grad
            )
        tl.store(grad_input + offsets, grad, mask=mask)


@libentry()
@triton.jit
def _ctc_loss_backward_kernel(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    target_offsets,
    neg_log_likelihood,
    log_alpha,
    grad_output,
    grad_input,
    scratch_beta,
    scratch_post,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    REDUCTION: tl.constexpr,
    ZERO_INFINITY: tl.constexpr,
    BLOCK_S: tl.constexpr,
    WRITE_POST: tl.constexpr,
):
    batch = tl.program_id(0)
    states = tl.arange(0, BLOCK_S)

    input_len = tl.load(input_lengths + batch)
    target_len = tl.load(target_lengths + batch)
    nll = tl.load(neg_log_likelihood + batch).to(tl.float32)
    state_count = target_len * 2 + 1
    valid_state = states < state_count
    stored_state = states < STATE_COUNT_MAX

    is_blank_state = (states % 2) == 0
    target_index = (states - 1) // 2
    target_mask = (target_index >= 0) & (target_index < target_len)
    target_safe_index = tl.where(target_mask, target_index, 0)

    if TARGET_1D:
        target_origin = tl.load(target_offsets + batch)
        target_ptrs = targets + target_origin + target_safe_index
    else:
        target_origin = batch * MAX_TARGET
        target_ptrs = targets + target_origin + target_safe_index

    target_value = tl.load(target_ptrs, mask=target_mask, other=BLANK)
    labels = tl.where(is_blank_state, BLANK, target_value)

    state1 = states + 1
    is_blank_state1 = (state1 % 2) == 0
    target_index1 = (state1 - 1) // 2
    target_mask1 = (target_index1 >= 0) & (target_index1 < target_len)
    target_safe_index1 = tl.where(target_mask1, target_index1, 0)
    target_ptrs1 = targets + target_origin + target_safe_index1
    target_value1 = tl.load(target_ptrs1, mask=target_mask1, other=BLANK)
    labels1 = tl.where(is_blank_state1, BLANK, target_value1)

    state2 = states + 2
    target_index2 = (state2 - 1) // 2
    target_mask2 = (target_index2 >= 0) & (target_index2 < target_len)
    target_safe_index2 = tl.where(target_mask2, target_index2, 0)
    target_ptrs2 = targets + target_origin + target_safe_index2
    target_value2 = tl.load(target_ptrs2, mask=target_mask2, other=BLANK)
    labels2 = target_value2

    if REDUCTION == 0:
        scale = tl.load(grad_output + batch).to(tl.float32)
    else:
        scale = tl.load(grad_output).to(tl.float32)
        if REDUCTION == 1:
            denom = tl.maximum(target_len, 1).to(tl.float32) * N
            scale = scale / denom

    if ZERO_INFINITY:
        scale = tl.where(nll == float("inf"), 0.0, scale)

    beta_init = tl.where(
        ((states == state_count - 1) | ((states == state_count - 2) & (target_len > 0)))
        & valid_state
        & (input_len > 0),
        0.0,
        -float("inf"),
    )
    scratch_batch = scratch_beta + batch * 2 * STATE_COUNT_MAX
    post_base = scratch_post + batch * T * STATE_COUNT_MAX
    tl.store(scratch_batch + states, beta_init, mask=stored_state)
    _debug_barrier()
    log_likelihood = tl.where(scale != 0.0, -nll, 0.0)

    for step in tl.range(0, T, num_stages=1):
        t = input_len - 1 - step
        active = t >= 0
        safe_t = tl.where(active, t, 0)
        beta_base = scratch_batch + (step % 2) * STATE_COUNT_MAX
        next_beta_base = scratch_batch + ((step + 1) % 2) * STATE_COUNT_MAX
        beta = tl.load(beta_base + states, mask=stored_state, other=-float("inf")).to(
            tl.float32
        )

        alpha_t = tl.load(
            log_alpha + batch * T * STATE_COUNT_MAX + safe_t * STATE_COUNT_MAX + states,
            mask=active & stored_state,
            other=-float("inf"),
        ).to(tl.float32)
        log_post = alpha_t + beta - log_likelihood
        posterior = tl.where(
            active & valid_state & (scale != 0.0),
            tl.exp(log_post),
            0.0,
        )
        if WRITE_POST:
            # Coalesced store of the per-state posterior; the class reduction is done by
            # _ctc_loss_grad_reduce_kernel. The scattered atomic_add this replaces measured
            # 89.2 ms of the 93 ms backward on T=1024/N=32/C=128 (GCU global atomics serialize,
            # ~450 ns per lane) while this store costs 8.4 ms in total.
            tl.store(
                post_base + safe_t * STATE_COUNT_MAX + states,
                -scale * posterior,
                mask=active & stored_state,
            )
        else:
            tl.atomic_add(
                grad_input + safe_t * N * C + batch * C + labels,
                -scale * posterior,
                sem="relaxed",
                mask=active & valid_state & stored_state,
            )

        stay = beta + tl.load(
            log_probs + safe_t * N * C + batch * C + labels,
            mask=active & valid_state,
            other=-float("inf"),
        ).to(tl.float32)
        next1 = tl.load(
            beta_base + states + 1,
            mask=(states + 1 < state_count) & stored_state,
            other=-float("inf"),
        ).to(tl.float32) + tl.load(
            log_probs + safe_t * N * C + batch * C + labels1,
            mask=active & (states + 1 < state_count) & stored_state,
            other=-float("inf"),
        ).to(
            tl.float32
        )
        skip_allowed = (
            (~is_blank_state)
            & (states + 2 < state_count)
            & (target_value != target_value2)
        )
        next2 = tl.load(
            beta_base + states + 2,
            mask=(states + 2 < state_count) & stored_state,
            other=-float("inf"),
        ).to(tl.float32) + tl.load(
            log_probs + safe_t * N * C + batch * C + labels2,
            mask=active & skip_allowed & stored_state,
            other=-float("inf"),
        ).to(
            tl.float32
        )

        beta_next = _logaddexp3(stay, next1, next2, skip_allowed)
        tl.store(
            next_beta_base + states,
            tl.where(active, beta_next, -float("inf")),
            mask=stored_state,
        )
        _debug_barrier()


@libentry()
@triton.jit
def _ctc_loss_grad_reduce_kernel(
    grad_input,
    scratch_post,
    targets,
    input_lengths,
    target_lengths,
    target_offsets,
    T: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_TARGET: tl.constexpr,
    STATE_COUNT_MAX: tl.constexpr,
    BLANK: tl.constexpr,
    TARGET_1D: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    GRID: tl.constexpr,
):
    """Fold the per-state posterior into per-class gradients, one row at a time.

    grad_input[t, n, c] += sum over states whose label == c of posterior[t, n, state].

    Every (t, n) row of grad_input is owned by exactly one program iteration, so the
    accumulation needs no atomics; the class axis is walked in BLOCK_C chunks to keep the
    [BLOCK_C, BLOCK_S] compare tile small. The result is *added* to grad_input, which keeps
    the `exp(logp) * scale` base value and the NaN markers written by
    _ctc_loss_init_grad_kernel intact.

    The rows are walked with a fixed-size grid instead of one CTA per row: T*N reaches
    32768 rows for the largest ctc shape, and a persistent 48-CTA grid removes the
    per-CTA launch/drain overhead that dominated a grid of that size.
    """
    pid = tl.program_id(0)
    total_rows = T * N

    # lengths are int64 in memory; narrowing to int32 keeps every index expression in 32-bit
    # arithmetic.
    for row in tl.range(pid, total_rows, GRID, num_stages=1):
        batch = row // T
        t = row - batch * T
        input_len = tl.load(input_lengths + batch).to(tl.int32)
        if t < input_len:
            target_len = tl.load(target_lengths + batch).to(tl.int32)
            state_count = target_len * 2 + 1
            states = tl.arange(0, BLOCK_S)
            valid_state = states < state_count

            target_index = (states - 1) // 2
            target_mask = (target_index >= 0) & (target_index < target_len)
            target_safe_index = tl.where(target_mask, target_index, 0)
            if TARGET_1D:
                target_origin = tl.load(target_offsets + batch).to(tl.int32)
                target_ptrs = targets + target_origin + target_safe_index
            else:
                target_origin = batch * MAX_TARGET
                target_ptrs = targets + target_origin + target_safe_index
            target_value = tl.load(target_ptrs, mask=target_mask, other=BLANK).to(
                tl.int32
            )
            labels = tl.where((states % 2) == 0, BLANK, target_value)

            post = tl.load(
                scratch_post
                + batch * T * STATE_COUNT_MAX
                + t * STATE_COUNT_MAX
                + states,
                mask=valid_state,
                other=0.0,
            )
            grad_row = grad_input + t * N * C + batch * C
            # labels are int64 in memory; compare them in int32 so the compiler never emits
            # the int8 vector conversion that ld.lld rejects on gcu400
            # (relocation R_DTU_ADDR16_*_ICALL against tops_cvt_v1_si8_to_v1_si8__8).
            labels_i32 = labels
            for class_start in range(0, C, BLOCK_C):
                classes = (class_start + tl.arange(0, BLOCK_C)).to(tl.int32)
                class_mask = classes < C
                hit = (labels_i32[None, :] == classes[:, None]) & valid_state[None, :]
                acc = tl.sum(tl.where(hit, post[None, :], 0.0), axis=1)
                acc += tl.load(grad_row + classes, mask=class_mask, other=0.0)
                tl.store(grad_row + classes, acc, mask=class_mask)


def _reduction_enum(reduction):
    if isinstance(reduction, str):
        if reduction == "none":
            return _REDUCTION_NONE
        if reduction == "mean":
            return _REDUCTION_MEAN
        if reduction == "sum":
            return _REDUCTION_SUM
        raise ValueError(
            "ctc_loss expected reduction to be one of 'none', 'mean', or 'sum', "
            f"but got {reduction!r}"
        )
    return int(reduction)


_INTEGRAL_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def _is_integral_dtype(dtype):
    return dtype in _INTEGRAL_DTYPES


def _lengths_to_tensor(lengths, device, name):
    if torch.is_tensor(lengths):
        if not _is_integral_dtype(lengths.dtype):
            raise RuntimeError(f"{name} must be integral")
        out = lengths.to(device=device)
    else:
        out = torch.tensor(lengths, device=device)
        if not _is_integral_dtype(out.dtype):
            raise RuntimeError(f"{name} must be integral")
    if out.dtype != torch.long:
        out = out.to(dtype=torch.long)
    return out.reshape(1) if out.ndim == 0 else out.reshape(-1).contiguous()


@libentry()
@triton.jit
def _ctc_loss_length_stats_kernel(
    input_lengths,
    target_lengths,
    stats,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Both length vectors are reduced in one launch: min/max/sum for each,
    # packed into a 6-element int64 stats buffer. This replaces six separate
    # aten reductions (and their launches) with a single tiny kernel.
    offsets = tl.arange(0, BLOCK)
    valid = offsets < N
    input_values = tl.load(input_lengths + offsets, mask=valid, other=0)
    target_values = tl.load(target_lengths + offsets, mask=valid, other=0)
    tl.store(stats + 0, tl.min(tl.where(valid, input_values, 2147483647)))
    tl.store(stats + 1, tl.max(tl.where(valid, input_values, -1)))
    tl.store(stats + 2, tl.sum(tl.where(valid, input_values, 0)))
    tl.store(stats + 3, tl.min(tl.where(valid, target_values, 2147483647)))
    tl.store(stats + 4, tl.max(tl.where(valid, target_values, -1)))
    tl.store(stats + 5, tl.sum(tl.where(valid, target_values, 0)))


def _length_stats(input_lengths, target_lengths, batch_size):
    key = (
        input_lengths.data_ptr(),
        target_lengths.data_ptr(),
        input_lengths.numel(),
        target_lengths.numel(),
        input_lengths._version,
        target_lengths._version,
    )
    cached = _LENGTH_STATS_CACHE.get(key)
    if cached is not None:
        return cached[1]

    stats_tensor = torch.empty((6,), dtype=torch.int64, device=input_lengths.device)
    _ctc_loss_length_stats_kernel[(1,)](
        input_lengths,
        target_lengths,
        stats_tensor,
        batch_size,
        triton.next_power_of_2(batch_size),
    )
    values = tuple(int(v) for v in stats_tensor.cpu().tolist())
    result = (values[:3], values[3:])
    if len(_LENGTH_STATS_CACHE) >= _LENGTH_STATS_CACHE_LIMIT:
        _LENGTH_STATS_CACHE.clear()
    _LENGTH_STATS_CACHE[key] = ((input_lengths, target_lengths), result)
    return result


def _compute_dtype(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


class CtcLossFunction(torch.autograd.Function):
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
        reduction = _reduction_enum(reduction)
        if reduction not in (_REDUCTION_NONE, _REDUCTION_MEAN, _REDUCTION_SUM):
            raise ValueError(f"ctc_loss got invalid reduction enum {reduction}")

        if log_probs.ndim not in (2, 3):
            raise RuntimeError(
                "ctc_loss expects log_probs to be a 2D or 3D tensor, "
                f"but got {log_probs.ndim}D"
            )
        if not torch.is_floating_point(log_probs):
            raise RuntimeError(f'"ctc_loss" not implemented for {log_probs.dtype}')
        if blank < 0 or blank >= log_probs.shape[-1]:
            raise RuntimeError("blank must be in label range")

        original_dtype = log_probs.dtype
        compute_dtype = _compute_dtype(original_dtype)
        unbatched = log_probs.ndim == 2
        batch_size = 1 if unbatched else log_probs.shape[1]

        work_log_probs = log_probs.unsqueeze(1) if unbatched else log_probs
        work_log_probs = work_log_probs.contiguous()
        if work_log_probs.dtype != compute_dtype:
            work_log_probs = work_log_probs.to(compute_dtype)

        if torch.is_floating_point(targets):
            work_targets = targets.to(dtype=torch.long).contiguous()
        elif _is_integral_dtype(targets.dtype):
            work_targets = targets.contiguous()
        else:
            raise RuntimeError("ctc_loss targets must be integral or floating point")
        work_input_lengths = _lengths_to_tensor(
            input_lengths, log_probs.device, "input_lengths"
        )
        work_target_lengths = _lengths_to_tensor(
            target_lengths, log_probs.device, "target_lengths"
        )
        if work_input_lengths.numel() != batch_size:
            raise RuntimeError(
                f"ctc_loss expected input_lengths to have size {batch_size}, "
                f"but got {work_input_lengths.numel()}"
            )
        if work_target_lengths.numel() != batch_size:
            raise RuntimeError(
                f"ctc_loss expected target_lengths to have size {batch_size}, "
                f"but got {work_target_lengths.numel()}"
            )
        input_stats, target_stats = _length_stats(
            work_input_lengths, work_target_lengths, batch_size
        )
        min_input_length, max_input_length, _ = input_stats
        min_target_length, max_target, total_target_length = target_stats
        if min_input_length < 0 or max_input_length > work_log_probs.shape[0]:
            raise RuntimeError("ctc_loss input_lengths must be in [0, T]")
        if min_target_length < 0:
            raise RuntimeError("ctc_loss target_lengths must be non-negative")

        state_count_max = 2 * max_target + 1
        target_stride = max_target
        if work_targets.ndim == 1:
            target_1d = True
            if total_target_length != work_targets.numel():
                raise RuntimeError(
                    "ctc_loss expected concatenated targets length to equal "
                    "sum(target_lengths)"
                )
            work_target_offsets = (
                work_target_lengths.cumsum(0) - work_target_lengths
            ).contiguous()
        elif work_targets.ndim == 2:
            target_1d = False
            if max_target > work_targets.shape[1]:
                raise RuntimeError(
                    "ctc_loss target_lengths cannot exceed padded target width"
                )
            target_stride = work_targets.shape[1]
            work_target_offsets = work_target_lengths
        else:
            raise RuntimeError(
                "ctc_loss expects targets to be a 1D concatenated tensor or a "
                f"2D padded tensor, but got {work_targets.ndim}D"
            )

        needs_log_probs_grad = ctx.needs_input_grad[0]
        block_s = triton.next_power_of_2(state_count_max)

        if not needs_log_probs_grad:
            if (
                not unbatched
                and not zero_infinity
                and reduction in (_REDUCTION_MEAN, _REDUCTION_SUM)
                and min_input_length == work_log_probs.shape[0]
                and work_log_probs.shape[0] > 0
            ):
                contrib = torch.empty(
                    (batch_size,), dtype=torch.float32, device=log_probs.device
                )
                scratch_alpha = torch.empty(
                    (batch_size, 2, state_count_max),
                    dtype=torch.float32,
                    device=log_probs.device,
                )
                with torch_device_fn.device(log_probs.device):
                    _ctc_loss_forward_full_length_reduce_kernel[(batch_size,)](
                        work_log_probs,
                        work_targets,
                        work_target_lengths,
                        work_target_offsets,
                        contrib,
                        scratch_alpha,
                        work_log_probs.shape[0],
                        batch_size,
                        work_log_probs.shape[2],
                        target_stride,
                        state_count_max,
                        blank,
                        target_1d,
                        reduction,
                        block_s,
                        num_warps=1,
                    )
                output = contrib.sum()
                if output.dtype != original_dtype:
                    output = output.to(original_dtype)
                return output

            raw_neg_log_likelihood = torch.empty(
                (batch_size,), dtype=torch.float32, device=log_probs.device
            )
            scratch_alpha = torch.empty(
                (batch_size, 2, state_count_max),
                dtype=torch.float32,
                device=log_probs.device,
            )
            with torch_device_fn.device(log_probs.device):
                _ctc_loss_forward_no_grad_kernel[(batch_size,)](
                    work_log_probs,
                    work_targets,
                    work_input_lengths,
                    work_target_lengths,
                    work_target_offsets,
                    raw_neg_log_likelihood,
                    scratch_alpha,
                    work_log_probs.shape[0],
                    batch_size,
                    work_log_probs.shape[2],
                    target_stride,
                    state_count_max,
                    blank,
                    target_1d,
                    block_s,
                    num_warps=1,
                )
            neg_log_likelihood = raw_neg_log_likelihood
            if zero_infinity:
                neg_log_likelihood = torch.where(
                    flag_gems.isinf(neg_log_likelihood),
                    torch.zeros(
                        (), dtype=neg_log_likelihood.dtype, device=log_probs.device
                    ),
                    neg_log_likelihood,
                )

            if reduction == _REDUCTION_NONE:
                output = neg_log_likelihood
                if unbatched:
                    output = output.squeeze(0)
            elif reduction == _REDUCTION_SUM:
                output = neg_log_likelihood.sum()
            else:
                denom = work_target_lengths.clamp_min(1)
                output = (neg_log_likelihood / denom).mean()

            if output.dtype != original_dtype:
                output = output.to(original_dtype)
            return output

        raw_neg_log_likelihood = torch.empty(
            (batch_size,), dtype=torch.float32, device=log_probs.device
        )

        log_alpha = torch.empty(
            (batch_size, work_log_probs.shape[0], state_count_max),
            dtype=torch.float32,
            device=log_probs.device,
        )
        with torch_device_fn.device(log_probs.device):
            _ctc_loss_forward_kernel[(batch_size,)](
                work_log_probs,
                work_targets,
                work_input_lengths,
                work_target_lengths,
                work_target_offsets,
                raw_neg_log_likelihood,
                log_alpha,
                work_log_probs.shape[0],
                batch_size,
                work_log_probs.shape[2],
                target_stride,
                state_count_max,
                blank,
                target_1d,
                block_s,
                num_warps=1,
            )
        neg_log_likelihood = raw_neg_log_likelihood
        if zero_infinity:
            neg_log_likelihood = torch.where(
                flag_gems.isinf(neg_log_likelihood),
                torch.zeros(
                    (), dtype=neg_log_likelihood.dtype, device=log_probs.device
                ),
                neg_log_likelihood,
            )

        if reduction == _REDUCTION_NONE:
            output = neg_log_likelihood
            if unbatched:
                output = output.squeeze(0)
            if output.dtype != original_dtype:
                output = output.to(original_dtype)
        elif reduction == _REDUCTION_SUM:
            output = neg_log_likelihood.sum()
        else:
            denom = work_target_lengths.clamp_min(1)
            output = (neg_log_likelihood / denom).mean()

        if output.dtype != original_dtype:
            output = output.to(original_dtype)

        ctx.save_for_backward(
            work_log_probs,
            work_targets,
            work_input_lengths,
            work_target_lengths,
            work_target_offsets,
            raw_neg_log_likelihood,
            log_alpha,
        )
        ctx.blank = blank
        ctx.reduction = reduction
        ctx.zero_infinity = zero_infinity
        ctx.unbatched = unbatched
        ctx.batch_size = batch_size
        ctx.original_dtype = original_dtype
        ctx.max_target = target_stride
        ctx.state_count_max = state_count_max
        ctx.target_1d = target_1d

        return output

    @staticmethod
    def backward(ctx, grad_output):
        (
            work_log_probs,
            work_targets,
            work_input_lengths,
            work_target_lengths,
            work_target_offsets,
            neg_log_likelihood,
            log_alpha,
        ) = ctx.saved_tensors

        # GCU400 backend cannot select a `select_cc` node on a 16-bit scalar:
        # a fp16 0-dim grad_output is folded back into an f16 comparison inside
        # both grad kernels (LLVM ERROR: Cannot select ... setune). Promote the
        # upstream gradient to fp32 once on the host; all scale math is fp32.
        grad_output = grad_output.contiguous()
        if grad_output.dtype != torch.float32:
            grad_output = grad_output.to(torch.float32)

        grad_log_probs = torch.empty_like(work_log_probs)
        total = work_log_probs.numel()
        block = 256
        init_grid = min(triton.cdiv(total, block), _NUM_SIPS * 2)
        with torch_device_fn.device(work_log_probs.device):
            _ctc_loss_init_grad_kernel[(init_grid,)](
                work_log_probs,
                work_input_lengths,
                work_target_lengths,
                neg_log_likelihood,
                grad_output,
                grad_log_probs,
                total,
                work_log_probs.shape[0],
                ctx.batch_size,
                work_log_probs.shape[2],
                ctx.reduction,
                ctx.zero_infinity,
                block,
                init_grid,
                num_warps=2,
            )

            scratch_beta = torch.empty(
                (ctx.batch_size, 2, ctx.state_count_max),
                dtype=torch.float32,
                device=work_log_probs.device,
            )
            block_s = triton.next_power_of_2(ctx.state_count_max)
            time_steps = work_log_probs.shape[0]
            classes = work_log_probs.shape[2]
            post_elements = ctx.batch_size * time_steps * ctx.state_count_max
            # The posterior scratch costs batch * T * state_count fp32; keep it only while it
            # stays below the limit, otherwise the (slower, atomic) single-kernel path is used.
            write_post = post_elements * 4 <= _POST_SCRATCH_BYTES
            scratch_post = (
                torch.empty(
                    (ctx.batch_size, time_steps, ctx.state_count_max),
                    dtype=torch.float32,
                    device=work_log_probs.device,
                )
                if write_post
                else scratch_beta
            )
            _ctc_loss_backward_kernel[(ctx.batch_size,)](
                work_log_probs,
                work_targets,
                work_input_lengths,
                work_target_lengths,
                work_target_offsets,
                neg_log_likelihood,
                log_alpha,
                grad_output,
                grad_log_probs,
                scratch_beta,
                scratch_post,
                work_log_probs.shape[0],
                ctx.batch_size,
                work_log_probs.shape[2],
                ctx.max_target,
                ctx.state_count_max,
                ctx.blank,
                ctx.target_1d,
                ctx.reduction,
                ctx.zero_infinity,
                block_s,
                write_post,
                # One warp per 32 states keeps one element per lane; the recursion has no
                # cross-state reduction, so over-subscribing lanes only wastes issue slots.
                num_warps=min(8, max(1, block_s // 32)),
            )

            if write_post:
                # A persistent fixed-size grid folds the posterior into grad_input without
                # atomics; rows are strided over by each CTA.
                reduce_rows = time_steps * ctx.batch_size
                reduce_grid = min(reduce_rows, _NUM_SIPS * 2)
                _ctc_loss_grad_reduce_kernel[(reduce_grid,)](
                    grad_log_probs,
                    scratch_post,
                    work_targets,
                    work_input_lengths,
                    work_target_lengths,
                    work_target_offsets,
                    time_steps,
                    ctx.batch_size,
                    classes,
                    ctx.max_target,
                    ctx.state_count_max,
                    ctx.blank,
                    ctx.target_1d,
                    min(_POST_REDUCE_BLOCK_C, triton.next_power_of_2(classes)),
                    block_s,
                    reduce_grid,
                    num_warps=4,
                )

        if ctx.unbatched:
            grad_log_probs = grad_log_probs.squeeze(1)
        if grad_log_probs.dtype != ctx.original_dtype:
            grad_log_probs = grad_log_probs.to(ctx.original_dtype)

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
    logger.debug("GEMS_ENFLAME_GCU400 CTC_LOSS")
    return CtcLossFunction.apply(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank,
        reduction,
        zero_infinity,
    )
