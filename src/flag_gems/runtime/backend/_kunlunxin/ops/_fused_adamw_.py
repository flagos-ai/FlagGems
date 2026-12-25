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

"""Kunlunxin AdamW entry points, launch policy and pointer-table launcher.

TritonXPU's per-launch argument processing costs roughly 6 us per tensor
pointer, so a 256-tensor AdamW list spends milliseconds *before* the GPU sees
work. This launcher packs the per-tensor addresses into one int64 device table
and launches a 2D grid (blocks, tensors) whose per-program argument payload is
constant. Correctness-critical validation is still done by the generic
operator before this module is reached.

The vendor launch policy keeps every Kunlunxin-specific threshold and heuristic
out of the generic ``flag_gems.ops._fused_adamw_`` module.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops._fused_adamw_ import _adamw_update

logger = logging.getLogger(__name__)
_adamw = importlib.import_module("flag_gems.ops._fused_adamw_")

_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

_TABLE_GROUPS = 6  # Param, Grad, ExpAvg, ExpAvgSq, MaxExpAvgSq, Step

# Element thresholds for the host bias-correction path and for the
# pointer-table batched launcher.
_HOST_BC_ELEMS = 1 << 20
_TABLE_MAX_N = 1 << 20
_TABLE_MIN_TENSORS = 4


def _current_stream_capturing():
    """True while a CUDA graph is being captured (False when unsupported)."""
    try:
        return bool(runtime.torch_device_fn.is_current_stream_capturing())
    except Exception:
        return False


@triton.jit(
    do_not_specialize=[
        "count",
        "lr",
        "beta1",
        "beta2",
        "one_minus_beta1",
        "one_minus_beta2",
        "log_beta1",
        "log_beta2",
        "weight_decay",
        "eps",
    ]
)
def _adamw_table_kernel(
    Tbl,
    count,
    Lr,
    GradScale,
    FoundInf,
    lr,
    beta1,
    beta2,
    one_minus_beta1,
    one_minus_beta2,
    log_beta1,
    log_beta2,
    weight_decay,
    eps,
    BLOCK_SIZE: tl.constexpr,
    PARAM_TYPE: tl.constexpr,
    STATE_TYPE: tl.constexpr,
    TENSOR_LR: tl.constexpr,
    AMSGRAD: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_FOUND_INF: tl.constexpr,
):
    if HAS_FOUND_INF:
        if tl.load(FoundInf) == 1.0:
            return
    tensor = tl.program_id(1)
    base = Tbl + tensor
    n = tl.load(Tbl + 6 * count + tensor)
    Param = tl.cast(tl.load(base + 0 * count), tl.pointer_type(PARAM_TYPE))
    Grad = tl.cast(tl.load(base + 1 * count), tl.pointer_type(PARAM_TYPE))
    ExpAvg = tl.cast(tl.load(base + 2 * count), tl.pointer_type(STATE_TYPE))
    ExpAvgSq = tl.cast(tl.load(base + 3 * count), tl.pointer_type(STATE_TYPE))
    MaxExpAvgSq = tl.cast(tl.load(base + 4 * count), tl.pointer_type(STATE_TYPE))
    Step = tl.cast(tl.load(base + 5 * count), tl.pointer_type(tl.float32))
    _adamw_update(
        tl.program_id(0),
        Param,
        Grad,
        ExpAvg,
        ExpAvgSq,
        MaxExpAvgSq,
        Step,
        Lr,
        GradScale,
        FoundInf,
        n,
        lr,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        log_beta1,
        log_beta2,
        weight_decay,
        eps,
        False,  # DOUBLE
        TENSOR_LR,
        AMSGRAD,
        MAXIMIZE,
        HAS_GRAD_SCALE,
        HAS_FOUND_INF,
        BLOCK_SIZE,
        True,  # NO_OTHER
        True,  # FAST_MATH
        False,  # HOST_BC
    )


def launch_table_batched(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    active,
    numels,
    amsgrad,
    maximize,
    grad_scale,
    found_inf,
    lr_tensor,
    scalars,
    dtype,
    state_dtype,
    tensor_lr,
    device,
):
    """Launch the whole batch through a pointer table; return True on success."""
    param_type = _TL_DTYPES.get(dtype)
    state_type = _TL_DTYPES.get(state_dtype)
    if param_type is None or state_type is None:
        return False
    count = len(active)
    max_n = max(numels)
    block_size = min(8192, max(128, 1 << (max_n - 1).bit_length()))
    groups = (
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs if amsgrad else exp_avg_sqs,
        state_steps,
    )
    entries = []
    for group in groups:
        entries.extend(group[index].data_ptr() for index in active)
    entries.extend(numels)
    table = torch.tensor(entries, dtype=torch.int64, device=device)
    grid = ((max_n + block_size - 1) // block_size, count)
    _adamw_table_kernel[grid](
        table,
        count,
        lr_tensor,
        grad_scale,
        found_inf,
        *scalars,
        BLOCK_SIZE=block_size,
        PARAM_TYPE=param_type,
        STATE_TYPE=state_type,
        TENSOR_LR=tensor_lr,
        AMSGRAD=amsgrad,
        MAXIMIZE=maximize,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_FOUND_INF=found_inf is not None,
    )
    return True


class _KunlunxinAdamwPolicy:
    """Kunlunxin launch shaping, kernel flags and pointer-table dispatch."""

    batch_size = 16

    def block_cap(self, double):
        return 32768

    def adjust_block_size(self, block_size, sizes):
        # A tile wider than 8K only pays off when it still leaves enough
        # programs to fill the device; keep small/medium tensors spread.
        while block_size > 1024 and (max(sizes) + block_size - 1) // block_size < 8:
            block_size //= 2
        return block_size

    def prepare_scalars(
        self, state_steps, active, numels, scalars, beta1, beta2, dtype, double
    ):
        # Drop the masked-load `other=` fill and use the exact AdamW
        # denominator with a fast reciprocal. Both are selected by constexpr
        # flags, so other backends keep the generic kernel path untouched.
        fast_math = not double
        host_bc = False
        launch_scalars = scalars
        if (
            not double
            and len(active) == 1
            and numels[0] >= _HOST_BC_ELEMS
            and not _current_stream_capturing()
        ):
            # TritonXPU charges a large per-element broadcast cost for a scalar
            # loaded from device memory. Large launches read their single step
            # on the host once and pass the bias corrections as launch scalars.
            step_value = float(state_steps[active[0]].item())
            launch_scalars = (
                scalars[:5]
                + (
                    1.0 - float(beta1) ** step_value,
                    1.0 - float(beta2) ** step_value,
                )
                + scalars[7:]
            )
            host_bc = True
        flags = {
            "NO_OTHER": True,
            "FAST_MATH": fast_math,
            "HOST_BC": host_bc,
        }
        return flags, launch_scalars

    def launch_table(
        self,
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        active,
        numels,
        amsgrad,
        maximize,
        grad_scale,
        found_inf,
        lr_tensor,
        scalars,
        dtype,
        state_dtype,
        tensor_lr,
        device,
    ):
        if not (
            len(active) >= _TABLE_MIN_TENSORS
            and max(numels) <= _TABLE_MAX_N
            and not _current_stream_capturing()
            and all(params[index].is_contiguous() for index in active)
            and all(
                group[index].is_contiguous()
                for group in (grads, exp_avgs, exp_avg_sqs)
                for index in active
            )
            and (
                not amsgrad
                or all(max_exp_avg_sqs[index].is_contiguous() for index in active)
            )
        ):
            return False
        # A pointer table collapses the 6-per-tensor launch payload into a
        # single device buffer; TritonXPU spends ~6 us per pointer argument.
        return launch_table_batched(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            active,
            numels,
            amsgrad,
            maximize,
            grad_scale,
            found_inf,
            lr_tensor,
            scalars,
            dtype,
            state_dtype,
            tensor_lr,
            device,
        )


_POLICY = _KunlunxinAdamwPolicy()


def _fused_adamw_(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    *,
    lr=0.001,
    beta1=0.9,
    beta2=0.999,
    weight_decay=0.0,
    eps=1e-8,
    amsgrad=False,
    maximize=False,
    grad_scale=None,
    found_inf=None,
):
    """Update AdamW parameters and moments in place; steps are read-only."""
    logger.debug("GEMS KUNLUNXIN _FUSED_ADAMW_")
    return _adamw._fused_adamw_run(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
        policy=_POLICY,
    )


def _fused_adamw__tensor_lr(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    *,
    lr,
    beta1=0.9,
    beta2=0.999,
    weight_decay=0.0,
    eps=1e-8,
    amsgrad=False,
    maximize=False,
    grad_scale=None,
    found_inf=None,
):
    """AdamW tensor-learning-rate overload, with device-side scalar reads."""
    logger.debug("GEMS KUNLUNXIN _FUSED_ADAMW__TENSOR_LR")
    if not isinstance(lr, torch.Tensor):
        raise TypeError("_fused_adamw_.tensor_lr requires a Tensor lr")
    return _adamw._fused_adamw_run(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
        policy=_POLICY,
    )
