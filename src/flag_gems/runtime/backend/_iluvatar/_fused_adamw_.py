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

"""Iluvatar AdamW entry points and launch policy."""

import functools
import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops._fused_adamw_ import _adamw_update
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_adamw = importlib.import_module("flag_gems.ops._fused_adamw_")

_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


@libentry()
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
def _small_list_kernel(
    Table,
    count,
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
    PARAM_TYPE: tl.constexpr,
    STATE_TYPE: tl.constexpr,
    AMSGRAD: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_FOUND_INF: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if HAS_FOUND_INF:
        if tl.load(FoundInf) == 1.0:
            return
    # One program owns the entire physical span of one short tensor.
    row = Table + tl.program_id(0)
    p = tl.load(row).to(tl.pointer_type(PARAM_TYPE))
    g = tl.load(row + count).to(tl.pointer_type(PARAM_TYPE))
    m = tl.load(row + 2 * count).to(tl.pointer_type(STATE_TYPE))
    v = tl.load(row + 3 * count).to(tl.pointer_type(STATE_TYPE))
    mx = v
    if AMSGRAD:
        mx = tl.load(row + 4 * count).to(tl.pointer_type(STATE_TYPE))
    step = tl.load(row + 5 * count).to(tl.pointer_type(tl.float32))
    n = tl.load(row + 6 * count)
    _adamw_update(
        tl.full((), 0, tl.int64),
        p,
        g,
        m,
        v,
        mx,
        step,
        None,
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
        False,
        False,
        AMSGRAD,
        MAXIMIZE,
        HAS_GRAD_SCALE,
        HAS_FOUND_INF,
        BLOCK_SIZE,
    )


@functools.lru_cache(maxsize=1)
def _stage_table(stream, addresses, sizes):
    # The caller rereads all pointers and sizes after validating the lists.
    # Reuse only an identical table on the same device stream, so the upload
    # precedes every reader. The entry holds no user tensors or scalar values.
    host = torch.tensor(
        addresses + (sizes,), dtype=torch.int64, device="cpu", pin_memory=True
    )
    return host.to(stream.device, non_blocking=True)


def _pack_flat(tensors):
    # The CoreX JIT encodes matrix positions in a 32-bit SME mask. The
    # validated dense operands share physical order, so higher arguments
    # can be flat storage views without changing offsets or copying values.
    if len(tensors) <= 32:
        return tensors
    return tensors[:32] + tuple(
        t.as_strided((t.numel(),), (1,)) if t.ndim > 1 else t for t in tensors[32:]
    )


def _launch(
    operands,
    active,
    numels,
    scalars,
    *,
    lr,
    amsgrad,
    maximize,
    grad_scale,
    found_inf,
    contiguous_metadata,
):
    device, dtype = operands[0][0].device, operands[0][0].dtype
    # Captured graphs must not depend on a temporary host upload.
    if (
        lr is None
        and contiguous_metadata
        and len(active) >= 32
        and max(numels) <= 512
        and device.type == "cuda"
    ):
        with runtime.torch_device_fn.device(device):
            if not runtime.torch_device_fn.is_current_stream_capturing():
                addresses = _adamw._adamw_addresses(operands, active, amsgrad)
                return _launch_small_list(
                    addresses,
                    numels,
                    scalars,
                    device,
                    dtype,
                    operands[2][0].dtype,
                    amsgrad,
                    maximize,
                    grad_scale,
                    found_inf,
                )

    # Smaller tiles expose more parallel programs for a single medium tensor.
    block_cap = 1024
    if lr is None and len(numels) == 1 and 1024 < numels[0] <= 128 * 1024:
        block_cap = 512 if dtype == torch.float32 else 256
    return _adamw._launch_adamw(
        operands,
        active,
        numels,
        scalars,
        lr=lr,
        amsgrad=amsgrad,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
        contiguous_metadata=contiguous_metadata,
        block_cap=block_cap,
        pack_flat=_pack_flat,
    )


def _launch_small_list(
    addresses,
    sizes,
    scalars,
    device,
    dtype,
    state_dtype,
    amsgrad,
    maximize,
    grad_scale,
    found_inf,
):
    table = _stage_table(torch.cuda.current_stream(device), addresses, tuple(sizes))
    count = len(sizes)
    block = triton.next_power_of_2(max(sizes))
    _small_list_kernel[(count,)](
        table,
        count,
        grad_scale,
        found_inf,
        *scalars,
        PARAM_TYPE=_TL_DTYPES[dtype],
        STATE_TYPE=_TL_DTYPES[state_dtype],
        AMSGRAD=amsgrad,
        MAXIMIZE=maximize,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_FOUND_INF=found_inf is not None,
        BLOCK_SIZE=block,
        num_warps=min(4, triton.cdiv(block, 64)),
        enable_fp_fusion=False,
    )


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
    logger.debug("GEMS ILUVATAR _FUSED_ADAMW_")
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
        launch=_launch,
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
    logger.debug("GEMS ILUVATAR _FUSED_ADAMW__TENSOR_LR")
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
        launch=_launch,
    )
