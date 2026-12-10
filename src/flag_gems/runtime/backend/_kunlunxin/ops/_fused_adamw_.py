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

"""Kunlunxin pointer-table launcher for fused AdamW tensor batches.

TritonXPU's per-launch argument processing costs roughly 6 us per tensor
pointer, so a 256-tensor AdamW list spends milliseconds *before* the GPU sees
work. This launcher packs the per-tensor addresses into one int64 device table
and launches a 2D grid (blocks, tensors) whose per-program argument payload is
constant. Correctness-critical validation is still done by the caller before
this module is reached.
"""

import torch
import triton
import triton.language as tl

from flag_gems.ops._fused_adamw_ import _adamw_update

_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

_TABLE_GROUPS = 6  # Param, Grad, ExpAvg, ExpAvgSq, MaxExpAvgSq, Step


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
    REFINE_RSQRT: tl.constexpr,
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
        REFINE_RSQRT,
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
        REFINE_RSQRT=dtype is torch.float32,
        TENSOR_LR=tensor_lr,
        AMSGRAD=amsgrad,
        MAXIMIZE=maximize,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_FOUND_INF=found_inf is not None,
    )
    return True
