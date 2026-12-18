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
import itertools
import logging
import math
import numbers
import operator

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


def _flat_views(groups):
    # CoreX uses argument positions as bits in a 32-bit SME mask. A batch
    # with more than six tensors can put a matrix beyond bit 31. Check the
    # original layouts before passing flat physical views to the shared op.
    params = groups[0]
    if len(params) <= 6 or all(
        isinstance(p, torch.Tensor) and p.ndim <= 1 for p in params
    ):
        return groups
    for i, p in enumerate(params):
        if not isinstance(p, torch.Tensor) or p.layout != torch.strided:
            return groups
        if not _adamw._adamw_dense(p):
            return groups
        for group in groups[1:5]:
            if not group:
                continue
            t = group[i]
            if (
                not isinstance(t, torch.Tensor)
                or t.layout != torch.strided
                or t.shape != p.shape
            ):
                return groups
            if not (p.is_contiguous() and t.is_contiguous()) and any(
                size != 1 and a != b
                for size, a, b in zip(p.shape, p.stride(), t.stride())
            ):
                return groups
    # Flatten all five lists together to preserve the shape contract. Steps
    # are scalar tensors and cannot set an SME bit.
    return tuple(
        [t.as_strided((t.numel(),), (1,)) if t.ndim > 1 else t for t in group]
        for group in groups[:5]
    ) + (groups[5],)


def _contiguous_inputs(groups, device, dtype, state_dtype):
    # A single bucket per expected dtype checks every device and dtype. Use
    # the shared implementation for subclasses and uncommon layouts.
    if _adamw._group_metadata is None:
        return False
    if not set(map(type, itertools.chain.from_iterable(groups))) <= {
        torch.Tensor,
        torch.nn.Parameter,
    }:
        return False
    main = list(itertools.chain.from_iterable(groups[:5]))
    if state_dtype == dtype:
        batches = ((main, dtype),)
    else:
        split = 2 * len(groups[0])
        batches = ((main[:split], dtype), (main[split:], state_dtype))
    for tensors, expected in batches:
        buckets = _adamw._group_metadata([tensors], False)
        if len(buckets) != 1 or (device, expected) not in buckets:
            return False
    shape = operator.attrgetter("shape")
    shapes = tuple(map(shape, groups[0]))
    steps = groups[5]
    return (
        set(map(operator.attrgetter("layout"), main)) == {torch.strided}
        and all(map(torch.Tensor.is_contiguous, main))
        and all(
            all(map(operator.eq, map(shape, group), shapes))
            for group in groups[1:5]
            if group
        )
        and set(map(operator.attrgetter("dtype", "device", "layout"), steps))
        == {(torch.float32, device, torch.strided)}
        and set(map(torch.Tensor.numel, steps)) == {1}
    )


def _launch_fast(
    groups,
    sizes,
    *,
    lr,
    beta1,
    beta2,
    weight_decay,
    eps,
    amsgrad,
    maximize,
    grad_scale,
    found_inf,
):
    params, grads, m, v, mx, steps = groups
    device, dtype = params[0].device, params[0].dtype
    for name, tensor in (("grad_scale", grad_scale), ("found_inf", found_inf)):
        if tensor is not None:
            _adamw._adamw_device_scalar(tensor, name, device)
    scalars = (
        float(lr),
        float(beta1),
        float(beta2),
        1.0 - beta1,
        1.0 - beta2,
        math.log(beta1) if beta1 else -math.inf,
        math.log(beta2) if beta2 else -math.inf,
        float(weight_decay),
        float(eps),
    )
    if len(params) == 1:
        block = 512 if dtype == torch.float32 else 256
        _adamw._fused_adamw_kernel[(triton.cdiv(sizes[0], block),)](
            params[0],
            grads[0],
            m[0],
            v[0],
            (mx if amsgrad else v)[0],
            steps[0],
            None,
            grad_scale,
            found_inf,
            sizes[0],
            *scalars,
            DOUBLE=False,
            TENSOR_LR=False,
            AMSGRAD=amsgrad,
            MAXIMIZE=maximize,
            HAS_GRAD_SCALE=grad_scale is not None,
            HAS_FOUND_INF=found_inf is not None,
            BLOCK_SIZE=block,
            enable_fp_fusion=False,
        )
        return
    addresses = tuple(tuple(map(torch.Tensor.data_ptr, group)) for group in groups[:4])
    addresses += (
        tuple(map(torch.Tensor.data_ptr, mx)) if amsgrad else addresses[3],
        tuple(map(torch.Tensor.data_ptr, steps)),
    )
    if 0 in sizes:
        active = [i for i, n in enumerate(sizes) if n]
        addresses = tuple(tuple(map(group.__getitem__, active)) for group in addresses)
        sizes = tuple(map(sizes.__getitem__, active))
    _launch_small_list(
        addresses,
        sizes,
        scalars,
        device,
        dtype,
        m[0].dtype,
        amsgrad,
        maximize,
        grad_scale,
        found_inf,
    )


def _fast_sizes(groups, kwargs):
    params = groups[0]
    count = len(params)
    if (count != 1 and count < 32) or isinstance(kwargs["lr"], torch.Tensor):
        return None
    p, m = params[0], groups[2][0]
    if not isinstance(p, torch.Tensor) or not isinstance(m, torch.Tensor):
        return None
    if p.device.type != "cuda" or p.dtype not in _TL_DTYPES:
        return None
    if count == 1 and not 1024 < p.numel() <= 128 * 1024:
        return None
    if m.dtype != p.dtype and not (
        p.dtype == torch.float32 and m.dtype == torch.bfloat16
    ):
        return None
    for name in ("lr", "beta1", "beta2", "weight_decay", "eps"):
        value = kwargs[name]
        if not isinstance(value, numbers.Real) or not math.isfinite(value) or value < 0:
            return None
    if kwargs["beta1"] >= 1 or kwargs["beta2"] >= 1:
        return None
    if not _contiguous_inputs(groups, p.device, p.dtype, m.dtype):
        return None
    sizes = tuple(map(torch.Tensor.numel, params))
    if count > 1 and (max(sizes) > 512 or count - sizes.count(0) < 32):
        return None
    return sizes


def _run(*groups, **kwargs):
    # Preserve the shared operator's diagnostics for malformed lists. Only
    # normalized, fully validated scalar-LR inputs use a specialized launch.
    if not all(isinstance(group, (list, tuple)) for group in groups):
        return _adamw._fused_adamw_run(*groups, **kwargs)
    params = groups[0]
    count = len(params)
    if not count or any(
        len(group) != (0 if i == 4 and not kwargs["amsgrad"] else count)
        for i, group in enumerate(groups)
    ):
        return _adamw._fused_adamw_run(*groups, **kwargs)
    sizes = _fast_sizes(groups, kwargs)
    if sizes is not None:
        with runtime.torch_device_fn.device(params[0].device):
            if count == 1 or not runtime.torch_device_fn.is_current_stream_capturing():
                return _launch_fast(groups, sizes, **kwargs)
    return _adamw._fused_adamw_run(*_flat_views(groups), **kwargs)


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
    return _run(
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
    return _run(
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
    )
