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

"""GCU400 einsum specialization: dispatch common equations to Triton paths inside the use_gems() context.

aten's generic einsum is split into a chain of pointwise + generic reductions on the enflame backend;
`i,i->` on 65536 elements compiles a single-block reduction kernel needing 2.6MB DSM (hardware limit
917504B), which directly raises OutOfResources; `i,j->ij` lands on the broadcast-mul gather path.
This module takes over only within the FlagGems registration context; the native reference still uses the original aten
implementation.
"""

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ORIGINAL_EINSUM = torch.einsum
_DOT_SINGLE_MAX = 4096
_DOT_BLOCK = 4096
_TRACE_SINGLE_MAX = 1024
_TRACE_BLOCK = 256
_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


@triton.jit
def _einsum_dot_single(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    xv = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr, tl.sum(xv * yv))


@triton.jit
def _einsum_dot_partial(x_ptr, y_ptr, partial_ptr, N, BLOCK: tl.constexpr):
    # Each program reduces one BLOCK segment; the in-block state vector has fixed length, so DSM is decoupled from N
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    xv = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(partial_ptr + pid, tl.sum(xv * yv))


@triton.jit
def _einsum_reduce_final(partial_ptr, out_ptr, M, BLOCK_M: tl.constexpr):
    offsets = tl.arange(0, BLOCK_M)
    vals = tl.load(partial_ptr + offsets, mask=offsets < M, other=0.0)
    tl.store(out_ptr, tl.sum(vals))


@triton.jit
def _einsum_trace_single(a_ptr, out_ptr, N, STRIDE, BLOCK: tl.constexpr):
    # The diagonal element a[i, i] has stride stride(0)+stride(1); the upper bound of N is guarded on the host
    offsets = tl.arange(0, BLOCK)
    vals = tl.load(a_ptr + offsets * STRIDE, mask=offsets < N, other=0.0).to(tl.float32)
    tl.store(out_ptr, tl.sum(vals))


@triton.jit
def _einsum_trace_partial(a_ptr, partial_ptr, N, STRIDE, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(a_ptr + offsets * STRIDE, mask=offsets < N, other=0.0).to(tl.float32)
    tl.store(partial_ptr + pid, tl.sum(vals))


def _einsum_dot(x, y):
    # Deferred import avoids a circular dependency during flag_gems initialization; fp32 partial sums match einsum
    # reduction semantics
    from flag_gems.runtime import torch_device_fn

    num_elements = x.numel()
    out = torch.empty((), dtype=x.dtype, device=x.device)
    with torch_device_fn.device(x.device):
        if num_elements <= _DOT_SINGLE_MAX:
            _einsum_dot_single[(1,)](
                x,
                y,
                out,
                num_elements,
                BLOCK=triton.next_power_of_2(num_elements),
                num_warps=4,
            )
        else:
            num_partials = triton.cdiv(num_elements, _DOT_BLOCK)
            partial = torch.empty((num_partials,), dtype=torch.float32, device=x.device)
            _einsum_dot_partial[(num_partials,)](
                x, y, partial, num_elements, BLOCK=_DOT_BLOCK, num_warps=8
            )
            _einsum_reduce_final[(1,)](
                partial,
                out,
                num_partials,
                BLOCK_M=triton.next_power_of_2(num_partials),
                num_warps=4,
            )
    return out


def _einsum_trace(a):
    from flag_gems.runtime import torch_device_fn

    n = a.shape[0]
    stride = a.stride(0) + a.stride(1)
    out = torch.empty((), dtype=a.dtype, device=a.device)
    with torch_device_fn.device(a.device):
        if n <= _TRACE_SINGLE_MAX:
            _einsum_trace_single[(1,)](
                a, out, n, stride, BLOCK=triton.next_power_of_2(n), num_warps=4
            )
        else:
            num_partials = triton.cdiv(n, _TRACE_BLOCK)
            partial = torch.empty((num_partials,), dtype=torch.float32, device=a.device)
            _einsum_trace_partial[(num_partials,)](
                a, partial, n, stride, BLOCK=_TRACE_BLOCK, num_warps=4
            )
            _einsum_reduce_final[(1,)](
                partial,
                out,
                num_partials,
                BLOCK_M=triton.next_power_of_2(num_partials),
                num_warps=2,
            )
    return out


def _einsum_gemm_2d(a, b):
    if (
        a.dim() == 2
        and b.dim() == 2
        and a.dtype == b.dtype
        and a.dtype in _FLOAT_DTYPES
        and a.device == b.device
        and a.shape[1] == b.shape[0]
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        import flag_gems

        return flag_gems.mm(a, b)
    return None


def _einsum_gemm_batched(a, b):
    if (
        a.dim() == 3
        and b.dim() == 3
        and a.dtype == b.dtype
        and a.dtype in _FLOAT_DTYPES
        and a.device == b.device
        and a.shape[0] == b.shape[0]
        and a.shape[2] == b.shape[1]
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        import flag_gems

        return flag_gems.bmm(a, b)
    return None


def _einsum_ellipsis_gemm(a, b):
    if (
        a.dim() >= 2
        and b.dim() >= 2
        and a.dtype == b.dtype
        and a.dtype in _FLOAT_DTYPES
        and a.device == b.device
        and a.shape[:-2] == b.shape[:-2]
        and a.shape[-1] == b.shape[-2]
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        import flag_gems

        m, k = a.shape[-2], a.shape[-1]
        n = b.shape[-1]
        batch = math.prod(a.shape[:-2]) if a.dim() > 2 else 1
        left = a.reshape(batch, m, k)
        right = b.reshape(batch, k, n)
        out = flag_gems.bmm(left, right)
        return out.reshape(*a.shape[:-2], m, n)
    return None


def _gems_is_active():
    # use_gems().__enter__ sets this global via enable() and deletes it on exit
    try:
        import flag_gems

        return getattr(flag_gems, "current_work_registrar", None) is not None
    except Exception:
        return False


def _dispatch(equation, operands):
    import flag_gems

    eq = equation.replace(" ", "")
    if eq == "i,i->":
        x, y = operands[0], operands[1]
        if (
            x.dim() == 1
            and y.dim() == 1
            and x.numel() == y.numel()
            and 0 < x.numel() < 2**31
            and x.dtype == y.dtype
            and x.dtype in _FLOAT_DTYPES
        ):
            # A 1D view may carry a stride; the native aten path crashes on GCU with a DSM overflow for such inputs,
            # so here, following the same precedent as enflame fused outer, we make it contiguous before entering the
            # dedicated kernel
            if not x.is_contiguous():
                x = x.contiguous()
            if not y.is_contiguous():
                y = y.contiguous()
            return _einsum_dot(x, y)
        if x.dim() == 1 and y.dim() == 1 and x.numel() == y.numel():
            # int / mixed dtype: native einsum crashes at compile time on GCU for this shape,
            # so we use the FlagGems mul+sum combination (same promotion semantics as aten)
            return flag_gems.sum(flag_gems.mul(x, y))
        return _ORIGINAL_EINSUM(equation, *operands)
    if eq == "ii->":
        a = operands[0]
        n = a.shape[0] if a.dim() == 2 else 0
        if (
            a.dim() == 2
            and a.shape[0] == a.shape[1]
            and a.dtype in _FLOAT_DTYPES
            and 0 < n < 2**16
            and n * (n + 1) < 2**31
            and a.is_contiguous()
        ):
            return _einsum_trace(a)
        if a.dim() == 2 and a.shape[0] == a.shape[1]:
            return flag_gems.sum(flag_gems.diagonal_copy(a))
        return _ORIGINAL_EINSUM(equation, *operands)
    if eq == "i,j->ij":
        x, y = operands[0], operands[1]
        if (
            x.dim() == 1
            and y.dim() == 1
            and x.dtype == y.dtype
            and x.dtype in _FLOAT_DTYPES
            and x.device == y.device
        ):
            # Directly call enflame's row-streaming Triton kernel, avoiding the aten broadcasting mul path
            return flag_gems.outer(x, y)
        return _ORIGINAL_EINSUM(equation, *operands)
    if eq == "ij,jk->ik":
        out = _einsum_gemm_2d(operands[0], operands[1])
        return out if out is not None else _ORIGINAL_EINSUM(equation, *operands)
    if eq == "bij,bjk->bik":
        out = _einsum_gemm_batched(operands[0], operands[1])
        return out if out is not None else _ORIGINAL_EINSUM(equation, *operands)
    if eq == "...ij,...jk->...ik":
        out = _einsum_ellipsis_gemm(operands[0], operands[1])
        return out if out is not None else _ORIGINAL_EINSUM(equation, *operands)
    if eq == "ii->i":
        return torch.diagonal(operands[0])
    if eq == "ij->ji":
        return operands[0].transpose(0, 1)
    if eq == "ijk->kji":
        return operands[0].permute(2, 1, 0)
    if eq == "ijk->":
        a = operands[0]
        if a.dim() == 3 and a.dtype in _FLOAT_DTYPES and a.is_contiguous():
            return flag_gems.sum(a)
        return _ORIGINAL_EINSUM(equation, *operands)
    if eq == "ijk->j":
        a = operands[0]
        if a.dim() == 3 and a.dtype in _FLOAT_DTYPES and a.is_contiguous():
            return flag_gems.sum_dim(a, dim=(0, 2))
        return _ORIGINAL_EINSUM(equation, *operands)
    # Uncovered equations keep native aten behavior to avoid affecting other operators
    return _ORIGINAL_EINSUM(equation, *operands)


def _torch_einsum_eligible(operands):
    try:
        import flag_gems

        dev = flag_gems.device
    except Exception:
        return False
    return bool(operands) and all(
        isinstance(o, torch.Tensor) and o.device.type == dev and not o.requires_grad
        for o in operands
    )


def einsum(equation, *operands, **kwargs):
    logger.debug("GEMS_ENFLAME_GCU400 EINSUM")
    if kwargs:
        return _ORIGINAL_EINSUM(equation, *operands, **kwargs)
    return _dispatch(equation, operands)


def _torch_einsum(equation, *operands, **kwargs):
    # Only take over inside a use_gems() context on device tensors without autograd graphs.
    if not kwargs and _gems_is_active() and _torch_einsum_eligible(operands):
        try:
            return _dispatch(equation, operands)
        except Exception:
            logger.debug(
                "GEMS_ENFLAME_GCU400 EINSUM fell back for equation %s", equation
            )
    return _ORIGINAL_EINSUM(equation, *operands, **kwargs)


torch.einsum = _torch_einsum
