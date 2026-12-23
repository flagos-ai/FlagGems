import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

from .nonzero import _is_nonzero_int64
from .wide_arithmetic import _buffer, _launch, _words

logger = logging.getLogger(__name__)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("count_nonzero"), key=["numel"])
@triton.jit
def count_nonzero_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid_x = ext.program_id(0)

    nonzero_count = tl.full((), value=0, dtype=tl.int32)
    for start_n in range(0, N, BLOCK_SIZE):
        cols_offsets = start_n + tl.arange(0, BLOCK_SIZE)
        offset = pid_x * N + cols_offsets
        mask = (offset < numel) & (cols_offsets < N)
        x = tl.load(x_ptr + offset, mask=mask, other=0)
        is_nonzero = (x != 0).to(tl.int32)
        nonzero_count += tl.sum(is_nonzero)

    tl.store(out_ptr + pid_x, nonzero_count)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("count_nonzero"), key=["numel"])
@triton.jit
def count_nonzero_combin_kernel_1(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid_x = ext.program_id(0)
    nonzero_count = tl.full((), value=0, dtype=tl.int32)
    for start_n in range(0, N, BLOCK_SIZE):
        cols_offsets = start_n + tl.arange(0, BLOCK_SIZE)
        offset = pid_x * N + cols_offsets
        mask = (offset < numel) & (cols_offsets < N)
        x = tl.load(x_ptr + offset, mask=mask, other=0)
        nonzero_count += tl.sum(x)
    tl.store(out_ptr + pid_x, nonzero_count)


@libentry()
@triton.jit
def count_nonzero_combin_kernel(
    x_ptr, combin_ptr, N, combin_N, numel, BLOCK_SIZE: tl.constexpr
):
    pid_x = ext.program_id(0)
    pid_y = ext.program_id(1)
    cols_offsets = pid_y * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offset = pid_x * N + cols_offsets
    mask = (offset < numel) & (cols_offsets < N)
    x = tl.load(x_ptr + offset, mask=mask, other=0)
    is_nonzero = (x != 0).to(tl.int32)
    nonzero_count = tl.sum(is_nonzero)
    tl.store(combin_ptr + pid_x * combin_N + pid_y, nonzero_count)


@libentry()
@triton.jit
def count_nonzero_kernel_1(inp, mid, numel, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < numel
    x = tl.load(inp + offset, mask=mask, other=0)
    is_nonzero = (x != 0).to(tl.int32)
    count = tl.sum(is_nonzero)
    tl.store(mid + pid, count)


@libentry()
@triton.jit
def count_nonzero_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    total = tl.full((), value=0, dtype=tl.int32)
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < mid_size
    val = tl.load(mid + offset, mask=mask, other=0)
    total += tl.sum(val)
    tl.store(out, total)


def _int64_to_nonzero_bool(x):
    if x.numel() == 0:
        return torch.empty(x.shape, dtype=torch.bool, device=x.device)
    x_contig = x.contiguous()
    shape = x_contig.shape
    out = torch.empty(shape, dtype=torch.bool, device=x_contig.device)
    _launch(
        _is_nonzero_int64,
        list(_words(x_contig, shape)),
        (),
        [_buffer(out, shape)],
        shape,
    )
    return out


def count_nonzero(x, dim=None):
    logger.debug("GEMS_EVAS COUNT_NONZERO")
    if x.is_sparse:
        # COO duplicates must be combined before testing for zero.
        x = x.to_dense()  # allow-torch-compute
    if x.dtype == torch.int64:
        x = _int64_to_nonzero_bool(x)
    if isinstance(dim, (tuple, list)):
        if len(dim) == 0:
            dim = None
        elif len(dim) == 1:
            dim = dim[0]
        else:
            if x.ndim == 0:
                for d in dim:
                    assert d in (-1, 0), "Invalid dim"
                dim = None
            else:
                for d in dim:
                    assert -x.ndim <= d < x.ndim, "Invalid dim"
                dims = sorted({d % x.ndim for d in dim})
                kept = [x.shape[i] for i in range(x.ndim) if i not in dims]
                if x.numel() == 0:
                    return torch.zeros(kept, dtype=torch.int64, device=x.device)
                reduced = math.prod(x.shape[i] for i in dims)
                x = dim_compress(x, dims).contiguous().reshape(*kept, reduced)
                dim = len(kept)
    if dim is not None:
        if x.ndim == 0:
            assert dim in (-1, 0), "Invalid dim"
            dim = None
        else:
            assert -x.ndim <= dim < x.ndim, "Invalid dim"
            dim = dim % x.ndim
    if dim is not None:
        shape = x.shape
        out_shape = list(shape)
        del out_shape[dim]
        if x.numel() == 0:
            return torch.zeros(out_shape, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 2048
        numel = x.numel()
        x = dim_compress(x, dim)
        x = x.contiguous().flatten()
        combin_shape = list(shape)
        combin_shape[dim] = triton.cdiv(combin_shape[dim], BLOCK_SIZE)
        if combin_shape[dim] != 1:
            combin = torch.zeros(combin_shape, dtype=torch.int32, device=x.device)
            grid = (triton.cdiv(numel, shape[dim]), combin_shape[dim], 1)
            count_nonzero_combin_kernel[grid](
                x, combin, shape[dim], combin_shape[dim], numel, BLOCK_SIZE
            )
            x = combin
            shape = x.shape
            numel = x.numel()
            out_shape = list(shape)
            del out_shape[dim]
            out = torch.zeros(out_shape, dtype=torch.int32, device=x.device)
            grid = lambda meta: (triton.cdiv(numel, shape[dim]),)
            count_nonzero_combin_kernel_1[grid](x, out, shape[dim], numel)
            return out.to(torch.int64)
        out = torch.zeros(out_shape, dtype=torch.int32, device=x.device)
        grid = lambda meta: (triton.cdiv(numel, shape[dim]),)
        count_nonzero_kernel[grid](x, out, shape[dim], numel)
        return out.to(torch.int64)
    else:
        if x.numel() == 0:
            return torch.zeros([], dtype=torch.int64, device=x.device)
        x = x.contiguous().flatten()
        numel = x.numel()
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(numel)))
        mid_size = triton.cdiv(numel, block_size)
        block_mid = triton.next_power_of_2(mid_size)
        mid = torch.empty((mid_size,), dtype=torch.int32, device=x.device)
        out = torch.zeros([], dtype=torch.int32, device=x.device)
        with torch_device_fn.device(x.device):
            count_nonzero_kernel_1[(mid_size, 1, 1)](x, mid, numel, block_size)
            count_nonzero_kernel_2[(1, 1, 1)](mid, out, mid_size, block_mid)
        return out.to(torch.int64)
