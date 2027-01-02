import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from ..utils.double_die import is_double_die_enabled

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _mean_dim_tiled_kernel(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    input_dtype = input_ptr.dtype.element_ty
    if tl.constexpr(input_dtype == tl.float16) or tl.constexpr(
        input_dtype == tl.bfloat16
    ):
        ACC_DTYPE = tl.float32
    else:
        ACC_DTYPE = input_dtype

    pid_k = ext.program_id(0)
    pid_m = ext.program_id(1)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rows = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_K,), dtype=ACC_DTYPE)
    # Load several reduction rows together. Both the tile sum and the running
    # accumulation use ACC_DTYPE; masked rows contribute zero to the full mean.
    for start_n in range(0, N, BLOCK_N):
        n_offsets = start_n + rows
        offsets = (pid_m * N + n_offsets[:, None]) * K + k_offsets[None, :]
        values = tl.load(
            input_ptr + offsets,
            mask=(n_offsets[:, None] < N) & (k_offsets[None, :] < K),
            other=0.0,
        )
        acc += tl.sum(values.to(ACC_DTYPE), axis=0)
    tl.store(output_ptr + pid_m * K + k_offsets, acc / N, mask=k_offsets < K)


def mean_dim(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_EVAS MEAN_DIM")
    from flag_gems.ops.mean import mean_dim as common_mean_dim

    if isinstance(dim, int):
        dims = [dim]
    elif isinstance(dim, (list, tuple)):
        dims = dim
    else:
        return common_mean_dim(inp, dim, keepdim, dtype=dtype)

    if (
        inp.ndim == 0
        or len(dims) != 1
        or inp.device.type != "lpu"
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return common_mean_dim(inp, dim, keepdim, dtype=dtype)

    axis = dims[0] % inp.ndim
    shape = list(inp.shape)
    M = math.prod(shape[:axis])
    N = shape[axis]
    K = math.prod(shape[axis + 1 :])
    if K < 64 or M == 0 or N == 0:
        return common_mean_dim(inp, dim, keepdim, dtype=dtype)

    inp = inp.contiguous()
    shape[axis] = 1
    out_dtype = inp.dtype if dtype is None else dtype
    double = is_double_die_enabled()
    use_split_out = double and axis > 0 and shape[0] > 1
    if double:
        out = torch.ops.lpu.empty_with_format(
            shape,
            dtype=out_dtype,
            device=inp.device,
            split_dim=0 if use_split_out else None,
            die_affinity=0,
        )
    else:
        out = torch.empty(shape, dtype=out_dtype, device=inp.device)
    block_n = 16
    block_k = min(1024, triton.next_power_of_2(K))
    with torch_device_fn.device(inp.device):
        _mean_dim_tiled_kernel[(triton.cdiv(K, block_k), M)](
            out,
            inp,
            M,
            N,
            K,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )
    return out if keepdim else out.squeeze(dim=axis)
