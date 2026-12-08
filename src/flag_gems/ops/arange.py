import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.dense_fill import _sms
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS, launch
from flag_gems.utils.output_allocation import empty_output

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def arange_func(y_ptr, start, end, step, size, BLOCK_SIZE: tl.constexpr):
    pid = tle.program_id(0)
    y_ptr += pid * BLOCK_SIZE
    step_offset = pid * BLOCK_SIZE * step

    cols = tl.arange(0, BLOCK_SIZE)
    arange_val = cols * step + step_offset + start
    mask = cols + pid * BLOCK_SIZE
    tl.store(y_ptr + cols, arange_val, mask=mask < size)


def _arange_start_fallback(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS ARANGE")
    if dtype is torch.int64:
        start = int(start)
        end = int(end)
        step = int(step)
        if step == 0:
            raise RuntimeError("step must be nonzero")
        sgn = (step > 0) - (step < 0)
        size = (end - start + step - sgn) // step
    else:
        if dtype is torch.int64 and (
            isinstance(step, float)
            or isinstance(start, float)
            or isinstance(end, float)
        ):
            int_step = int(step)
            if int_step == 0:
                raise RuntimeError("step must be nonzero")
        size = math.ceil((end - start) / step)
    size = int(size)

    BLOCK_SIZE = 128
    grid = triton.cdiv(size, BLOCK_SIZE)

    if dtype is None:
        dtype = torch.int64

    if pin_memory is None:
        pin_memory = False

    if device is None:
        device = (
            runtime.device.name
        )  # Note(Zhengzekang): Torch default value is CPU, but triton is target to GPU.

    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)
    arange_func[grid,](result, start, end, step, size, BLOCK_SIZE)
    return result


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    return arange_start(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


@triton.jit
def _integer_range(out, start, step, N, BLOCK: tl.constexpr, INDEX64: tl.constexpr):
    if INDEX64:
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(
            tl.int64
        )
        values = start.to(tl.int64) + offsets * step.to(tl.int64)
    else:
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = start + offsets * step
    tl.store(out + offsets, values, mask=offsets < N)


def arange_start(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    if not CUDA_FAST_PATHS:
        return _arange_start_fallback(
            start,
            end,
            step,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )
    integer_args = all(isinstance(v, int) for v in (start, end, step))
    safe_float = (
        dtype == torch.float32
        and integer_args
        and max(abs(start), abs(end), abs(step)) <= 2**24
    )
    if not integer_args or (
        dtype not in (None, torch.int64, torch.int32) and not safe_float
    ):
        return _arange_start_fallback(
            start,
            end,
            step,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end > start and step < 0) or (end < start and step > 0):
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    size = max(0, (abs(end - start) + abs(step) - 1) // abs(step))
    kwargs = dict(
        dtype=torch.int64 if dtype is None else dtype,
        device=runtime.device.name if device is None else device,
    )
    if layout is not None:
        kwargs["layout"] = layout
    if pin_memory is not None:
        kwargs["pin_memory"] = pin_memory
    output = empty_output((size,), **kwargs)
    if size:
        with torch_device_fn.device(output.device):
            index64 = size * abs(step) + abs(start) >= 2**31
            block = (
                128
                if size <= 128
                else 256
                if size <= _sms(output.device) * 128
                else 1024
            )
            launch(
                _integer_range,
                (triton.cdiv(size, block),),
                output,
                start,
                step,
                size,
                block,
                index64,
                num_warps=4,
            )
    return output
