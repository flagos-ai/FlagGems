"""Dense CUDA stores shared by fill_ and zero tensor construction."""
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.kernel_launch import launch


@triton.jit
def _fill_contiguous(
    out, value, M, BLOCK: tl.constexpr, INDEX64: tl.constexpr, PERSISTENT: tl.constexpr
):
    pid = tl.program_id(0)
    if INDEX64:
        begin = pid.to(tl.int64) * BLOCK
        lanes = tl.arange(0, BLOCK).to(tl.int64)
    else:
        begin = pid * BLOCK
        lanes = tl.arange(0, BLOCK)
    if PERSISTENT:
        jump = tl.num_programs(0) * BLOCK
        for start in range(begin, M, jump):
            offsets = start + lanes
            tl.store(out + offsets, value, mask=offsets < M)
    else:
        offsets = begin + lanes
        tl.store(out + offsets, value, mask=offsets < M)


_DEVICE_SMS = {}


def _sms(device):
    if device not in _DEVICE_SMS:
        _DEVICE_SMS[device] = torch_device_fn.get_device_properties(
            device
        ).multi_processor_count
    return _DEVICE_SMS[device]


def _fill_launch(tensor, value):
    n = tensor.numel()
    if n:
        with torch_device_fn.device(tensor.device):
            block = 1024
            ctas = triton.cdiv(n, block)
            capacity = _sms(tensor.device) * 4
            # Persistent scheduling helps cache-sized writes; streaming writes
            # use a full grid to avoid long serial loops within each CTA.
            grid = min(ctas, capacity) if ctas <= capacity * 4 else ctas
            launch(
                _fill_contiguous,
                (grid,),
                tensor,
                value,
                n,
                block,
                n >= 2**31,
                ctas > grid,
                num_warps=4,
            )
    return tensor
