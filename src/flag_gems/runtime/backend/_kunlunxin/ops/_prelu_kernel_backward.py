import logging
import threading
import weakref

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_SCALAR_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


# Host mirror of a single-element weight tensor. The kernel takes the scalar by
# value because loading a 1-element pointer inside the kernel inserts a
# gm2lm+mfence per program on this backend and measured 1.4-2.2x slower on the
# fast path. Filling the host mirror costs one `.item()` sync per cache miss
# (including the first call); the cache amortizes it across repeated calls with
# the same weight.
#
# Staleness: PyTorch's `_version` counter catches regular in-place mutations
# (`fill_`, `copy_`, view/detach writes), but writes through `.data` or a raw
# storage alias bypass the counter and are not detected; callers using those
# unsafe mutations must not rely on the cached fast path. The storage itself is
# thread-local and keyed by device and tensor identity, and the weakref keeps
# the cache from pinning tensor storage alive.
class _ScalarWeightCache(threading.local):
    def __init__(self):
        self.entries = {}


_SCALAR_WEIGHT_CACHE = _ScalarWeightCache()


def _cached_scalar_weight(weight):
    key = (weight.device, id(weight))
    entries = _SCALAR_WEIGHT_CACHE.entries
    version = weight._version
    data_ptr = weight.data_ptr()
    entry = entries.get(key)
    if (
        entry is not None
        and entry[0]() is weight
        and entry[1] == version
        and entry[2] == data_ptr
    ):
        return entry[3]
    value = float(weight.item())
    if len(entries) >= 64:
        entries.clear()
    entries[key] = (weakref.ref(weight), version, data_ptr, value)
    return value


@libentry()
@triton.jit(do_not_specialize=["weight"])
def _prelu_kernel_backward_scalar_kernel(
    grad_output_ptr,
    x_ptr,
    weight,
    grad_input_ptr,
    grad_weight_ptr,
    n_elements,
    TILE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    USE_BITS: tl.constexpr,
):
    """Scalar-weight fast path, one flat 1-D tile per program.

    The arithmetic runs in fp32: a half-precision `tl.where` on two tensor
    operands lowers to the slow scalar select on this backend. For fp32
    inputs, positivity uses the same signed-IEEE semantics as the broadcast
    path's bit test: the fp32 compare flushes positive subnormals to zero,
    while a direct int bitcast/compare de-vectorizes this fast path. Reading
    the raw fp32 bits through the same pointer as int32, converting them
    numerically to fp32 and guarding NaNs with the original value gives the
    exact `(bits > 0) & (bits <= 0x7F800000)` predicate while keeping the
    `tl.where` condition a vectorized fp32 compare. For fp16/bf16 the widened
    compare matches the broadcast path.
    """
    pid = tl.program_id(0)
    offsets = pid * TILE + tl.arange(0, TILE)
    if NEED_MASK:
        mask = offsets < n_elements
        grad_output = tl.load(grad_output_ptr + offsets, mask=mask).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    else:
        grad_output = tl.load(grad_output_ptr + offsets).to(tl.float32)
        x = tl.load(x_ptr + offsets).to(tl.float32)
    if USE_BITS:
        xb_ptr = x_ptr.to(tl.pointer_type(tl.int32))
        if NEED_MASK:
            bits = tl.load(xb_ptr + offsets, mask=mask)
        else:
            bits = tl.load(xb_ptr + offsets)
        numeric_bits = bits.to(tl.float32)
        finite = (x * 0.0) == 0.0
        positive = tl.where(finite, numeric_bits, x) > 0.0
    else:
        positive = x > 0.0
    grad_input = tl.where(positive, grad_output, grad_output * weight)
    grad_weight = tl.where(positive, 0.0, grad_output * x)
    if NEED_MASK:
        tl.store(grad_input_ptr + offsets, grad_input, mask=mask)
        tl.store(grad_weight_ptr + offsets, grad_weight, mask=mask)
    else:
        tl.store(grad_input_ptr + offsets, grad_input)
        tl.store(grad_weight_ptr + offsets, grad_weight)


def _scalar_launch_config(n, dtype):
    if n <= 4096:
        return 1, triton.next_power_of_2(n), 4
    if n <= 131072:
        tile = 16384
    elif n <= 1048576:
        tile = 32768
    else:
        tile = 32768 if dtype == torch.float32 else 65536
    grid = triton.cdiv(n, tile)
    warps = 8 if tile <= 32768 else 16
    return grid, tile, warps


def _prelu_kernel_backward_scalar(grad_output, x, weight):
    n = x.numel()
    grad_input = torch.empty_like(x)
    grad_weight = torch.empty_like(x)
    if n == 0:
        return grad_input, grad_weight
    weight_value = _cached_scalar_weight(weight)
    grid, tile, num_warps = _scalar_launch_config(n, x.dtype)
    need_mask = (n % tile) != 0
    with bf16_fast_store(x.dtype), torch_device_fn.device(x.device):
        _prelu_kernel_backward_scalar_kernel[(grid,)](
            grad_output,
            x,
            weight_value,
            grad_input,
            grad_weight,
            n,
            TILE=tile,
            NEED_MASK=need_mask,
            USE_BITS=(x.dtype == torch.float32),
            num_warps=num_warps,
            buffer_size_limit=2048,
        )
    return grad_input, grad_weight


@pointwise_dynamic(
    is_tensor=[True, True, True],
    num_outputs=2,
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")],
)
@triton.jit
def _prelu_kernel_backward_tensor_func(grad_output, x, weight):
    g = grad_output.to(tl.float32)
    x_f = x.to(tl.float32)
    weight = weight.to(tl.float32)
    if x.dtype == tl.float32:
        # Same signed-IEEE predicate as the scalar fast path: XPU fp32
        # compares flush subnormals to zero, so classify the raw fp32 bits.
        bits = x.to(tl.int32, bitcast=True)
        positive = (bits > 0) & (bits <= 0x7F800000)
    else:
        positive = x_f > 0.0
    grad_input = tl.where(positive, g, g * weight)
    grad_weight = tl.where(positive, 0.0, g * x_f)
    return grad_input, grad_weight


def _prelu_kernel_backward(*args, **kwargs):
    logger.debug("GEMS_KUNLUNXIN _PRELU_KERNEL_BACKWARD")
    if len(args) >= 3:
        grad_output, x, weight = args[0], args[1], args[2]
    else:
        grad_output = kwargs.get("grad_output")
        x = kwargs.get("self")
        weight = kwargs.get("weight")

    if grad_output is None or x is None or weight is None:
        raise ValueError(
            "_prelu_kernel_backward expects (grad_output, self, weight) as arguments."
        )

    if (
        grad_output.device.type != flag_gems.device
        or x.device.type != flag_gems.device
        or weight.device.type != flag_gems.device
    ):
        raise RuntimeError(
            f"_prelu_kernel_backward: all tensors must be "
            f"{flag_gems.device} tensors for Triton kernel."
        )

    # Match the generic operator's dtype contract: mixed-dtype inputs are
    # normalized to x.dtype before choosing the scalar fast path or the
    # broadcast fallback, so both outputs keep x.dtype instead of the
    # promoted dtype from pointwise_dynamic.
    if weight.dtype != x.dtype:
        weight = weight.to(dtype=x.dtype)
    if grad_output.dtype != x.dtype:
        grad_output = grad_output.to(dtype=x.dtype)

    if (
        weight.numel() == 1
        and x.dtype in _SCALAR_DTYPES
        and grad_output.shape == x.shape
        and grad_output.is_contiguous()
        and x.is_contiguous()
    ):
        return _prelu_kernel_backward_scalar(grad_output, x, weight)

    return _prelu_kernel_backward_tensor_func(grad_output, x, weight)
