import logging

import torch
import triton
from triton import language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.pointwise_dynamic import pointwise_dynamic
from flag_gems.utils.shape_utils import c_contiguous_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS_EVAS REPEAT_INTERLEAVE_SELF_INT")
    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )
    inp_shape = list(inp.shape)
    output_shape = list(inp.shape)

    if dim < 0:
        dim = dim + len(inp_shape)

    output_shape[dim] *= repeats

    if output_size is not None and output_size != output_shape[dim]:
        raise RuntimeError(
            "repeat_interleave: Invalid output_size, expected {} but got {}".format(
                output_shape[dim], output_size
            )
        )

    output = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)

    if repeats == 0:
        return output

    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for only now that the
    # kernel is certain to read them (#12721).
    if inp.is_neg() or inp.is_conj():
        materialised = torch.empty_like(inp)
        materialised.copy_(inp)
        inp = materialised

    inp_stride = list(inp.stride())

    in_view_stride = inp_stride[: dim + 1] + [0] + inp_stride[dim + 1 :]
    out_view_shape = inp_shape[: dim + 1] + [repeats] + inp_shape[dim + 1 :]
    out_view_stride = c_contiguous_stride(out_view_shape)

    in_view = StridedBuffer(inp, out_view_shape, in_view_stride)
    out_view = StridedBuffer(output, out_view_shape, out_view_stride)
    ndim = len(out_view_shape)
    copy_func.instantiate(ndim)(in_view, out0=out_view)
    return output


@triton.jit
def repeat_interleave_tensor_kernel(
    repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr
):
    pid = ext.program_id(0)
    mask = pid < size
    cumsum = tl.load(cumsum_ptr + pid, mask, other=0)
    repeats = tl.load(repeats_ptr + pid, mask, other=0)
    out_offset = cumsum - repeats

    tl.device_assert(repeats >= 0, "repeats can not be negative")

    out_ptr += out_offset
    for start_k in range(0, repeats, BLOCK_SIZE):
        offsets_k = start_k + tl.arange(0, BLOCK_SIZE)
        mask_k = offsets_k < repeats
        tl.store(out_ptr + offsets_k, pid, mask=mask_k)


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS_EVAS REPEAT_INTERLEAVE_TENSOR")

    assert repeats.ndim == 1, "repeat_interleave only accept 1D vector as repeat"
    if repeats.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("repeat_interleave requires Int or Long repeats")
    size = repeats.numel()
    if size > 2147483647:
        raise OverflowError("EVAS repeat_interleave offsets exceed int32")
    device, dtype = repeats.device, repeats.dtype
    # Validate integer scheduling metadata before narrowing. EVAS kernels use
    # I32 addresses; never truncate a negative count or an overflowing span.
    counts_cpu = repeats.detach().cpu()
    if size and int(counts_cpu.min()) < 0:
        raise RuntimeError("repeats can not be negative")
    if size and int(counts_cpu.max()) > 2147483647:
        raise OverflowError("EVAS repeat_interleave count exceeds int32")
    result_size = int(counts_cpu.sum(dtype=torch.int64))
    if result_size > 2147483647:
        raise OverflowError("EVAS repeat_interleave output offsets exceed int32")
    if output_size is not None and output_size != result_size:
        raise RuntimeError(
            f"repeat_interleave: Invalid output_size, expected {result_size} but got {output_size}"
        )
    if result_size == 0:
        return torch.empty((0,), dtype=dtype, device=device)

    repeats = counts_cpu.to(torch.int32).contiguous().to(device)
    cumsum = repeats.cumsum(axis=0, dtype=torch.int32)
    out = torch.empty((result_size,), dtype=torch.int32, device=device)
    with torch_device_fn.device(device):
        repeat_interleave_tensor_kernel[(size,)](
            repeats,
            cumsum,
            out,
            size,
            BLOCK_SIZE=32,
            num_warps=1,
        )
    return out if dtype == torch.int32 else out.to(dtype)


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS_EVAS REPEAT_INTERLEAVE_SELF_TENSOR")
    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for (#12721).
    if inp.is_neg() or inp.is_conj():
        materialised = torch.empty_like(inp)
        materialised.copy_(inp)
        inp = materialised

    if repeats.numel() == 0:
        return inp.clone()

    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )

    if repeats.ndim == 0 or (repeats.ndim == 1 and repeats.size(0) == 1):
        return repeat_interleave_self_int(
            inp, repeats.item(), dim=dim, output_size=output_size
        )
    elif repeats.ndim > 1:
        raise RuntimeError("repeats must be 0-dim or 1-dim tensor")

    inp_shape = list(inp.shape)
    if dim < 0:
        dim = dim + len(inp_shape)

    if repeats.size(0) != inp_shape[dim]:
        raise RuntimeError(
            "repeats must have the same size as input along dim, but got \
                repeats.size(0) = {} and input.size({}) = {}".format(
                repeats.size(0), dim, inp_shape[dim]
            )
        )

    indices = repeat_interleave_tensor(repeats)
    res = torch.index_select(  # allow-torch-compute: dispatched via FlagGems
        inp, dim, indices
    )

    return res
