"""Decode E8M0 powers of two with integer bits, without floating arithmetic."""

import logging
from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_config = replace(get_codegen_config(), max_tile_size=1024, prefer_1d_tile=True)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")], config=_config)
@triton.jit
def _decode_fp32(raw):
    byte = raw.to(tl.int32)
    bits = byte << 23
    bits = tl.where(byte == 0, 0x00400000, bits)
    # Match PyTorch's CPU E8M0 conversion, including its NaN payload.
    return tl.where(byte == 255, 0x7F800001, bits)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")], config=_config)
@triton.jit
def _decode_bf16(raw):
    byte = raw.to(tl.int32)
    bits = tl.where(byte == 0, 0x0040, byte << 7)
    return tl.where(byte == 255, 0x7FC0, bits).to(tl.int16)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")], config=_config)
@triton.jit
def _decode_fp16(raw):
    byte = raw.to(tl.int32)
    subnormal = 1 << tl.minimum(tl.maximum(byte - 103, 0), 9)
    normal = tl.minimum(tl.maximum(byte - 112, 1), 31) << 10
    bits = tl.where(byte <= 102, 0, tl.where(byte <= 112, subnormal, normal))
    bits = tl.where(byte >= 143, 0x7C00, bits)
    return tl.where(byte == 255, 0x7E00, bits).to(tl.int16)


def copy_e8m0_(dst, src, non_blocking=False):
    logger.debug("GEMS_EVAS COPY_E8M0_")
    shape = torch.broadcast_shapes(dst.shape, src.shape)
    if shape != dst.shape:
        raise RuntimeError(
            f"The broadcast shape {shape} does not match destination shape {tuple(dst.shape)}"
        )
    if torch._debug_has_internal_overlap(dst) == 1:
        raise RuntimeError("unsupported operation: destination elements overlap")
    if dst.numel() == 0:
        return dst
    source = src.view(torch.uint8)
    if source.shape != dst.shape:
        source = source.expand(dst.shape).contiguous()
    kernel, word = {
        torch.float32: (_decode_fp32, torch.int32),
        torch.float16: (_decode_fp16, torch.int16),
        torch.bfloat16: (_decode_bf16, torch.int16),
    }[dst.dtype]
    # The automatic bridge accepts dense zero-offset outputs. Preserve the
    # original destination's layout by copying exact decoded words back using
    # the captured native same-dtype copy kernel.
    output = dst
    if not dst.is_contiguous() or dst.storage_offset():
        output = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
    kernel(source, out0=output.view(word))
    if output is not dst:
        _NATIVE_COPY.call_boxed(_NATIVE_COPY_KEYS, dst, output, non_blocking)
    return dst


# Capture the original kernel before use_gems installs this dtype-specific
# override. Keep native copy semantics for every other dtype/layout/device.
_NATIVE_COPY = torch.library.get_kernel("aten::copy_", "PrivateUse1")
_NATIVE_COPY_KEYS = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)


def _copy_source(src, device):
    # Preserve the public FlagGems host API's existing scalar input support.
    if isinstance(src, (int, float, bool)):
        return torch.tensor(src, device=device)
    if not isinstance(src, torch.Tensor):
        raise TypeError("unsupport src type for copy_: ", type(src))
    return src


def copy_(dst, src, non_blocking=False):
    logger.debug("GEMS_EVAS COPY_")
    src = _copy_source(src, dst.device)
    if (
        dst.device.type == "lpu"
        and src.device == dst.device
        and src.dtype == getattr(torch, "float8_e8m0fnu", None)
        and dst.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and dst.layout == torch.strided
        and src.layout == torch.strided
        and not dst.is_conj()
        and not dst.is_neg()
        and not src.is_neg()
        and not dst._is_zerotensor()
        and not src._is_zerotensor()
        and not torch._C._is_alias_of(dst, src)
        and max(dst.numel(), src.numel()) <= 2**31 - 1
    ):
        return copy_e8m0_(dst, src, non_blocking)
    return _NATIVE_COPY.call_boxed(_NATIVE_COPY_KEYS, dst, src, non_blocking)


_NATIVE_FUNCTIONAL_COPY = torch.library.get_kernel("aten::copy", "PrivateUse1")


def copy(template, src, non_blocking=False):
    logger.debug("GEMS_EVAS COPY")
    src = _copy_source(src, template.device)
    # Native clone_split rejects a one-element vector in DoubleDieMode.
    # Allocate the same strided output without cloning that template.
    if template.device.type == "lpu" and template.shape == (1,):
        out = torch.empty_strided(
            template.size(),
            template.stride(),
            dtype=template.dtype,
            device=template.device,
        )
        return out.copy_(src, non_blocking=non_blocking)
    return _NATIVE_FUNCTIONAL_COPY.call_boxed(
        _NATIVE_COPY_KEYS, template, src, non_blocking
    )
