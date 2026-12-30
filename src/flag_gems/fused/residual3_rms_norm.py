# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Caller-owned three-input residual RMSNorm, prefill only."""

import logging

import torch

logger = logging.getLogger(__name__)


def residual3_rms_norm(a, b, c, w, p, y, epsilon=1.0e-6):
    """Write p = a + (b + c) and y = RMSNorm(p_fp32) * w.

    No aliasing. Inputs and outputs are contiguous BF16 on this C550.
    The two outputs are caller-owned. Return the asynchronous launch handle.
    Graph capture and autograd are outside this contract.
    """
    from flag_gems import vendor_name

    logger.debug("GEMS RESIDUAL3_RMS_NORM")
    args = (a, b, c, w, p, y)
    if not all(isinstance(t, torch.Tensor) for t in args):
        raise TypeError("Expected six tensors")
    if type(epsilon) is not float or epsilon != 1.0e-6:
        raise ValueError("Expected epsilon=1e-6")
    if a.ndim != 2 or a.shape[1] != 4096 or not 8192 <= a.shape[0] <= 16384:
        raise ValueError("Expected [8192..16384, 4096]")
    if not a.is_cuda or vendor_name != "metax":
        raise NotImplementedError("MetaX C550 only")
    if not torch.cuda.current_device() == a.device.index:
        raise ValueError("Inputs must use the active device")
    if "c550" not in torch.cuda.get_device_name(a.device).lower():
        raise NotImplementedError("MetaX C550 only")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prefill-only operation cannot be captured")
    spans = []
    for i, t in enumerate(args):
        shape = (4096,) if i == 3 else a.shape
        if t.shape != shape or t.device != a.device or t.dtype != torch.bfloat16:
            raise ValueError("Invalid shape, device or dtype")
        if t.requires_grad or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("Expected aligned contiguous inference tensors")
        spans.append((t.data_ptr(), t.data_ptr() + 2 * t.numel()))
    spans.sort()
    if any(x[1] > z[0] for x, z in zip(spans, spans[1:])):
        raise ValueError("Residual RMSNorm buffers must not overlap")
    from flag_gems.runtime.backend._metax.ops.residual3_rms_norm import retained

    return retained[(a.shape[0],)](a, b, c, w, p, y, num_warps=8, num_stages=1)
