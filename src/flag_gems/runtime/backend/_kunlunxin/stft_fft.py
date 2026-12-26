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

"""Triton FFT engine for the STFT path on Kunlunxin XPUs.

Kunlunxin has no vendor FFT library entry in ``flag_gems.utils.fft_intf``, so
every STFT call raised ``NotImplementedError``.  This module supplies the two
unnormalized transforms STFT needs as direct-DFT Triton kernels shaped for this
backend: one program per ``(row, bin)``, flat 1-D register accumulators reduced
once after the j-loop (the only reduction shape that legalizes on XPU), and
clamped unmasked loads with the validity predicate applied arithmetically.

* ``_dft_real_kernel``: real float32 frames -> nonredundant complex64 half
  spectrum (forward only).
* ``_dft_complex_kernel``: complex64 frames -> full complex64 spectrum, used
  for the complex forward transform (``SIGN=-1``) and the unnormalized inverse
  transform of the STFT backward pass (``SIGN=+1``).
"""

import logging
import sys

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["N"])
def _dft_real_kernel(x_ptr, out_ptr, N, K, BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // K
    k = pid % K
    acc_re = tl.zeros((BLOCK_J,), dtype=tl.float32)
    acc_im = tl.zeros((BLOCK_J,), dtype=tl.float32)
    step = -6.283185307179586 / N.to(tl.float32)
    for j0 in range(0, N, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jm = j < N
        js = tl.minimum(j, N - 1)
        xj = tl.load(x_ptr + row * N + js) * jm.to(tl.float32)
        m = (js * k) % N
        ang = m.to(tl.float32) * step
        acc_re += xj * tl.cos(ang)
        acc_im += xj * tl.sin(ang)
    re = tl.sum(acc_re, axis=0)
    im = tl.sum(acc_im, axis=0)
    # DC and Nyquist bins of a real spectrum are purely real.
    im = tl.where((k == 0) | (2 * k == N), im * 0.0, im)
    o = (row * K + k) * 2
    tl.store(out_ptr + o, re)
    tl.store(out_ptr + o + 1, im)


@triton.jit(do_not_specialize=["N"])
def _dft_complex_kernel(
    x_ptr, out_ptr, N, K, SIGN: tl.constexpr, BLOCK_J: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid // K
    k = pid % K
    acc_re = tl.zeros((BLOCK_J,), dtype=tl.float32)
    acc_im = tl.zeros((BLOCK_J,), dtype=tl.float32)
    step = SIGN * (6.283185307179586 / N.to(tl.float32))
    for j0 in range(0, N, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jm = j < N
        js = tl.minimum(j, N - 1)
        idx = (row * N + js) * 2
        xr = tl.load(x_ptr + idx) * jm.to(tl.float32)
        xi = tl.load(x_ptr + idx + 1) * jm.to(tl.float32)
        m = (js * k) % N
        ang = m.to(tl.float32) * step
        c = tl.cos(ang)
        s = tl.sin(ang)
        acc_re += xr * c - xi * s
        acc_im += xr * s + xi * c
    re = tl.sum(acc_re, axis=0)
    im = tl.sum(acc_im, axis=0)
    o = (row * K + k) * 2
    tl.store(out_ptr + o, re)
    tl.store(out_ptr + o + 1, im)


def fft_frames(frames, *, inverse=False):
    """Transform contiguous ``[batch, n_fft]`` frames without normalization.

    Real input returns the nonredundant half spectrum; complex input returns
    all frequencies.  Inverse transforms require complex input.
    """
    if frames.ndim != 2 or not frames.is_contiguous():
        raise ValueError("STFT FFT requires contiguous [batch, n_fft] frames")
    if frames.is_conj() or frames.is_neg():
        raise ValueError(
            "STFT FFT frames must not have unresolved conjugate/negative bits"
        )
    if inverse and not frames.is_complex():
        raise ValueError("STFT inverse FFT requires complex frames")
    if frames.dtype not in (torch.float32, torch.complex64):
        raise NotImplementedError(
            f"STFT FFT does not support {frames.dtype} on kunlunxin"
        )
    batch, n = frames.shape
    if batch < 1 or n < 1:
        raise ValueError("STFT FFT requires nonempty frames")

    is_complex = frames.is_complex()
    k = n if is_complex else n // 2 + 1
    out = torch.empty((batch, k), dtype=torch.complex64, device=frames.device)
    out_f = torch.view_as_real(out)
    block_j = max(16, min(128, triton.next_power_of_2(n)))
    grid = (batch * k,)
    with torch_device_fn.device(frames.device):
        if is_complex:
            x_f = torch.view_as_real(frames)
            _dft_complex_kernel[grid](
                x_f,
                out_f,
                n,
                k,
                SIGN=1 if inverse else -1,
                BLOCK_J=block_j,
                num_warps=1,
            )
        else:
            _dft_real_kernel[grid](frames, out_f, n, k, BLOCK_J=block_j, num_warps=1)
    return out


def install():
    """Route the STFT FFT engine to this module on kunlunxin."""
    from flag_gems.utils import fft_intf

    if getattr(fft_intf.fft_frames, "_kunlunxin_fft", False):
        return
    fft_frames._kunlunxin_fft = True
    fft_intf.fft_frames = fft_frames
    for module_name in ("flag_gems.ops.stft", "flag_gems.ops.istft"):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "fft_frames"):
            module.fft_frames = fft_frames
