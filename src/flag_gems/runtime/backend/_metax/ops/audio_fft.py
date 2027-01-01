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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.fft_irfftn import fft_irfftn as _generic_irfftn
from flag_gems.ops.fft_rfft import fft_rfft as _generic_rfft
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _cos16(phase):
    # cos(2*pi*k/16) has only three nontrivial positive values. Fold
    # quadrants instead of loading a table or evaluating transcendentals.
    q = phase & 7
    r = tl.minimum(q, 8 - q)
    mag = tl.where(
        r == 0,
        1.0,
        tl.where(
            r == 1,
            0.9238795325,
            tl.where(r == 2, 0.7071067812, tl.where(r == 3, 0.3826834324, 0.0)),
        ),
    )
    return tl.where(((phase + 4) & 8) != 0, -mag, mag)


@libentry()
@triton.jit
def _rfft16(
    x, y, frames, batch_stride, frame_stride, sample_stride, scale, BLOCK: tl.constexpr
):
    # One program computes a tile of adjacent (frame, frequency) pairs.
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1).to(tl.int64)
    n = tl.arange(0, 16)
    valid = p < 9 * frames
    base = batch * batch_stride + (p // 9) * frame_stride
    values = tl.load(
        x + base[:, None] + n[None, :] * sample_stride, mask=valid[:, None], other=0.0
    )
    phase = (p % 9)[:, None].to(tl.int32) * n[None, :]
    real = tl.sum(values * _cos16(phase), axis=1)
    imag = -tl.sum(values * _cos16(phase + 12), axis=1)
    pos = 2 * (batch * frames * 9 + p)
    tl.store(y + pos, real * scale, mask=valid)
    tl.store(y + pos + 1, imag * scale, mask=valid)


def fft_rfft(self, n=None, dim=-1, norm=None):
    """Compute one-sided spectra directly from strided 16-sample frames."""
    logger.debug("GEMS_METAX FFT_RFFT")
    if not (
        isinstance(self, torch.Tensor)
        # The generic RFFT has lower launch overhead for small frame batches.
        and self.ndim == 3
        and self.shape[1] >= 8192
        and self.is_cuda
        and self.dtype == torch.float32
        and self.shape[-1] == 16
        and self.shape[0] <= 65535
        and 0 < self.numel() < 2**31
        and not self.is_neg()
        and dim in (-1, 2)
        and n in (None, 16)
        and norm in (None, "backward", "forward", "ortho")
    ):
        return _generic_rfft(self, n=n, dim=dim, norm=norm)
    logger.debug("GEMS_METAX FFT_RFFT 16-point batch")
    batch, frames, _ = self.shape
    out = torch.empty((batch, frames, 9), device=self.device, dtype=torch.complex64)
    scale = {"ortho": 0.25, "forward": 0.0625}.get(norm, 1.0)
    with torch_device_fn.device(self.device):
        _rfft16[(triton.cdiv(frames * 9, 64), batch)](
            self, torch.view_as_real(out), frames, *self.stride(), scale, BLOCK=64
        )
    return out


@libentry()
@triton.jit
def _irfft16(
    x, y, frames, batch_stride, frame_stride, bin_stride, scale, BLOCK: tl.constexpr
):
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1).to(tl.int64)
    k = tl.arange(0, 16)
    valid = p < 16 * frames
    base = batch * batch_stride + (p // 16) * frame_stride
    offsets = base[:, None] + k[None, :] * bin_stride
    # DC and Nyquist are real. Other bins contribute both conjugates.
    paired = (k > 0) & (k < 8)
    real = tl.load(x + offsets, mask=valid[:, None] & (k[None, :] <= 8), other=0.0)
    imag = tl.load(x + offsets + 1, mask=valid[:, None] & paired[None, :], other=0.0)
    phase = (p % 16)[:, None].to(tl.int32) * k[None, :]
    terms = real * _cos16(phase) - imag * _cos16(phase + 12)
    values = tl.sum(terms * tl.where(paired, 2.0, 1.0)[None, :], axis=1)
    tl.store(y + batch * frames * 16 + p, values * scale, mask=valid)


def fft_irfftn(input: torch.Tensor, s=None, dim=None, norm="backward"):
    """Read one-sided spectra directly for 16-point inverse transforms."""
    logger.debug("GEMS_METAX FFT_IRFFTN")
    if not (
        input.is_cuda
        and input.dtype == torch.complex64
        and input.ndim == 3
        and input.shape[-1] == 9
        and input.shape[0] <= 65535
        and 0 < input.numel() < 2**30
        and not input.is_conj()
        and not input.is_neg()
        and s in (None, (16,), [16])
        and (dim in (-1, 2, (-1,), (2,), [-1], [2]) or (dim is None and s is not None))
        and norm in ("backward", "forward", "ortho")
    ):
        return _generic_irfftn(input, s=s, dim=dim, norm=norm)
    batch, frames, _ = input.shape
    out = torch.empty((batch, frames, 16), device=input.device, dtype=torch.float32)
    scale = {"ortho": 0.25, "backward": 0.0625}.get(norm, 1.0)
    raw = torch.view_as_real(input)
    with torch_device_fn.device(input.device):
        _irfft16[(triton.cdiv(frames * 16, 64), batch)](
            raw, out, frames, *raw.stride()[:-1], scale, BLOCK=64
        )
    return out
