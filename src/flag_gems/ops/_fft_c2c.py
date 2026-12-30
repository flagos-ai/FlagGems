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

"""Complex-to-complex FFT (``aten::_fft_c2c``).

``aten::_fft_c2c(self, dim, normalization, forward)`` is the shared backend of
``torch.fft.fft``/``ifft``/``fftn``/``ifftn`` on complex input and, through the
``derivatives.yaml`` formula ``self: _fft_c2c_symint(grad, dim, normalization,
!forward)``, also of their autograd backward. Registering the forward operator
therefore covers both directions.

The last-dimension transform reuses the direct-DFT kernels already shipped for
``_fft_r2c``/``_fft_c2r`` (``_c2c_fft_lastdim_kernel`` and
``_c2c_ifft_lastdim_kernel``); this module only adds the wrapper that maps
ATen's normalization codes to the kernel-side scaling and walks the
transformed dimensions with ``_apply_along_dim``.
"""

import logging
import math

import torch

from flag_gems.ops._fft_c2r import _run_c2c_ifft_lastdim
from flag_gems.ops._fft_r2c import _apply_along_dim, _run_c2c_fft_lastdim

logger = logging.getLogger(__name__)

# Scale for one transformed dimension of length n, ATen code convention
# (verified against torch 2.6 CUDA: both sides use the same code->scale map):
#   0 -> 1, 1 -> 1/sqrt(n) (ortho), 2 -> 1/n (by_n)
# The codes follow ATen's round-trip norm naming: forward code 0 is the
# unscaled fft (= torch.fft.fft(norm='backward')), while inverse code 0 is the
# unscaled ifft (= torch.fft.ifft(norm='forward')); inverse code 2 is the
# 1/n-scaled ifft (= torch.fft.ifft(norm='backward')). Both maps are equal
# because the per-side semantic (scale applied before vs after the transform)
# flips with `forward`.
_FORWARD_SCALES = {
    0: lambda n: 1.0,
    1: lambda n: 1.0 / math.sqrt(n),
    2: lambda n: 1.0 / n,
}
_INVERSE_SCALES = {
    0: lambda n: 1.0,
    1: lambda n: 1.0 / math.sqrt(n),
    2: lambda n: 1.0 / n,
}


def _run_c2c_scaled_lastdim(x: torch.Tensor, scale: float, forward: bool):
    out = _run_c2c_fft_lastdim(x) if forward else _run_c2c_ifft_lastdim(x)
    if scale != 1.0:
        out = out * scale
    return out


def _fft_c2c(
    self: torch.Tensor,
    dim: list[int],
    normalization: int,
    forward: bool,
) -> torch.Tensor:
    logger.debug("GEMS _FFT_C2C")
    if not self.is_complex():
        raise RuntimeError("_fft_c2c expects a complex input tensor")

    # Conjugate/negative bits are lazy view flags; the interleaved Re/Im view
    # the kernels consume needs the logical values materialized.
    if self.is_conj():
        self = self.resolve_conj()
    if self.is_neg():
        self = self.resolve_neg()

    dims = [int(d) % self.ndim for d in dim]
    if len(dims) == 0:
        return self.clone()

    norm = int(normalization)
    scales = _FORWARD_SCALES if forward else _INVERSE_SCALES
    if norm not in scales:
        raise RuntimeError(f"Invalid normalization code: {normalization}")

    out = self
    for d in dims:
        n = out.shape[d]
        scale = scales[norm](n) if n > 0 else 1.0
        out = _apply_along_dim(
            out, d, lambda t, s=scale, f=forward: _run_c2c_scaled_lastdim(t, s, f)
        )
    return out
