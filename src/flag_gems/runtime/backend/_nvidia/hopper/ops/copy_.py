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

from flag_gems.ops.copy import copy_ as _generic_copy_

from .._layout import _eligible

logger = logging.getLogger(__name__)


@triton.jit
def _copy_bool_planes(Src, Dst, Size, BLOCK: tl.constexpr, PLANES: tl.constexpr):
    # Form adjacent head planes from one load. Both signed zeros
    # map to False, subnormals and NaNs to True even with FTZ enabled.
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1) * PLANES
    src = tl.load(Src + ix, ix < Size, 0.0)
    flag = (src.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) != 0
    for plane in tl.static_range(PLANES):
        tl.store(Dst + (head + plane) * Size + ix, flag, ix < Size)


def try_plane_copy_(dst, src):
    """Explicit blocking copy. Return None without writing on unsupported layouts."""
    if not (
        _eligible(dst, src)
        and dst.dtype == torch.bool
        and src.dtype == torch.float32
        and src.ndim == 4
        and src.shape == dst.shape
        and src.size(0) == 1
        and dst.is_contiguous()
        and src.stride()[1:] == (0, src.size(3), 1)
        and 0 < src.size(1) <= 4 * 65535
        and (
            src.size(1) % 4 == 0
            or (
                triton.__version__ == "3.6.0"
                and 10 <= src.size(1) <= 2 * 65535
                and src.size(1) % 2 == 0
                and dst.numel() >= 40 * 1024**2
            )
        )
        and 8 * 1024**2 <= dst.numel() < 2**31 - 256
        and not dst.is_inference()
        and not torch.is_inference_mode_enabled()  # allow-torch-compute: TLS query
    ):
        return None
    # The source is a single head plane repeated with stride zero.
    if (
        dst.data_ptr() < src.data_ptr() + 4 * src.size(2) * src.size(3)
        and src.data_ptr() < dst.data_ptr() + dst.numel()
    ):
        return None
    # ATen's ADInplaceOrView wrapper owns the version bump on redispatch.
    # A direct flag_gems.copy_ call has no such wrapper.
    excluded = getattr(torch._C, "_dispatch_tls_is_dispatch_key_excluded", None)
    if excluded is None:
        return None
    redispatched = excluded(torch._C.DispatchKey.ADInplaceOrView)
    size = src.size(2) * src.size(3)
    planes = 4 if src.size(1) % 4 == 0 else 2
    _copy_bool_planes[(triton.cdiv(size, 256), src.size(1) // planes)](
        src, dst, size, 256, planes, num_warps=4
    )
    if not redispatched:
        torch.autograd.graph.increment_version(dst)  # allow-torch-compute: version only
    return dst


def copy_(dst, src, non_blocking=False):
    logger.debug("GEMS_NVIDIA_HOPPER COPY_")
    if (
        not non_blocking
        and dst.dtype == torch.bool
        and dst.ndim == 4
        and isinstance(src, torch.Tensor)
    ):
        result = try_plane_copy_(dst, src)
        if result is not None:
            return result
    return _generic_copy_(dst, src, non_blocking)
