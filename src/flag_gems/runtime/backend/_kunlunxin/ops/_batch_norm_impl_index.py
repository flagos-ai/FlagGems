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

from flag_gems.runtime import torch_device_fn

from .batch_norm import batch_norm

logger = logging.getLogger(__name__)


def _stage_running_stat(stat):
    """Return a unit-stride tensor holding ``stat``'s values.

    The vendor training and inference kernels index running_mean/running_var
    with unit-stride pointer arithmetic (``ptr + c``), which is wrong for a
    strided view such as ``buffer[::2]``: reads would pick the wrong slots and
    updates would clobber unrelated storage. Only non-contiguous stats pay for
    a copy.
    """
    if stat is None or stat.is_contiguous():
        return stat
    return stat.contiguous()


def _write_back_running_stat(stat, staged):
    """Copy a staged running-stat update back into the caller's view."""
    if stat is None or staged is stat:
        return
    with torch_device_fn.device(stat.device):
        stat.copy_(staged)


def batch_norm_impl_index(
    input,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    training=False,
    momentum=0.1,
    eps=1e-05,
    cudnn_enabled=True,
):
    """Kunlunx/XPU override of ``aten::_batch_norm_impl_index``.

    The generic ``batch_norm_forward_kernel`` (2D [BLOCK_M, BLOCK_N] tile, grid =
    feat_dim) does not lower on the XPU compiler for most shapes (pass failures
    in ``TritonXPULegalize`` / uni_sram OOM), which made ``F.batch_norm`` /
    ``torch.batch_norm`` fail at runtime. This override delegates to the vendor
    ``batch_norm`` wrapper: inference (training=False) is a single per-(n, c)
    slice kernel launch (contiguous block DMA), training keeps the vendor 3-stage
    stats/combine/normalize path. Return tuple matches the generic contract:
    (output, save_mean, save_var, reserve, impl_index).
    """
    logger.debug("GEMS_KUNLUNXIN _BATCH_NORM_IMPL_INDEX")
    staged_running_mean = _stage_running_stat(running_mean)
    staged_running_var = _stage_running_stat(running_var)
    output, save_mean, save_var = batch_norm(
        input,
        weight,
        bias,
        staged_running_mean,
        staged_running_var,
        training,
        momentum,
        eps,
        update_running_all_dtypes=True,
        unbiased_running_var=True,
    )
    if training:
        _write_back_running_stat(running_mean, staged_running_mean)
        _write_back_running_stat(running_var, staged_running_var)
    reserve = torch.empty((0,), dtype=torch.uint8, device=input.device)
    return output, save_mean, save_var, reserve, 0


def _install():
    """Route the ``flag_gems.ops`` entry points to this backend.

    ``SpecOpRegistrar`` republishes the public alias, but direct imports from
    the generic submodule (e.g. ``flag_gems.ops._batch_norm_impl_index``) are
    not rewritten. Patch the generic submodule and both package aliases at
    import time.
    """
    import sys

    submodule = sys.modules.get("flag_gems.ops._batch_norm_impl_index")
    if submodule is not None:
        submodule.batch_norm_impl_index = batch_norm_impl_index
    package = sys.modules.get("flag_gems.ops")
    if package is not None:
        package._batch_norm_impl_index = batch_norm_impl_index
        package.batch_norm_impl_index = batch_norm_impl_index


_install()
