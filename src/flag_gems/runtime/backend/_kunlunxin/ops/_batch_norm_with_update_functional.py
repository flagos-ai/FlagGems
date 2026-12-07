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

from .batch_norm import batch_norm

logger = logging.getLogger(__name__)


def _batch_norm_with_update_functional(
    input,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    momentum=0.1,
    eps=1e-05,
):
    """Kunlunxin/XPU override of ``aten::_batch_norm_with_update_functional``.

    Semantically this is the training-mode batch-norm forward (batch statistics
    normalise, running statistics are updated and returned as new tensors).
    The generic fused kernel mis-computes the non-affine (weight/bias None)
    path on XPU, so this delegates to the vendor ``batch_norm`` training path
    (which is validated and updates the running statistics for every dtype with
    unbiased variance).  The input running statistics are not mutated: they are
    cloned and the updated clones are returned.

    ``aten`` declares ``running_mean_out``/``running_var_out`` as non-optional
    tensors, so this function always returns tensors: when the caller does not
    provide running statistics, the update starts from the zero-mean /
    unit-variance initialisation used by ``torch.nn.BatchNorm*d``.
    """
    logger.debug("GEMS_KUNLUNXIN _BATCH_NORM_WITH_UPDATE_FUNCTIONAL")

    num_features = input.shape[1]
    if running_mean is None:
        rm = torch.zeros(num_features, dtype=input.dtype, device=input.device)
    else:
        rm = running_mean.clone()
    if running_var is None:
        rv = torch.ones(num_features, dtype=input.dtype, device=input.device)
    else:
        rv = running_var.clone()

    output, save_mean, save_invstd = batch_norm(
        input,
        weight,
        bias,
        rm,
        rv,
        True,  # training
        momentum,
        eps,
        update_running_all_dtypes=True,
        unbiased_running_var=True,
    )

    reserve = torch.empty((0,), dtype=torch.uint8, device=input.device)
    return output, save_mean, save_invstd, reserve, rm, rv


# ``benchmark/test_batch_norm_with_update_functional.py`` binds the generic
# module path directly (``from flag_gems.ops... import ...``), which bypasses
# the registrar; the generic fused kernel does not lower on XPU3
# (``TritonXPUUnrollControl`` / ``arith.addi`` type mismatch).  Point the
# generic module attribute at this override so both dispatch paths measure the
# same runnable kernel.  ``flag_gems/__init__.py`` imports ``flag_gems.ops``
# before the vendor ops are registered, so the submodule is already loaded.
def _patch_generic_module():
    import sys

    try:
        generic_module = sys.modules.get(
            "flag_gems.ops._batch_norm_with_update_functional"
        )
        if generic_module is not None:
            generic_module._batch_norm_with_update_functional = (
                _batch_norm_with_update_functional
            )
    except ImportError:
        pass


_patch_generic_module()
