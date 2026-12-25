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
import math

import torch

from flag_gems.ops.var_mean import VarMeanFunction
from flag_gems.utils import dim_compress
from flag_gems.utils.reduction_helpers import fill_scalar_, normalize_dims
from flag_gems.utils.variance import check_variance_dtype

from .std import _launch_std_flat, _std_dim_dispatch

logger = logging.getLogger(__name__)


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN VAR_MEAN")
    correction = 1.0 if correction is None else correction
    if torch.is_grad_enabled() and x.requires_grad:
        # Reuse the normal precision-preserving backward bridge. Native
        # autograd differentiates using its rounded mean, which loses the
        # centered residual for large common offsets.
        return VarMeanFunction.apply(x, dim, correction, keepdim, _var_mean_forward)
    return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)


# The shared registrar should retain the Autograd fallthrough for this
# provider, which attaches its own backward node.
var_mean.attaches_autograd = True


def _var_mean_forward(x, dim, *, correction, keepdim):
    check_variance_dtype(x.dtype, "var_mean")
    dims = normalize_dims(x, dim)
    correction = 1.0 if correction is None else float(correction)
    N = math.prod(x.shape[d] for d in dims)
    shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    var = torch.empty(final_shape, dtype=x.dtype, device=x.device)
    mean = torch.empty_like(var)
    if var.numel() == 0:
        return var, mean
    if N == 0:
        return fill_scalar_(var, float("nan")), fill_scalar_(mean, float("nan"))

    # The Kunlun std implementation already computes centered moments with
    # wide partials, disjoint in-bounds tiles and a stable weighted merge.
    # Store the variance and mean from those same moments, without a sqrt
    # and another rounding, rather than narrowing the partials to input dtype.
    if len(dims) == x.ndim:
        _launch_std_flat(x.contiguous(), var, N, correction, mean=mean)
    else:
        rows = dim_compress(x, dims)
        _std_dim_dispatch(var, rows, var.numel(), N, correction, mean=mean)
    return var, mean
