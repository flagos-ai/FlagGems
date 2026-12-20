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

from flag_gems.ops.transpose_copy import _normalize_dim

logger = logging.getLogger(__name__)


def transpose(input, dim0, dim1):
    """Return a strided view with two dimensions exchanged."""
    logger.debug("GEMS TRANSPOSE")
    ndim = input.ndim
    dim0 = _normalize_dim(dim0, ndim)
    dim1 = _normalize_dim(dim1, ndim)
    shape = list(input.shape)
    stride = list(input.stride())
    if ndim:
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        stride[dim0], stride[dim1] = stride[dim1], stride[dim0]
    return input.as_strided(shape, stride, input.storage_offset())
