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

from .var import _var_impl, var

logger = logging.getLogger(__name__)


def var_dim(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_ASCEND VAR_DIM")
    return _var_impl(x, dim=dim, correction=correction, keepdim=keepdim)


__all__ = ["var", "var_dim"]
