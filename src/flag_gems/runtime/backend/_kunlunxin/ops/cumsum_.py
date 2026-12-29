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

from .cumsum import cumsum_wrapper

logger = logging.getLogger(__name__)


def cumsum_(inp, dim=1, *, dtype=None):
    """Reuse the validated vendor scan, retaining exact contiguous aliasing."""
    logger.debug("GEMS_KUNLUNXIN CUMSUM_")
    if dtype is not None and dtype != inp.dtype:
        raise RuntimeError(
            "Bad in-place call: input tensor dtype and output tensor dtype should match"
        )
    return cumsum_wrapper(inp, dim, inp.dtype if dtype is None else dtype, out=inp)
