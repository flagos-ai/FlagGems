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

import os as _os

from .cudnn_batch_norm import cudnn_batch_norm, cudnn_batch_norm_out
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward
from .embedding_bag_backward import _embedding_bag_backward
from .layernorm import layer_norm, native_layer_norm

__all__ = [
    "_embedding_bag_backward",
    "cudnn_batch_norm",
    "cudnn_batch_norm_backward",
    "cudnn_batch_norm_out",
    "layer_norm",
    "native_layer_norm",
]


if _os.environ.get("FLAG_GEMS_ENABLE_PLATFORM_TOPK") == "1":
    from .platform_topk import topk as topk  # noqa: F401

    __all__.append("topk")
