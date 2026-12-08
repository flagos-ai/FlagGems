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

import sys

import torch


def get_torch_npu():
    """Return the native Torch-NPU extension when the runtime has loaded it."""
    if torch._C._get_privateuse1_backend_name() == "flagos":
        return None
    return sys.modules.get("torch_npu")


def get_raw_stream_no_wait():
    """Return the optional native raw-stream getter."""
    extension = getattr(get_torch_npu(), "_C", None)
    return getattr(extension, "_npu_getCurrentRawStreamNoWait", None)
