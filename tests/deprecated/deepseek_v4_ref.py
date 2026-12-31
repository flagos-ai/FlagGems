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

"""Optional vLLM references used by the DeepSeek V4 tests and benchmarks."""

from importlib import import_module


def get_vllm_reference(name):
    # vLLM split the original attention module into model-specific and common ops.
    current = (
        "vllm.models.common.ops.fused_qk_rmsnorm"
        if name == "fused_q_kv_rmsnorm"
        else "vllm.models.deepseek_v4.common.ops.cache_utils"
    )
    for path in ("vllm.v1.attention.ops.deepseek_v4_ops", current):
        try:
            op = getattr(import_module(path), name)
        except (ImportError, AttributeError, OSError, RuntimeError):
            continue
        if callable(op):
            return op
    return None
