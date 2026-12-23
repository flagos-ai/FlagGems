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

from flag_gems.runtime.backend.backend_utils import VendorDescriptor


def get_triton_extra_name():
    try:
        import triton
        from packaging import version

        if version.parse(triton.__version__) >= version.parse("3.6.0"):
            return "corex"
        return "cuda"
    except Exception:
        return "cuda"


def get_dispatch_key():
    try:
        import torch

        key = torch._C._dispatch_key_for_device("cuda")
        return "PrivateUse1" if key == "PrivateUse1" else "CUDA"
    except Exception:
        return "CUDA"


vendor_info = VendorDescriptor(
    vendor_name="iluvatar",
    device_name="cuda",
    device_query_cmd="ixsmi",
    dispatch_key=get_dispatch_key(),
    triton_extra_name=get_triton_extra_name(),
    fp64_enabled=False,
    tle_enabled=True,
)

# Keep these eager-path ops on native ATen to avoid compiling Triton variants
# for the changing shapes of attention and sampler metadata.
CUSTOMIZED_UNUSED_OPS = (
    "add",
    "sub",
    "index",
    "copy_",
    "to_copy",
    "eq",
    "eq_scalar",
    "floor_divide",
    "remainder",
    "where_self",
    "cumsum",
    "full",
    "full_like",
    "fill_scalar_",
    "zeros",
    "zeros_like",
    "zero_",
)

__all__ = ["*"]
