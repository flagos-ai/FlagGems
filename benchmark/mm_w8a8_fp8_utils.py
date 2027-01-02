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

"""Shared CUDA reference geometry and padding for serial and parallel FP8 MM."""

import torch


def native_fp8_geometry(a, b):
    m, k = a.shape
    n = b.shape[1]
    return (m, n, k), (m, n + (-n % 16), k + (-k % 16))


def record_cuda_scaled_mm_geometry(metric, inputs):
    logical, native = native_fp8_geometry(*inputs[:2])
    if native != logical:
        metric.case_metadata = dict(
            metric.case_metadata or {}, native_padded_mnk=native
        )
    return metric


def prepare_cuda_scaled_mm_inputs(a, b, scale_a, scale_b):
    """Zero-pad the native FP8 GEMM outside timing. The candidate uses the logical shape."""
    (_, n, k), (_, native_n, native_k) = native_fp8_geometry(a, b)
    pad_k, pad_n = native_k - k, native_n - n
    if not (pad_k or pad_n):
        return a, b, scale_a, scale_b
    if pad_k:
        a = torch.nn.functional.pad(a, (0, pad_k))
    b = torch.nn.functional.pad(b.T.contiguous(), (0, pad_k, 0, pad_n)).T
    return a, b, scale_a, scale_b
