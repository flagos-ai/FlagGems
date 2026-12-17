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

import torch
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes


def type_promotion(*args, type_promotion: ELEMENTWISE_TYPE_PROMOTION_KIND):
    computation_dtype, result_dtype = elementwise_dtypes(
        *args,
        type_promotion_kind=type_promotion,
    )
    return computation_dtype, result_dtype


_accumulator_dtype_map = {
    torch.bfloat16: torch.float32,
    torch.float16: torch.float32,
    torch.complex32: torch.complex64,
}


def get_accumulator_dtype(dtype: torch.dtype) -> torch.dtype:
    return _accumulator_dtype_map.get(dtype, dtype)


def convert_scalar_to_dtype(scalar, dtype: torch.dtype):
    """Convert an integral Python scalar the way ATen's TensorIterator does
    for clamp/clip: the scalar is cast to the tensor's dtype *before* the op.

    - Floating-point scalars are returned unchanged: they promote the result
      dtype instead of being cast to ``dtype``.
    - Signed integer dtypes reject scalars outside ``[iinfo.min, iinfo.max]``
      with ATen's "value cannot be converted to type ... without overflow".
    - uint8 accepts scalars in ``[-255, 255]`` and wraps negatives modulo
      2**bits (torch's legacy wrap window); everything else overflows.
    - torch.int64 uses ATen's own conversion, whose negative side differs —
      leave those scalars untouched for the kernel to handle.
    """
    if not isinstance(scalar, int) or torch.is_tensor(scalar):
        return scalar
    if dtype.is_floating_point or dtype == torch.bool:
        return scalar
    if dtype == torch.int64:
        return scalar
    info = torch.iinfo(dtype)
    if dtype == torch.uint8:
        # torch accepts unsigned scalars in [-255, 255] (mod 256), and rejects
        # values outside that range including 0's ambiguous multiples.
        if scalar < -255 or scalar > 255:
            raise RuntimeError(
                "value cannot be converted to type uint8_t without overflow"
            )
        return scalar % 256
    if scalar < info.min or scalar > info.max:
        # Match ATen's message text: it names the C++ scalar type, not the
        # torch dtype repr (e.g. "int8_t", and plain "int" for int32).
        cxx_name = {
            torch.int8: "int8_t",
            torch.uint8: "uint8_t",
            torch.int16: "int16_t",
            torch.int32: "int",
            torch.uint16: "uint16_t",
            torch.uint32: "unsigned int",
        }.get(dtype, str(dtype))
        raise RuntimeError(
            f"value cannot be converted to type {cxx_name} without overflow"
        )
    return scalar
