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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn

if runtime.device.vendor_name == "kunlunxin":
    RESOLUTION = {
        torch.bool: 0,
        torch.uint8: 0,
        torch.int8: 0,
        torch.int16: 0,
        torch.int32: 0,
        torch.int64: 0,
        torch.float16: 1e-3,
        torch.float32: 1.3e-6,
        torch.bfloat16: 0.016,
        torch.float64: 1e-7,
        torch.complex32: 1e-3,
        torch.complex64: 1.3e-6,
        torch.complex128: 1e-7,
    }
else:
    RESOLUTION = {
        torch.bool: 0,
        torch.uint8: 0,
        torch.int8: 0,
        torch.int16: 0,
        torch.int32: 0,
        torch.int64: 0,
        torch.float8_e4m3fn: 1e-3,
        torch.float8_e5m2: 1e-3,
        torch.float8_e4m3fnuz: 1e-3,
        torch.float8_e5m2fnuz: 1e-3,
        torch.float16: 1e-3,
        torch.float32: 1.3e-6,
        torch.bfloat16: 0.016,
        torch.float64: 1e-7,
        torch.complex32: 1e-3,
        torch.complex64: 1.3e-6,
        torch.complex128: 1e-7,
    }


def _maybe_move_to_cpu(res, ref):
    if not isinstance(res, torch.Tensor) or not isinstance(ref, torch.Tensor):
        return res, ref
    if res.device.type == "cpu" or ref.device.type == "cpu":
        return res, ref
    # The XPU xdnn eq wrapper does not support complex inputs, so compare
    # complex results on CPU where torch.testing works.
    if runtime.device.vendor_name == "kunlunxin" and (
        res.is_complex() or ref.is_complex()
    ):
        return res.cpu(), ref.cpu()

    required = res.numel() * res.element_size()

    free_mem = None
    try:
        free_mem, _ = torch_device_fn.mem_get_info(res.device)
    except RuntimeError:
        pass

    # torch.isclose allocates an auxiliary tensor roughly the size of the inputs,
    # so ensure we have enough headroom; otherwise compare on CPU.
    HUGE_TENSOR_BYTES = 1 << 30  # 1 GiB
    if (free_mem is not None and required >= free_mem) or (
        required >= HUGE_TENSOR_BYTES
    ):
        return res.cpu(), ref.cpu()
    return res, ref


def assert_close(
    res, ref, dtype, equal_nan=False, reduce_dim=1, atol=1e-4, *, rtol=None
):
    if dtype is None:
        dtype = torch.float32
    assert res.dtype == dtype
    ref = ref.to(dtype)
    res, ref = _maybe_move_to_cpu(res, ref)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # torch.testing.assert_close only supports bitwise tolerance for fp8;
        # upcast both sides to fp32 for the comparison.
        res = res.to(torch.float32)
        ref = ref.to(torch.float32)
    if rtol is None:
        rtol = RESOLUTION[dtype]
    if (
        dtype.is_complex
        and runtime.device.vendor_name == "ascend"
        and isinstance(res, torch.Tensor)
        and isinstance(ref, torch.Tensor)
    ):
        # Ascend's aclnnIsClose rejects complex inputs (error 161002), so
        # compare the real and imaginary components separately through the
        # real isclose path. view_as_real is a metadata view, so no compute
        # kernel is involved and the tensors stay on their device. Other
        # vendors keep the direct complex comparison.
        torch.testing.assert_close(
            torch.view_as_real(res),
            torch.view_as_real(ref),
            atol=atol * reduce_dim,
            rtol=rtol,
            equal_nan=equal_nan,
        )
        return
    torch.testing.assert_close(
        res, ref, atol=atol * reduce_dim, rtol=rtol, equal_nan=equal_nan
    )


def assert_equal(res, ref, equal_nan=False):
    res, ref = _maybe_move_to_cpu(res, ref)
    if (
        isinstance(res, torch.Tensor)
        and isinstance(ref, torch.Tensor)
        and res.dtype == ref.dtype
        and res.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    ):
        # Some backends (e.g. MUSA muDNN) do not implement an fp8 EQ kernel;
        # fp8 values are exactly representable in fp32, so upcast both sides
        # for the equality comparison (same as assert_close above).
        res = res.to(torch.float32)
        ref = ref.to(torch.float32)
    torch.testing.assert_close(res, ref, atol=0, rtol=0, equal_nan=equal_nan)
