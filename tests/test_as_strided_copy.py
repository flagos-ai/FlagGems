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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

_BASE_DTYPES = (
    utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + [torch.int8, torch.uint8, torch.bool]
)
AS_STRIDED_COPY_DTYPES = list(dict.fromkeys(_BASE_DTYPES))
FLOAT8_DTYPES = [
    getattr(torch, dtype_name)
    for dtype_name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu")
    if hasattr(torch, dtype_name)
]

if cfg.QUICK_MODE:
    AS_STRIDED_COPY_CASES = [
        ((4, 6), (2, 3), (6, 1), 0),
        ((6,), (), (), 2),
    ]
else:
    AS_STRIDED_COPY_CASES = [
        ((4, 6), (2, 3), (6, 1), 0),
        ((4, 6), (2, 3), (1, 6), 0),
        ((4, 6), (2, 2), (2, 3), 1),
        ((4, 6), (2, 2), (0, 1), 0),
        ((6,), (), (), 2),
        ((4, 6), (0, 3), (6, 1), 999),
    ]


def _make_input(shape, dtype, device):
    numel = max(1, int(torch.tensor(shape).prod().item()))
    if dtype == torch.bool:
        values = torch.arange(numel, device="cpu") % 2 == 0
    elif dtype.is_floating_point:
        values = torch.arange(numel, dtype=torch.float32, device="cpu") - numel // 2
        values = values.to(dtype)
    else:
        values = torch.arange(numel, dtype=torch.int64, device="cpu").to(dtype)
    return values.reshape(shape).to(device)


@pytest.mark.as_strided_copy
@pytest.mark.parametrize(
    "input_shape, size, stride, storage_offset", AS_STRIDED_COPY_CASES
)
@pytest.mark.parametrize("dtype", AS_STRIDED_COPY_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy(input_shape, size, stride, storage_offset, dtype):
    inp = _make_input(input_shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.as_strided_copy(ref_inp, size, stride, storage_offset)

    res_out = flag_gems.as_strided_copy(inp, size, stride, storage_offset)

    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.as_strided_copy
@pytest.mark.parametrize("dtype", AS_STRIDED_COPY_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy_default_storage_offset(dtype):
    base = _make_input((16,), dtype, flag_gems.device)
    inp = base[2:]
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.as_strided_copy(ref_inp, (4,), (2,))

    res_out = flag_gems.as_strided_copy(inp, (4,), (2,))

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.as_strided_copy_out
@pytest.mark.parametrize("dtype", AS_STRIDED_COPY_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy_out_noncontiguous(dtype):
    inp = _make_input((4, 6), dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)
    out_stride = (1, 2)
    ref_out_buf = torch.empty_strided(
        (2, 3), out_stride, dtype=dtype, device=ref_inp.device
    )
    res_out_buf = torch.empty_strided(
        (2, 3), out_stride, dtype=dtype, device=flag_gems.device
    )
    ref_out = torch.ops.aten.as_strided_copy(
        ref_inp, (2, 3), (1, 6), 0, out=ref_out_buf
    )

    res_out = flag_gems.as_strided_copy_out(inp, (2, 3), (1, 6), 0, out=res_out_buf)

    assert res_out.data_ptr() == res_out_buf.data_ptr()
    assert res_out.stride() == out_stride
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.as_strided_copy_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy_out_resizes():
    dtype = torch.float32
    inp = _make_input((4, 6), dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out_buf = torch.empty((0,), dtype=dtype, device=ref_inp.device)
    res_out_buf = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    ref_out = torch.ops.aten.as_strided_copy(
        ref_inp, (2, 3), (1, 6), 0, out=ref_out_buf
    )

    res_out = flag_gems.as_strided_copy_out(inp, (2, 3), (1, 6), 0, out=res_out_buf)

    assert tuple(res_out.shape) == (2, 3)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.as_strided_copy_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy_out_aliases_input():
    dtype = torch.float32
    inp = _make_input((8,), dtype, flag_gems.device)
    ref_base = utils.to_reference(inp.clone())
    ref_out_buf = ref_base[1:5]
    res_out_buf = inp[1:5]
    torch.ops.aten.as_strided_copy(ref_base, (4,), (1,), 0, out=ref_out_buf)

    flag_gems.as_strided_copy_out(inp, (4,), (1,), 0, out=res_out_buf)

    utils.gems_assert_equal(inp, ref_base)


@pytest.mark.as_strided_copy_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_as_strided_copy_out_dtype_mismatch_raises():
    inp = _make_input((8,), torch.int64, flag_gems.device)
    out = torch.empty((4,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="Expected out tensor to have dtype"):
        flag_gems.as_strided_copy_out(inp, (4,), (1,), 0, out=out)


@pytest.mark.as_strided_copy
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not FLOAT8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("dtype", FLOAT8_DTYPES)
def test_accuracy_as_strided_copy_float8_byte_path(dtype):
    inp = torch.arange(24, dtype=torch.uint8, device=flag_gems.device).reshape(4, 6)
    inp = inp.view(dtype)
    if flag_gems.vendor_name == "kunlunxin":
        # KLX native as_strided_copy rejects float8 ([NOT IMPLEMENTED]), so
        # compute the reference from the identical byte view.  This is a pure
        # element copy, so the byte reference preserves shape/stride/offset
        # semantics; all candidate calls and assertions below are unchanged.
        ref_inp = utils.to_reference(inp.view(torch.uint8))
        ref_out = torch.ops.aten.as_strided_copy(ref_inp, (2, 3), (1, 6), 0)
    else:
        ref_inp = utils.to_reference(inp)
        ref_out = torch.ops.aten.as_strided_copy(ref_inp, (2, 3), (1, 6), 0)

    res_out = flag_gems.as_strided_copy(inp, (2, 3), (1, 6), 0)

    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.as_strided_copy_out
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not FLOAT8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("dtype", FLOAT8_DTYPES)
def test_accuracy_as_strided_copy_out_float8_byte_path(dtype):
    inp = torch.arange(24, dtype=torch.uint8, device=flag_gems.device).reshape(4, 6)
    inp = inp.view(dtype)
    if flag_gems.vendor_name == "kunlunxin":
        # KLX native as_strided_copy.out also rejects float8 ([NOT IMPLEMENTED]);
        # use the identical byte view for the reference and keep every
        # candidate call, output-identity and value assertion unchanged.
        ref_inp = utils.to_reference(inp.view(torch.uint8))
        ref_out_buf = torch.empty((2, 3), dtype=torch.uint8, device=ref_inp.device)
    else:
        ref_inp = utils.to_reference(inp)
        ref_out_buf = torch.empty((2, 3), dtype=dtype, device=ref_inp.device)
    res_out_buf = torch.empty((2, 3), dtype=dtype, device=flag_gems.device)
    ref_out = torch.ops.aten.as_strided_copy(
        ref_inp, (2, 3), (1, 6), 0, out=ref_out_buf
    )

    res_out = flag_gems.as_strided_copy_out(inp, (2, 3), (1, 6), 0, out=res_out_buf)

    assert res_out.data_ptr() == res_out_buf.data_ptr()
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.as_strided_copy
def test_accuracy_as_strided_copy_2d_large_dim1():
    dim_1 = 65535 * 16 + 17
    inp = torch.arange(dim_1 + 4, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.as_strided_copy(ref_inp, (2, dim_1), (1, 1), 0)
    res_out = flag_gems.as_strided_copy(inp, (2, dim_1), (1, 1), 0)

    utils.gems_assert_equal(res_out, ref_out)

