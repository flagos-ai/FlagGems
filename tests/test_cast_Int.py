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

DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
]


TARGET = torch.int32

# On kunlunxin the native aten::_cast_Int complex64 -> int32 lowering is not
# implemented (xdnn cast kcomplex64 -> kint32), so the default on-device
# reference leg has no result. With --ref cpu the reference runs on CPU via
# reference_input above and the complex cases stay active.
_SKIP_COMPLEX_DEVICE_REF = pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin" and not utils.TO_CPU,
    reason=(
        "kunlunxin native aten::_cast_Int on complex64 is NOT IMPLEMENTED "
        "(xdnn cast kcomplex64->kint32 unsupported); no device reference exists"
    ),
)


def make_input(shape, dtype):
    if dtype.is_floating_point:
        return utils.randn(shape, device=flag_gems.device, dtype=dtype)
    return torch.randint(-512, 512, shape, device=flag_gems.device).to(dtype)


def reference_input(x):
    """Tensor the native ``aten::_cast_Int`` reference is evaluated on.

    With ``--ref cpu`` on kunlunxin the reference inputs are moved to the CPU
    while the candidate keeps running on the device (this file's
    ``assert_cast`` used to call the native op on the device tensor, which
    fails there for complex inputs: the XPU native cast has no complex kernel).
    ``Tensor.cpu()`` compacts non-contiguous strides, and the layout contract
    below compares the candidate's strides with the reference's, so
    non-overlapping views are rebuilt on the CPU with the device view's exact
    strides.  Overlapping views (``expand``) keep their zero strides through a
    view of the dense CPU copy.  Every other backend keeps the on-device
    reference.
    """
    if flag_gems.vendor_name != "kunlunxin" or not utils.TO_CPU:
        return x
    if x.layout != torch.strided:
        return x
    shape = tuple(x.shape)
    strides = x.stride()
    if x.numel() and all(s >= 0 for s in strides):
        if all(s > 0 or n == 1 for s, n in zip(strides, shape)):
            try:
                ref = torch.empty_strided(shape, strides, dtype=x.dtype)
                ref.copy_(x.cpu())
                return ref
            except RuntimeError:
                # Overlapping storage: fall back to the dense CPU copy.
                pass
        elif any(s == 0 for s in strides):
            # ``expand`` gives zero strides; the dense CPU copy repeats the
            # same value along those dimensions, so a zero-stride view of it
            # reproduces both the values and the layout.
            try:
                return x.cpu().as_strided(shape, strides)
            except RuntimeError:
                pass
    return x.cpu()


def assert_cast(x, non_blocking=False):
    expected = torch.ops.aten._cast_Int(reference_input(x), non_blocking)
    actual = flag_gems.cast_Int(x, non_blocking)
    utils.gems_assert_close(
        actual, utils.to_reference(expected), TARGET, equal_nan=True, atol=0
    )
    assert actual.stride() == expected.stride()
    assert actual.requires_grad == expected.requires_grad
    if x.dtype == TARGET:
        assert actual is x
    elif x.numel():
        assert actual.data_ptr() != x.data_ptr()
    return actual, expected


@pytest.mark.cast_Int
@pytest.mark.parametrize(
    "shape", [(), (0,), (2, 0, 3), (1,), (1023,), (1025,), (129, 257)]
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Int(shape, dtype, non_blocking):
    assert_cast(make_input(shape, dtype), non_blocking)


@pytest.mark.cast_Int
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "layout", ["transpose", "slice", "expand", "channels_last", "permuted_slice"]
)
def test_cast_Int_strided(dtype, layout):
    x = make_input((4, 5, 6, 7), dtype)
    if layout == "transpose":
        x = x.transpose(0, 3)
    elif layout == "slice":
        x = x[1:, :, ::2, 1::2]
    elif layout == "expand":
        x = x[:1].expand(9, -1, -1, -1)
    elif layout == "permuted_slice":
        x = x.transpose(0, 3)[::2, :, 1::2, :]
    else:
        x = x.contiguous(memory_format=torch.channels_last)
    assert_cast(x)


@pytest.mark.cast_Int
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, pytest.param(torch.complex64, marks=_SKIP_COMPLEX_DEVICE_REF)],
)
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice"])
def test_cast_Int_dense_extra(dtype, layout):
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex64:
        pytest.skip(
            "aten::_cast_Int on complex64 SIGABRTs on enflame GCU "
            "(torch_gcu to(int32)/copy_ Check failed); native reference is "
            "unavailable, so --ref cpu cannot avoid it"
        )
    x = utils.randn((3, 4, 5), device=flag_gems.device, dtype=dtype)
    if layout == "transpose":
        x = x.transpose(0, 2)
    elif layout == "slice":
        x = x[:, :, ::2]
    assert_cast(x)


@pytest.mark.cast_Int
def test_cast_Int_sparse_coo():
    indices = torch.tensor([[1, 0, 1], [0, 2, 0]], device=flag_gems.device)
    values = torch.tensor([2.5, -3.75, 4.5], device=flag_gems.device)
    x = torch.sparse_coo_tensor(indices, values, (2, 3), is_coalesced=False)
    expected = torch.ops.aten._cast_Int(x)
    actual = flag_gems.cast_Int(x)
    utils.gems_assert_close(
        actual._indices(), utils.to_reference(expected._indices()), torch.int64, atol=0
    )
    utils.gems_assert_close(
        actual._values(), utils.to_reference(expected._values()), TARGET, atol=0
    )
    assert actual.is_coalesced() == expected.is_coalesced()


@pytest.mark.cast_Int
def test_cast_Int_sparse_empty():
    indices = torch.empty((2, 0), device=flag_gems.device, dtype=torch.int64)
    values = torch.empty((0,), device=flag_gems.device, dtype=torch.float32)
    x = torch.sparse_coo_tensor(indices, values, (2, 3))
    actual = flag_gems.cast_Int(x)
    assert actual._nnz() == 0
    assert actual.dtype == torch.int32
