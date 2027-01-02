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
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing import indexed, pack_tensors, unpack_tensors
from flag_gems.utils.kernel_utils import PreparedLaunch, copy_tensor

from . import accuracy_utils as utils


@pytest.mark.parametrize(
    "dtype", [*utils.FLOAT_DTYPES, torch.float64, torch.int64, torch.bool]
)
@pytest.mark.parametrize(
    "layout", ["scalar", "empty", "offset", "transpose", "expanded"]
)
@pytest.mark.parametrize("zero", [False, True])
def test_copy_logical_layout(dtype, layout, zero):
    # arange values are exactly representable in every covered dtype.
    source = torch.arange(60, device=flag_gems.device).to(dtype)
    source = {
        "scalar": source[3],
        "empty": source[:0],
        "offset": source[3::2],
        "transpose": source.reshape(3, 4, 5).transpose(0, 2),
        "expanded": source[:1].expand(3, 5),
    }[layout]
    reference = source.detach().clone()
    got = copy_tensor(source, shape=(source.numel(),), zero=zero)
    expected = torch.zeros_like(reference) if zero else reference
    utils.gems_assert_equal(got, utils.to_reference(expected.reshape(-1)))
    assert got.is_contiguous()
    if got.numel():
        assert got.data_ptr() != source.data_ptr()
        got.fill_(1)
        # The dense copy must be independently writable, even for expand.
        utils.gems_assert_equal(source, utils.to_reference(reference))


def test_copy_dtype_and_invalid_reshape():
    source_dtype = torch.float64 if utils.fp64_is_supported else torch.int64
    source = (
        torch.arange(15, dtype=source_dtype, device=flag_gems.device).reshape(3, 5).T
    )
    got = copy_tensor(source, dtype=torch.float32)
    assert got.dtype == torch.float32
    utils.gems_assert_equal(got, utils.to_reference(source.to(torch.float32)))
    with pytest.raises(RuntimeError, match="incompatible gradient reshape"):
        copy_tensor(source, shape=(16,))


def test_prepared_launch_uses_public_api_and_fresh_arguments():
    calls = []

    class Compiled:
        def __getitem__(self, grid):
            assert grid == (7, 1, 1)
            return lambda *args: calls.append(("replay", args))

    class Kernel:
        def __getitem__(self, grid):
            assert grid == (7, 1, 1)

            def run(*args, **kwargs):
                calls.append(("compile", args, kwargs))
                return Compiled()

            return run

    a, b = object(), object()
    launch = PreparedLaunch(Kernel(), (7,), (13,), {"num_warps": 8})
    launch(a)
    launch(b)
    assert calls == [("compile", (a, 13), {"num_warps": 8}), ("replay", (b, 13))]
    with pytest.raises(ValueError):
        PreparedLaunch(Kernel(), ())


@triton.jit
def _identity(source, destination, count: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(
        destination + index,
        tl.load(source + index, index < count, other=0),
        index < count,
    )


def test_prepared_launch_reuses_code_on_current_stream():
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("current-stream regression requires NVIDIA CUDA")
    source = torch.arange(257, device=flag_gems.device, dtype=torch.float32)
    out = torch.empty_like(source)
    launch = PreparedLaunch(
        _identity, (triton.cdiv(source.numel(), 256),), (source.numel(), 256)
    )
    with torch_device_fn.device(source.device):
        launch(source, out)
        utils.gems_assert_equal(out, utils.to_reference(source))
        stream = torch.cuda.Stream(device=source.device)
        stream.wait_stream(torch.cuda.current_stream(source.device))
        with torch.cuda.stream(stream):
            fresh = torch.full_like(source, 19)
            launch(fresh, out)
        torch.cuda.current_stream(source.device).wait_stream(stream)
        utils.gems_assert_equal(out, utils.to_reference(fresh))


@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
@pytest.mark.parametrize("strided", [False, True])
def test_shared_index_modes(dtype, mode, strided):
    source = torch.arange(30, device=flag_gems.device).to(dtype).reshape(3, 10)[:, ::2]
    if not strided:
        source = source.contiguous()
    index = torch.tensor([-1, 1], device=source.device)
    indices = [None, index]
    values = torch.arange(6, device=source.device).to(dtype).reshape(3, 2)
    mask = torch.tensor([True, False], device=source.device).expand(3, 2)
    if mode == 0:
        expected = torch.where(mask, source[:, index], -7)
        got = indexed(source, source, indices, mode, mask, clamp=1, fill=-7)
    else:
        expected = source.clone()
        rows = torch.arange(3, device=source.device)[:, None].expand(3, 2)[mask]
        columns = index.expand(3, 2)[mask]
        if mode == 1:
            expected.index_put_((rows, columns), values[mask], accumulate=True)
            got = indexed(values, source, indices, mode, mask, clamp=1, initial=source)
        elif mode == 2:
            expected[rows, columns] = 0
            got = indexed(source, source, indices, mode, mask, clamp=1)
        else:
            expected[rows, columns] = values[mask]
            got = indexed(values, source, indices, mode, mask, clamp=1, initial=source)
    utils.gems_assert_equal(got, utils.to_reference(expected))


def test_shared_index_clamps_before_negative_wrap():
    source = torch.arange(5, device=flag_gems.device, dtype=torch.float32)
    index = torch.tensor([-9, -1, 99], device=source.device)
    got = indexed(source, source, [index], 0, clamp=1)
    expected = source[torch.tensor([0, 4, 4], device=source.device)]
    utils.gems_assert_equal(got, utils.to_reference(expected))


def test_saved_tensor_packing_keeps_tensor_identity():
    x = torch.ones(3, device=flag_gems.device)
    index = torch.arange(3, device=x.device)
    tensors = []
    packed = pack_tensors({"mask": x, "indices": [None, index], "dim": -1}, tensors)
    assert len(tensors) == 2 and tensors[0] is x and tensors[1] is index
    unpacked = unpack_tensors(packed, tensors)
    assert unpacked["mask"] is x and unpacked["indices"][1] is index
    assert unpacked["indices"][0] is None and unpacked["dim"] == -1


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int32, torch.int64])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_shared_index_accepts_boolean_and_integer_masks(mask_dtype, mode):
    source = torch.arange(8, device=flag_gems.device, dtype=torch.float32)
    indices = [torch.tensor([-1, 1, 3, 5], device=source.device)]
    mask = torch.tensor([1, 0, -1, 2], device=source.device).to(mask_dtype)
    active = mask != 0
    selected = indices[0][active]
    expected = source.clone()
    values = torch.tensor([10.0, 20.0, 30.0, 40.0], device=source.device)
    if mode == 0:
        expected = torch.where(active, source[indices[0]], -7)
        actual = indexed(source, source, indices, mode, mask, clamp=1, fill=-7)
    elif mode == 1:
        expected.index_put_((selected,), values[active], accumulate=True)
        actual = indexed(values, source, indices, mode, mask, clamp=1, initial=source)
    elif mode == 2:
        expected[selected] = 0
        actual = indexed(source, source, indices, mode, mask, clamp=1)
    else:
        expected[selected] = values[active]
        actual = indexed(values, source, indices, mode, mask, clamp=1, initial=source)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
