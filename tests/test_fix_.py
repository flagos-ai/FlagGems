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


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp, True)

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    # In-place: result and the mutated input must match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_ascend_strided_storage(dtype, caplog):
    inp = torch.tensor(
        [-0.5, -0.0, 17.75, -2.75, 3.5, float("inf"), float("nan"), -11.5],
        device=flag_gems.device,
        dtype=dtype,
    ).repeat(21, 1)
    ref = inp.cpu()
    view = inp[1::2, :7].T
    ref[1::2, :7].T.fix_()
    metadata = (view.data_ptr(), view.storage_offset(), view.shape, view.stride())
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.fix_)):
        out = flag_gems.fix_(view)
    assert f"{utils.gems_log_prefix(flag_gems.fix_)} FIX_" in caplog.text
    assert out is view
    assert (out.data_ptr(), out.storage_offset(), out.shape, out.stride()) == metadata
    actual = inp.cpu()
    utils.gems_assert_equal(actual, ref, equal_nan=True)
    non_nan = ~ref.isnan()
    assert torch.equal(actual[non_nan].signbit(), ref[non_nan].signbit())


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_fix_ascend_version():
    inp = torch.tensor([-0.25, -1.75, 1.75], device=flag_gems.device)
    ref = inp.cpu().fix_()
    version = inp._version
    assert flag_gems.fix_(inp) is inp
    assert inp._version == version + 1
    actual = inp.cpu()
    utils.gems_assert_equal(actual, ref)
    assert torch.equal(actual.signbit(), ref.signbit())


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_fix_ascend_inplace_autograd():
    source = torch.tensor([-0.25, -1.75, 1.75], device=flag_gems.device)
    source.requires_grad_()
    inp = source.clone()
    version = inp._version
    assert flag_gems.fix_(inp) is inp
    with pytest.raises(RuntimeError, match="leaf Variable"):
        flag_gems.fix_(source)
    assert inp._version == version + 1
    utils.gems_assert_equal(source.cpu(), torch.tensor([-0.25, -1.75, 1.75]))
    inp.sum().backward()
    utils.gems_assert_equal(source.grad.cpu(), torch.zeros(3))


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("strided", [False, True])
def test_fix_ascend_forward_ad(strided):
    def run(storage, op):
        primal = storage[:, ::2] if strided else storage
        tangent = torch.full_like(storage, 3)
        tangent_view = tangent[:, ::2] if strided else tangent
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(primal, tangent_view)
            version = dual._version
            result = op(dual)
            actual = torch.autograd.forward_ad.unpack_dual(result)
            assert result is dual and result._version == version + 1
            assert actual.tangent is not None
            return storage.cpu(), tangent.cpu(), actual.tangent.cpu()

    values = torch.tensor([[-0.25, 0.75, -1.75, 1.75], [2.75, -0.0, 3.75, -3.75]])
    expected = run(values.clone(), torch.Tensor.fix_)
    actual = run(values.to(flag_gems.device), flag_gems.fix_)
    for output, reference in zip(actual, expected):
        utils.gems_assert_equal(output, reference)
    assert torch.equal(actual[0].signbit(), expected[0].signbit())
