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

from importlib import import_module

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.clamp_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clamp_tensor(shape, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    maxi = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mini = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = utils.to_reference(inp)
    ref_maxi = utils.to_reference(maxi)
    ref_mini = utils.to_reference(mini)

    cpu_oracle = False
    if (
        flag_gems.vendor_name == "mthreads"
        and not utils.TO_CPU
        and isnone is None
        and (
            inp.ndim == 0
            or (
                inp.shape == (1,)
                and dtype in (torch.float16, torch.bfloat16, torch.float32)
            )
        )
    ):
        # Native MUSA can choose the lower bound for reversed 0-D and
        # FP16/BF16/FP32 singleton bounds. CPU ATen returns the upper bound.
        mini_cpu, maxi_cpu = ref_mini.cpu(), ref_maxi.cpu()
        if mini_cpu.item() > maxi_cpu.item():
            ref_inp, ref_mini, ref_maxi = ref_inp.cpu(), mini_cpu, maxi_cpu
            cpu_oracle = True

    ref_out = torch.clamp(ref_inp, min=ref_mini, max=ref_maxi)
    res_out = flag_gems.clamp_tensor(inp, mini=mini, maxi=maxi)
    try:
        utils.gems_assert_equal(res_out, ref_out)
    except AssertionError as exc:
        if (
            flag_gems.vendor_name == "mthreads"
            and not utils.TO_CPU
            and inp.shape == (1,)
            and isnone is None
            and not cpu_oracle
        ):
            # Keep the native comparison; distinguish its result from the
            # independent CPU oracle only when this tiny synthetic case fails.
            cpu_x, cpu_min, cpu_max = inp.cpu(), mini.cpu(), maxi.cpu()
            cpu_out = torch.clamp(cpu_x, min=cpu_min, max=cpu_max)
            pytest.fail(
                f"MUSA clamp.Tensor {dtype}: "
                f"x={cpu_x.item()!r} min={cpu_min.item()!r} max={cpu_max.item()!r} "
                f"gems={res_out.cpu().item()!r} native={ref_out.cpu().item()!r} "
                f"cpu={cpu_out.item()!r}\n{exc}",
                pytrace=False,
            )
        raise


@pytest.mark.clamp_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MUSA singleton Tensor bounds"
)
@pytest.mark.parametrize(
    "dtype,x_value,min_value,max_value",
    [
        (torch.float16, 0.82373046875, 0.0609130859375, -0.37841796875),
        (torch.bfloat16, 0.93359375, -0.376953125, -1.78125),
        (torch.float32, 0.11538755148649216, -0.6770504713058472, -1.631856083869934),
    ],
)
def test_musa_singleton_reversed_bounds_matches_cpu(
    dtype, x_value, min_value, max_value
):
    ref_x = torch.tensor([x_value], dtype=dtype)
    ref_min = torch.tensor([min_value], dtype=dtype)
    ref_max = torch.tensor([max_value], dtype=dtype)
    expected = torch.clamp(ref_x, min=ref_min, max=ref_max)
    x, mini, maxi = (t.to(flag_gems.device) for t in (ref_x, ref_min, ref_max))
    actual = flag_gems.clamp_tensor(x, mini=mini, maxi=maxi)
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.clamp_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clamp_tensor_(shape, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    maxi = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mini = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = utils.to_reference(inp.clone())
    ref_maxi = utils.to_reference(maxi)
    ref_mini = utils.to_reference(mini)

    diagnostic_input = None
    if (
        flag_gems.vendor_name == "mthreads"
        and not utils.TO_CPU
        and dtype in (torch.float16, torch.float32, torch.bfloat16)
        and shape in ((), (1,))
        and isnone is None
    ):
        mini_cpu, maxi_cpu = ref_mini.cpu(), ref_maxi.cpu()
        if mini_cpu.item() > maxi_cpu.item():
            # Native MUSA in-place clamp can choose the lower bound for
            # reversed rank-0 or singleton FP16/BF16/FP32 Tensor bounds.
            # CPU ATen returns the upper bound; keep the native oracle otherwise.
            ref_inp, ref_mini, ref_maxi = ref_inp.cpu(), mini_cpu, maxi_cpu
        else:
            # Both calls mutate their inputs. Preserve the pre-mutation value
            # on device so only an assertion failure copies it for diagnosis.
            diagnostic_input = ref_inp.clone()

    ref_out = torch.clamp_(ref_inp, min=ref_mini, max=ref_maxi)
    res_out = flag_gems.clamp_tensor_(inp, mini=mini, maxi=maxi)

    try:
        utils.gems_assert_equal(res_out, ref_out)
    except AssertionError as exc:
        if diagnostic_input is not None:
            cpu_x, cpu_min, cpu_max = diagnostic_input.cpu(), mini.cpu(), maxi.cpu()
            cpu_out = torch.clamp(cpu_x, min=cpu_min, max=cpu_max)
            pytest.fail(
                f"MUSA clamp_.Tensor {dtype}: "
                f"x={cpu_x.item()!r} min={cpu_min.item()!r} max={cpu_max.item()!r} "
                f"gems={res_out.cpu().item()!r} native={ref_out.cpu().item()!r} "
                f"cpu={cpu_out.item()!r}\n{exc}",
                pytrace=False,
            )
        raise


@pytest.mark.clamp_tensor_
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA scalar bounds")
@pytest.mark.parametrize(
    "shape, dtype, value, lower, upper",
    [
        ((), torch.float16, -1.0263671875, 0.6572265625, -1.1787109375),
        ((), torch.bfloat16, -1.234375, 1.0625, -1.6484375),
        ((1,), torch.float16, -0.2083740234375, 0.253173828125, -0.01305389404296875),
        ((1,), torch.bfloat16, -0.796875, 1.4375, 0.349609375),
        ((), torch.float32, -0.795630931854248, 1.163486361503601, 0.7642370462417603),
        (
            (1,),
            torch.float32,
            0.3945454955101013,
            -0.016897547990083694,
            -0.5567570328712463,
        ),
    ],
)
def test_musa_inplace_reversed_scalar_bounds_matches_cpu(
    shape, dtype, value, lower, upper
):
    ref_x = torch.full(shape, value, dtype=dtype)
    ref_min = torch.full(shape, lower, dtype=dtype)
    ref_max = torch.full(shape, upper, dtype=dtype)
    expected = torch.clamp_(ref_x.clone(), min=ref_min, max=ref_max)
    x, mini, maxi = (t.to(flag_gems.device) for t in (ref_x, ref_min, ref_max))
    ptr = x.data_ptr()
    actual = flag_gems.clamp_tensor_(x, mini=mini, maxi=maxi)
    assert actual is x and x.data_ptr() == ptr
    utils.gems_assert_equal(x.cpu(), expected)


@pytest.mark.clamp_tensor
@pytest.mark.parametrize("which", ["lower", "upper", "both"])
def test_ascend_clamp_tensor_routes_broadcast_before_flat_kernel(monkeypatch, which):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend-specific host dispatch")

    backend = import_module("flag_gems.runtime.backend._ascend.ops.clamp_tensor")
    generic = import_module("flag_gems.ops.clamp")
    # These CPU bounds have the same number of elements but a different rank.
    inp = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    lo = torch.full_like(inp, 1.0).unsqueeze(0) if which != "upper" else None
    hi = torch.full_like(inp, 4.0).unsqueeze(0) if which != "lower" else None
    calls = []

    def reference(x, lower, upper):
        calls.append(True)
        return torch.clamp(x, min=lower, max=upper)

    class NoFlatLaunch:
        def __getitem__(self, _grid):
            pytest.fail("Broadcast bounds must not reach the Ascend flat kernel")

    monkeypatch.setattr(generic, "clamp_tensor", reference)
    monkeypatch.setattr(backend, "_clamp_kernel", NoFlatLaunch())
    actual = backend.clamp_tensor(inp, min=lo, max=hi)
    assert calls == [True]
    utils.gems_assert_equal(actual, torch.clamp(inp, min=lo, max=hi))


@pytest.mark.clamp_tensor_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend in-place broadcast dispatch"
)
@pytest.mark.parametrize("which", ["lower", "upper", "both"])
def test_ascend_clamp_tensor_inplace_broadcast_keeps_view(which):
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    inp = (
        torch.arange(12, dtype=source.dtype, device=flag_gems.device).reshape(3, 4).t()
    )
    lo = torch.tensor([1.0, 2.0, 3.0]) if which != "upper" else None
    hi = torch.tensor([7.0, 8.0, 9.0]) if which != "lower" else None
    expected = source.clamp_(min=lo, max=hi)
    bounds = [b.to(inp.device) if b is not None else None for b in (lo, hi)]
    before = inp.data_ptr(), inp.stride()
    assert flag_gems.clamp_tensor_(inp, *bounds) is inp
    assert (inp.data_ptr(), inp.stride()) == before
    utils.gems_assert_equal(inp.cpu(), expected)
