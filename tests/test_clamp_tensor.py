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

    ref_out = torch.clamp(ref_inp, min=ref_mini, max=ref_maxi)
    res_out = flag_gems.clamp_tensor(inp, mini=mini, maxi=maxi)

    if (
        flag_gems.vendor_name == "mthreads"
        and not utils.TO_CPU
        and inp.ndim == 0
        and isnone is None
    ):
        # Attribute any discrepancy without assuming the MUSA reference or
        # FlagGems is correct. Keep the same operand values and dtype.
        inp_cpu, mini_cpu, maxi_cpu = inp.cpu(), mini.cpu(), maxi.cpu()
        cpu_out = torch.clamp(inp_cpu, min=mini_cpu, max=maxi_cpu)
        mismatches = []
        for name, result in (("native MUSA", ref_out), ("FlagGems", res_out)):
            try:
                utils.gems_assert_equal(result.cpu(), cpu_out)
            except AssertionError as exc:
                mismatches.append(f"{name} disagrees with CPU ATen: {exc}")
        if mismatches:
            pytest.fail(
                f"input={inp_cpu.item()!r}, min={mini_cpu.item()!r}, "
                f"max={maxi_cpu.item()!r}, dtype={dtype}\n" + "\n".join(mismatches),
                pytrace=False,
            )

    utils.gems_assert_equal(res_out, ref_out)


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

    ref_out = torch.clamp_(ref_inp, min=ref_mini, max=ref_maxi)
    res_out = flag_gems.clamp_tensor_(inp, mini=mini, maxi=maxi)

    utils.gems_assert_equal(res_out, ref_out)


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
