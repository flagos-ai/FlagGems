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

import os
import sys
from importlib import import_module
from types import ModuleType

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = [
    pytest.mark.conv2d,
    pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend only"),
]

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.fixture
def ascend_conv2d():
    assert flag_gems.conv2d.__module__.endswith("_ascend.ops.conv2d")
    return import_module(flag_gems.conv2d.__module__)


@pytest.fixture
def enabled_conv2d(ascend_conv2d):
    if not os.environ.get("FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR"):
        pytest.skip(
            "Build and enable the Ascend Conv2D kernels to validate the specialized paths"
        )
    return ascend_conv2d


def _operands(p, dtype):
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(p.x_shape, dtype=dtype, generator=generator)
    w = torch.randn(p.w_shape, dtype=dtype, generator=generator)
    return x, w, x.to(flag_gems.device), w.to(flag_gems.device)


def _reference(p, x, w):
    return torch.nn.functional.conv2d(
        x.double(), w.double(), stride=p.s, padding=p.p, groups=p.g
    )


def _assert_output(p, result, expected, dtype):
    assert result.shape == p.y_shape
    assert result.device.type == "npu"
    assert result.is_contiguous()
    utils.gems_assert_close(
        result.cpu(), expected, dtype, reduce_dim=(p.cg * p.kh * p.kw) ** 0.5
    )


def test_conv2d_ascend_registration(ascend_conv2d):
    assert flag_gems.conv2d is ascend_conv2d.conv2d


@pytest.mark.parametrize(
    "version,bitcode,raw_api,use_raw,expected",
    [
        ("8.5.0", True, True, True, "native"),
        ("9.0.0", True, True, True, "native"),
        ("9.0.0.beta2", True, True, True, "native"),
        ("9.0.1", True, True, True, "raw"),
        ("9.1.0", True, True, True, "raw"),
        ("9.10.0", True, True, True, "raw"),
        ("9.1.0", False, True, True, "native"),
        ("9.1.0", True, False, True, "native"),
        ("9.1.0", True, True, False, "native"),
        (None, True, True, True, "native"),
    ],
)
def test_conv2d_ascend_cann_dispatch(
    ascend_conv2d, monkeypatch, tmp_path, version, bitcode, raw_api, use_raw, expected
):
    from torch_npu import utils as npu_utils

    monkeypatch.setattr(
        npu_utils, "get_cann_version", lambda module: version, raising=False
    )
    monkeypatch.setattr(
        ascend_conv2d,
        "_cann_supports_raw",
        ascend_conv2d._cann_supports_raw.__wrapped__,
    )
    monkeypatch.delenv(ascend_conv2d._RAW_DIR, raising=False)
    if bitcode:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        (raw_dir / "flaggems_conv2d_core1_fp16.bc").touch()

    raw_module = ModuleType(f"{ascend_conv2d.__package__}._conv2d_raw")
    raw_module.load_raw_launcher = lambda *args: "raw" if raw_api else None
    monkeypatch.setitem(sys.modules, raw_module.__name__, raw_module)
    monkeypatch.setattr(ascend_conv2d, "_load_launcher", lambda *args: "native")

    assert (
        ascend_conv2d._load_cube_launcher(tmp_path, 1, "fp16", True, use_raw)
        == expected
    )


@pytest.mark.parametrize("case", range(5), ids=[f"core{i}" for i in range(1, 6)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_conv2d_ascend_specialized(enabled_conv2d, monkeypatch, case, dtype):
    p = enabled_conv2d._PROBLEMS[case]
    x_cpu, w_cpu, x, w = _operands(p, dtype)
    expected = _reference(p, x_cpu, w_cpu)
    prepare = enabled_conv2d._prepare_conv2d
    dispatched = []

    def check_plan(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        assert plan is not None
        if dtype != torch.float32:
            op_name = getattr(plan.launch, "op_name", None)
            if enabled_conv2d._cann_supports_raw():
                scalar = "fp16" if dtype == torch.float16 else "bf16"
                assert op_name and op_name.startswith(
                    f"flaggems_conv2d_core{case + 1}_{scalar}_raw_"
                )
            else:
                assert op_name is None
        dispatched.append(plan.problem.index)
        return plan

    monkeypatch.setattr(enabled_conv2d, "_prepare_conv2d", check_plan)
    with torch.no_grad(), flag_gems.use_gems(include=["conv2d"]):
        result = torch.nn.functional.conv2d(
            x, w, stride=(p.s, p.s), padding=(p.p, p.p), groups=p.g
        )
    assert dispatched == [case]
    _assert_output(p, result, expected, dtype)


@pytest.mark.parametrize("case", (0, 3), ids=("core1", "core4"))
@pytest.mark.parametrize("dtype", _DTYPES[:2])
def test_conv2d_ascend_graph(enabled_conv2d, case, dtype):
    p = enabled_conv2d._PROBLEMS[case]
    x_cpu, w_cpu, x, w = _operands(p, dtype)
    expected = _reference(p, x_cpu, w_cpu)
    npu = enabled_conv2d.torch_device_fn
    plan = enabled_conv2d._prepare_conv2d(x, w, stride=p.s, padding=p.p, groups=p.g)
    assert plan is not None
    stream = npu.Stream(device=x.device)
    npu.synchronize()
    with npu.stream(stream):
        plan(x, w)
    npu.synchronize()

    graph = npu.NPUGraph()
    with npu.graph(graph, stream=stream):
        result = plan(x, w)
    graph.replay()
    npu.synchronize()
    _assert_output(p, result, expected, dtype)

    # Keep X/W addresses fixed and require replay to observe refreshed operands.
    x.neg_()
    w.neg_().mul_(0.5)
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    _assert_output(p, result, expected * 0.5, dtype)
