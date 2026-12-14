# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check Ascend host launch metadata without loading an accelerator."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ASCEND = Path(__file__).resolve().parents[1] / "src/flag_gems/runtime/backend/_ascend"


@pytest.fixture
def operators(monkeypatch):
    queried = []
    monkeypatch.delattr(torch, "npu", raising=False)

    def properties(index):
        queried.append(index)
        return {"num_vectorcore": {0: 8, 1: 16}.get(index, 0)}

    def module(name, **attributes):
        loaded = ModuleType(name)
        vars(loaded).update(attributes)
        monkeypatch.setitem(sys.modules, name, loaded)
        return loaded

    def jit(function=None, **options):
        return function if function is not None else lambda target: target

    driver = module(
        "triton.runtime.driver",
        active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=properties)),
    )
    module("triton.runtime", driver=driver)
    module("triton", __path__=[], jit=jit, cdiv=lambda x, y: (x + y - 1) // y)
    module("triton.language", constexpr=object())
    module("triton.experimental", __path__=[])
    module("triton.experimental.tle")
    runtime = module(
        "flag_gems.runtime",
        torch_device_fn=SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda index: SimpleNamespace(
                L2_cache_size=64 * 1024**2 if index == 1 else 0
            ),
        ),
    )
    module(
        "flag_gems.runtime.backend.device_finder",
        get_torch_fl_ascend_device=lambda: runtime.torch_device_fn,
    )

    def load(name, path):
        spec = spec_from_file_location(name, ASCEND / path)
        loaded = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, loaded)
        spec.loader.exec_module(loaded)
        return loaded

    package = "_ascend_routed_operator_test"
    load(f"{package}.utils", "utils/__init__.py")
    queried.clear()
    return lambda name: load(f"{package}.ops.{name}", f"ops/{name}.py"), queried


class Tensor:
    dtype = torch.float32
    shape = (8192 * 512,)

    def __init__(self, index):
        self.device = torch.device("cuda", index)

    def numel(self):
        return self.shape[0]

    def is_contiguous(self):
        return True

    def element_size(self):
        return 4

    def view(self, *shape):
        return self

    reshape = view


class Launch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.calls.append((grid, kwargs["BLOCK"]))

        return record


@pytest.mark.parametrize(
    "name,kernel,grid,block",
    [
        ("gt_scalar_", "_gt_scalar_kernel", (512, 256), (8192, 8192)),
        ("gt_tensor_", "_gt_inplace_kernel", (16, 8), (512, 512)),
        ("lt_scalar_", "lt_scalar_kernel", (32, 16), (4096, 4096)),
        (
            "bitwise_xor_tensor_",
            "_bitwise_xor_inplace_kernel",
            (128, 64),
            (8192, 4096),
        ),
        ("rsub_scalar", "_rsub_scalar_kernel", (128, 64), (8192, 8192)),
    ],
)
def test_launch_uses_each_tensor_device(operators, name, kernel, grid, block):
    load, queried = operators
    op = load(name)
    launch = Launch()
    setattr(op, kernel, launch)

    for index in (1, 0, 1):
        tensor = Tensor(index)
        if name == "rsub_scalar":
            op.torch = SimpleNamespace(empty=lambda *args, **kwargs: tensor)
        if name == "bitwise_xor_tensor_":
            tensor.dtype = torch.int32
        arg = tensor if name in {"gt_tensor_", "bitwise_xor_tensor_"} else 1
        assert getattr(op, name)(tensor, arg) is tensor

    assert queried == [1, 0]
    assert launch.calls == [
        ((grid[0],), block[0]),
        ((grid[1],), block[1]),
        ((grid[0],), block[0]),
    ]


def test_rsub_uses_a_positive_grid_without_core_metadata(operators):
    load, queried = operators
    op = load("rsub_scalar")
    tensor = Tensor(2)
    op.torch = SimpleNamespace(empty=lambda *args, **kwargs: tensor)
    launch = Launch()
    op._rsub_scalar_kernel = launch

    assert op.rsub_scalar(tensor, 1) is tensor
    assert queried == [2]
    assert launch.calls == [((8,), 8192)]
