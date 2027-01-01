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


def _skip_unless_the_generic_implementation_is_reached(calls, run):
    """Behind a copy of a backend, skip unless `run` reaches exactly these names of the generic module.

    `calls` lists them in the order of the calls. A copy may hand some of its inputs to the generic
    implementation, and those inputs keep the checks of the tests. Each name is replaced by a function
    that only records the call, so nothing is launched.
    """
    module = import_module("flag_gems.ops.ceil")
    if flag_gems.ceil is module.ceil:
        return
    reached = []
    originals = {name: getattr(module, name) for name in set(calls)}

    def recording(name):
        def record(*args, **kwargs):
            reached.append(name)

        return record

    for name in originals:
        setattr(module, name, recording(name))
    try:
        run()
    except Exception:
        # The copy cannot serve the input, or not through the generic implementation.
        pass
    finally:
        for name, original in originals.items():
            setattr(module, name, original)
    if reached != list(calls):
        pytest.skip("the backend serves ceil with a kernel of its own")


@pytest.mark.ceil
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ceil(ref_inp)
    res_out = flag_gems.ceil(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.ceil_()
    res_out = flag_gems.ceil_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.ceil(ref_inp, out=ref_out)
    flag_gems.ceil_out(inp, out=out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.ceil
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_ceil_float64_keeps_every_bit():
    # The first three values lie closer to an integer than the resolution of
    # float32; the last three lie outside its resolution or its range.
    inp = torch.tensor(
        [1 + 2.0**-30, -1 + 2.0**-30, 1.0 - 2.0**-30, 2.0**53 + 2.0, 1e300, -1e300],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ceil(ref_inp)
    res_out = flag_gems.ceil(inp)

    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil
def test_ceil_integer_input():
    # An integer is its own ceil, and values above 2**24 are not exact in float32.
    for dtype in utils.ALL_INT_DTYPES + utils.BYTE_DTYPES:
        info = torch.iinfo(dtype)
        inp = torch.tensor(
            [int(info.min), -(2**24) - 1, -1, 0, 1, 2**24 + 1, int(info.max)],
            dtype=torch.int64,
        )
        inp = inp.clamp(int(info.min), int(info.max)).to(dtype).to(flag_gems.device)

        ref_out = torch.ceil(inp.cpu())
        res_out = flag_gems.ceil(inp)

        assert res_out.dtype == dtype
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil_out
def test_ceil_out_integer_input():
    # An integer is its own ceil, and values above 2**24 are not exact in float32.
    for dtype in utils.ALL_INT_DTYPES + utils.BYTE_DTYPES:
        info = torch.iinfo(dtype)
        inp = torch.tensor(
            [int(info.min), -(2**24) - 1, -1, 0, 1, 2**24 + 1, int(info.max)],
            dtype=torch.int64,
        )
        inp = inp.clamp(int(info.min), int(info.max)).to(dtype).to(flag_gems.device)

        ref_out = torch.ceil(inp.cpu())
        res_out = flag_gems.ceil_out(inp)
        out = torch.empty_like(inp)
        flag_gems.ceil_out(inp, out=out)

        assert res_out.dtype == dtype and out.dtype == dtype
        utils.gems_assert_equal(res_out, ref_out)
        utils.gems_assert_equal(out, ref_out)


@pytest.fixture
def ceil_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def traced():
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.empty((3, 5), device=flag_gems.device)
            out = torch.empty_like(x)
            flag_gems.ceil(x)
            flag_gems.ceil_out(x, out=out)
            flag_gems.ceil_(x)

    # Every entry point of the generic implementation serves a tensor through _ceil_tensor, and so
    # does a copy that hands its abstract inputs to it.
    _skip_unless_the_generic_implementation_is_reached(
        ("_ceil_tensor", "_ceil_tensor", "_ceil_tensor"), traced
    )

    def forbid_pointer(self):
        raise AssertionError("ceil tracing must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    previous = flag_gems.current_work_registrar
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["ceil", "ceil_", "ceil.out"])
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous


@pytest.mark.ceil
@pytest.mark.ceil_
@pytest.mark.ceil_out
@pytest.mark.parametrize("kind", ["fake", "functional_fake", "meta"])
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
@pytest.mark.parametrize("direct", [False, True])
def test_ceil_abstract_never_launches(
    ceil_registration, monkeypatch, kind, shape, direct
):
    from contextlib import ExitStack
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    def forbid_launch(*args, **kwargs):
        raise AssertionError("abstract ceil must not launch device code")

    module = import_module("flag_gems.ops.ceil")
    monkeypatch.setattr(module, "ceil_func", forbid_launch)
    monkeypatch.setattr(module, "fresh_zero_gradient", forbid_launch)
    with ExitStack() as stack:
        if kind != "meta":
            stack.enter_context(FakeTensorMode())
        if kind == "functional_fake":
            stack.enter_context(FunctionalTensorMode())
        x = torch.empty(shape, device="meta" if kind == "meta" else flag_gems.device)
        if len(shape) == 2:
            x = x.t()
        if kind == "functional_fake":
            assert isinstance(x, FunctionalTensor)
        out = torch.empty_like(x)
        actual = flag_gems.ceil(x) if direct else torch.ceil(x)
        assert actual.shape == x.shape
        assert actual.stride() == x.stride()
        assert actual.dtype == x.dtype
        assert actual.device == x.device
        assert actual.is_meta if kind == "meta" else is_fake(actual)
        returned = flag_gems.ceil_out(x, out=out) if direct else torch.ceil(x, out=out)
        assert returned is out
        returned = flag_gems.ceil_(x) if direct else x.ceil_()
        assert returned is x


@pytest.mark.ceil
@pytest.mark.parametrize("direct", [False, True])
def test_ceil_fake_backward_never_launches(ceil_registration, monkeypatch, direct):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode

    def forbid_launch(*args, **kwargs):
        raise AssertionError("fake backward must not enter the real zero-fill kernel")

    monkeypatch.setattr(
        import_module("flag_gems.ops.ceil"), "fresh_zero_gradient", forbid_launch
    )
    with FakeTensorMode():
        x = torch.empty((3, 5), device=flag_gems.device, requires_grad=True)
        result = flag_gems.ceil(x) if direct else torch.ceil(x)
        grad = torch.autograd.grad(result, x, torch.ones_like(result))[0]
        assert grad.shape == x.shape
        assert grad.device == x.device


@pytest.mark.ceil
@pytest.mark.ceil_
@pytest.mark.ceil_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_real_tensors_keep_triton(monkeypatch, dtype):
    import torch._refs

    def served():
        x = torch.randn((5, 7), device=flag_gems.device, dtype=dtype).t()
        out = torch.empty_like(x)
        flag_gems.ceil(x)
        flag_gems.ceil_out(x, out=out)
        flag_gems.ceil_(x)

    _skip_unless_the_generic_implementation_is_reached(
        ("ceil_func", "ceil_func", "ceil_func"), served
    )

    module = import_module("flag_gems.ops.ceil")
    x = torch.randn((5, 7), device=flag_gems.device, dtype=dtype).t()
    expected = torch.ceil(x)
    original = module.ceil_func
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    def forbid_reference(*args, **kwargs):
        raise AssertionError("real tensors must not use the abstract reference")

    monkeypatch.setattr(module, "ceil_func", record)
    monkeypatch.setattr(torch._refs, "ceil", forbid_reference)
    torch.testing.assert_close(flag_gems.ceil(x), expected, rtol=0, atol=0)
    out = torch.empty_like(x)
    assert flag_gems.ceil_out(x, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert flag_gems.ceil_(x) is x
    torch.testing.assert_close(x, expected, rtol=0, atol=0)
    assert len(calls) == 3


@pytest.mark.ceil
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_registered_compile(ceil_registration, backend, dtype):
    if backend == "inductor" and flag_gems.vendor_name != "nvidia":
        pytest.skip("Inductor CUDA regression")

    def fn(x):
        return torch.ceil(x) * 2

    compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
    for shape in [(3, 5), (5, 7)]:
        x = torch.randn(shape, device=flag_gems.device, dtype=dtype, requires_grad=True)
        expected = 2 * torch.ceil(x.detach().cpu()).to(x.device)
        actual = compiled(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.autograd.grad(actual, x, torch.ones_like(actual))[0]
        torch.testing.assert_close(grad, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.ceil
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA Inductor regression"
)
@pytest.mark.parametrize("cold_run", [0, 1])
def test_ceil_inductor_cold_initialization(tmp_path, cold_run):
    import os
    import subprocess
    import sys
    from pathlib import Path

    # Each parametrization starts a new interpreter with three empty caches.
    # Never delete the developer's shared Triton or Inductor caches.
    program = """
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import make_fx
import flag_gems

def forbid_pointer(self):
    raise AssertionError("cold compilation read FakeTensor.data_ptr()")
FakeTensor.data_ptr = forbid_pointer
x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
expected = torch.sin(x) + 1.0
flag_gems.enable()

# Exercise the same primitive sequence even on Torch versions whose Inductor
# initializer does not yet contain the torchao e8m0 pattern.
def pattern(x):
    return torch.clamp(torch.ceil(torch.log2(x)), min=-127, max=127)
make_fx(pattern, tracing_mode='fake')(x)

compiled = torch.compile(lambda x: torch.sin(x) + 1.0, dynamic=True, fullgraph=True)
actual = compiled(x)
torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
torch.cuda.synchronize()
"""
    env = os.environ.copy()
    source = str(Path(flag_gems.__file__).resolve().parent.parent)
    # Preserve an explicitly selected Triton installation in the parent path.
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    env["FLAGGEMS_CACHE_DIR"] = str(tmp_path / "flaggems")
    env["TRITON_CACHE_DIR"] = str(tmp_path / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path / "inductor")
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
