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

import importlib
import os
import random
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch
import triton

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_tensor_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_mul_fp8(shape, dtype):
    # Native CUDA has no fp8 mul kernel; the FlagGems kernel computes in
    # float32 and casts back, matching the native CPU fp8 multiply
    # bit-for-bit (e4m3fn overflow -> NaN, e5m2 overflow -> inf).
    if shape == () or shape == (1,):
        # Native CPU fp8 multiply has no kernel for 0-dim or 1-element
        # tensors either; skip the shapes the native reference rejects.
        pytest.skip("native CPU fp8 mul has no kernel for this shape")
    inp1 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )

    ref_out = (inp1.cpu().float() * inp2.cpu().float()).to(inp1.dtype)
    res_out = flag_gems.mul(inp1, inp2)

    # gems_assert_equal compares bitwise (atol=0, rtol=0), so this also
    # proves the fp32 intermediate reproduces the native fp8 result exactly.
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.mul
@pytest.mark.mul_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("layout", ["contiguous", "2d_transpose", "nd_permute"])
def test_mul_mthreads_fp8_overflow(dtype, layout):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("Mthreads FP32-to-FP8 saturation regression")
    high = torch.finfo(dtype).max
    a = torch.tensor([high, -high, float("nan"), -0.0, 0.0, 1.0, -1.0, 2.0])
    b = torch.tensor([2.0, 2.0, 0.5, 2.0, -2.0, -0.0, -1.0, 2.0])

    def arrange(values):
        values = values.repeat(4).to(dtype)
        if layout == "2d_transpose":
            return values.reshape(8, 4).t()
        if layout == "nd_permute":
            return values.reshape(2, 4, 4).permute(2, 0, 1)
        return values

    a, b = arrange(a), arrange(b)
    expected = (a.float() * b.float()).to(dtype).contiguous()
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)

    def assert_result(actual):
        actual = actual.cpu().contiguous()
        nan = torch.isnan(expected.float())
        utils.gems_assert_equal(torch.isnan(actual.float()), nan)
        utils.gems_assert_equal(
            actual.view(torch.uint8)[~nan], expected.view(torch.uint8)[~nan]
        )

    assert_result(flag_gems.mul(x, y))
    aliased = x.clone()
    assert flag_gems.mul_(aliased, y) is aliased
    assert_result(aliased)
    if layout == "contiguous":
        aliased = x.clone()
        lib = torch.library.Library("aten", "IMPL")
        previous_registrar = getattr(flag_gems, "current_work_registrar", None)
        try:
            flag_gems.only_enable(lib=lib, include=["mul_"])
            assert "mul_.Tensor" in flag_gems.current_work_registrar.get_all_keys()
            actual = torch.ops.aten.mul_.Tensor(aliased, y)
        finally:
            lib._destroy()
            flag_gems.current_work_registrar = previous_registrar
        assert actual is aliased
        assert_result(actual)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_tensor_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, True)

    ref_out = torch.mul(ref_inp1, inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_scalar_tensor(shape, scalar, dtype):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_mul_scalar_scalar(dtype):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random()))
        inp2 = float(np.float32(random.random()))
    else:
        inp1 = random.randint(0, 100)
        inp2 = random.randint(0, 100)

    ref_out = torch.mul(inp1, inp2)
    res_out = flag_gems.mul(inp1, inp2)

    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_mul_tensor_scalar_int(shape, dtype):
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = 3
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.mul(ref_inp1, inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_mul_tensor_scalar_int_float_scalar(shape, dtype):
    # int tensor x float scalar promotes to the default float dtype
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = 0.001
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.mul(ref_inp1, inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", [True, False, 2.0])
def test_mul_tensor_scalar_bool(shape, scalar):
    inp1 = torch.randint(0, 2, shape, dtype=torch.bool, device="cpu").to(
        flag_gems.device
    )
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.mul(ref_inp1, scalar)
    res_out = flag_gems.mul(inp1, scalar)

    if isinstance(scalar, bool):
        utils.gems_assert_equal(res_out, ref_out)
    else:
        # bool tensor x float scalar promotes to float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.mul
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_mul_scalar_scalar_float(shape):
    inp1 = float(np.float32(random.random()))
    inp2 = float(np.float32(random.random()))

    ref_out = torch.mul(inp1, inp2)
    res_out = flag_gems.mul(inp1, inp2)

    # scalar x scalar falls back to torch.tensor(A * B), which yields float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.mul_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_tensor_tensor_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.mul_(ref_inp2)
    res_out = flag_gems.mul_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_mul_fp8_(shape, dtype):
    # In-place fp8 multiply: the kernel computes in float32 and stores back
    # into the fp8 self tensor, matching the native CPU reference bitwise.
    if shape == () or shape == (1,):
        # Native CPU fp8 multiply has no kernel for 0-dim or 1-element
        # tensors either; skip the shapes the native reference rejects.
        pytest.skip("native CPU fp8 mul has no kernel for this shape")
    inp1 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )

    ref_out = (inp1.cpu().float() * inp2.cpu().float()).to(inp1.dtype)
    res_out = flag_gems.mul_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype == dtype
    # gems_assert_equal compares bitwise (atol=0, rtol=0).
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.mul_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), True)

    ref_out = ref_inp1.mul_(inp2)
    res_out = flag_gems.mul_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul_
@pytest.mark.parametrize("scalar", [0.001])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_tensor_scalar_inplace_tuning(dtype, scalar, monkeypatch):
    """Regression test for #6784.

    Autotuning (e.g. FlagTree cost-model mode) benchmarks the in-place kernel
    on the caller's buffer. Unless the aliased output is restored between
    trials, every trial multiplies that buffer again, so a small factor such as
    0.001 underflows to 0 and ``x.mul_(0.001)`` returns zeros. Force a fresh
    benchmark pass and check the in-place result stays exact.
    """
    libentry = importlib.import_module("flag_gems.utils.libentry")
    # EVAS handles wide integers locally and delegates floating-point mul_
    # to the common implementation. Force tuning on the kernel it launches.
    module = (
        "flag_gems.ops.mul"
        if flag_gems.vendor_name == "evas"
        else flag_gems.mul.__module__
    )
    mul_ops = importlib.import_module(module)

    inp = torch.randn((128, 257), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.mul_(scalar)

    # Ignore timings cached by earlier runs so the tuning pass really executes.
    monkeypatch.setattr(libentry.BenchmarkCache, "get", lambda self, config: None)
    with mul_ops.mul_scalar_kernel.fn.use_run_mode(
        libentry.LibTunerRunMode.FORCE_POLICY
    ):
        res_out = flag_gems.mul_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.mul_
def test_mul_contiguous_alias_expanded(tmp_path):
    vendor = flag_gems.vendor_name
    backend_sources = {
        "nvidia": "_nvidia/hopper/ops/mul.py",
        "mthreads": "_mthreads/ops/mul.py",
        "metax": "_metax/ops/mul.py",
    }
    if vendor not in backend_sources or (
        vendor == "nvidia" and torch.cuda.get_device_capability()[0] != 9
    ):
        pytest.skip("Requires the Hopper, Moore Threads, or MetaX mul launcher")

    # A new process and empty caches prevent other mul tests from warming the
    # contiguous fallback before this call.
    env = {
        **os.environ,
        "FLAGTUNE_INCLUDE": "mul",
        "USE_FLAGTUNE_COST_MODEL": "0",
        "FLAGGEMS_DB_URL": f"sqlite:///{tmp_path / 'tuning.db'}",
        "FLAGGEMS_CACHE_DIR": str(tmp_path / "gems"),
        "TRITON_CACHE_DIR": str(tmp_path / "triton"),
    }
    env.pop("USE_FLAGTUNE", None)
    package_root = str(Path(flag_gems.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (package_root, env.get("PYTHONPATH")) if path
    )
    script = textwrap.dedent("""
        import importlib
        import sys
        from pathlib import Path
        from unittest.mock import Mock, patch

        import torch

        import flag_gems
        from flag_gems.runtime.flagtune import TuningMode, resolve_tuning_mode
        from flag_gems.testing import assert_equal

        assert resolve_tuning_mode("mul") is TuningMode.EXPANDED
        assert resolve_tuning_mode("mul", supports_cost_model=True) is TuningMode.EXPANDED
        hopper = flag_gems.vendor_name == "nvidia"
        entry = flag_gems.mul if hopper else flag_gems.mul_
        backend = importlib.import_module(entry.__module__)
        assert Path(backend.__file__).as_posix().endswith(sys.argv[1])

        launchers = backend._REAL_LAUNCHERS
        launch = backend._launch_contiguous_tensor_tensor
        assert launchers[0] is launch
        observed_launch = Mock(wraps=launch)

        expected = torch.arange(1, 258, dtype=torch.float32, device="cpu") * 2
        x = torch.arange(1, 258, dtype=torch.float32, device=flag_gems.device)
        y = torch.full_like(x, 2)
        # The backend dispatches through the bound tuple. Observe its
        # contiguous entry without replacing the launcher's behavior.
        with patch.object(backend, "_REAL_LAUNCHERS", (observed_launch, *launchers[1:])):
            out = entry(x, y, out=x) if hopper else entry(x, y)

        observed_launch.assert_called_once()
        assert out is x
        assert_equal(out.cpu(), expected)
        assert_equal(y.cpu(), torch.full_like(expected, 2))
        """)
    result = subprocess.run(
        [sys.executable, "-c", script, backend_sources[vendor]],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.mul
@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((10, 1), (1, 5)),
        ((1, 5), (10, 1)),
        ((1048576, 1), (1, 32)),
        ((4096, 32, 128), (1, 1, 128)),
        ((3, 1, 5), (1, 4, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_broadcast_shape(shape_a, shape_b, dtype):
    inp1 = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    assert res_out.shape == ref_out.shape, (
        f"Shape mismatch: FlagGems produced {res_out.shape}, "
        f"expected {ref_out.shape}"
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_mul_complex_complex(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    # inp1: complex tensor
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    if flag_gems.vendor_name == "cambricon" and complex_dtype == torch.complex32:
        from .accuracy_utils import to_cpu

        res_out = to_cpu(res_out, ref_out)
        ref_out = ref_out.to(complex_dtype)
        torch.testing.assert_close(res_out, ref_out, atol=5e-3, rtol=2e-3)
    else:
        utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_mul_complex_float_tensor(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    # inp1: complex tensor
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    if complex_dtype == torch.complex64:
        float_dtype = torch.float32
    elif complex_dtype == torch.complex32:
        float_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported complex_dtype: {complex_dtype}")

    inp2 = torch.randn(shape, dtype=float_dtype, device=flag_gems.device)

    # mthreads torch.mul unsupport complex x float.
    if flag_gems.vendor_name == "mthreads":
        ref_inp1 = inp1.to("cpu")
        ref_inp2 = inp2.to("cpu")
    else:
        ref_inp1 = utils.to_reference(inp1, True)
        ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    if flag_gems.vendor_name == "mthreads":
        res_out = res_out.to("cpu")
        ref_out = ref_out.to(complex_dtype)
    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_mul_complex_int_tensor(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    # inp1: complex tensor
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = torch.randint(10, 20, shape, device=flag_gems.device)

    # mthreads torch.mul unsupport complex x int.
    if flag_gems.vendor_name == "mthreads":
        ref_inp1 = inp1.to("cpu")
        ref_inp2 = inp2.to("cpu")
    else:
        ref_inp1 = utils.to_reference(inp1, True)
        ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    if flag_gems.vendor_name == "mthreads":
        res_out = res_out.to("cpu")
        ref_out = ref_out.to(complex_dtype)
    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_mul_complex_int_scalar(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    # inp1: complex tensor
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = 3

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = inp2

    ref_out = torch.mul(ref_inp1, ref_inp2)
    res_out = flag_gems.mul(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, complex_dtype)


# Ascend coreDim and large-tensor regressions.
@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="This test is specific to Ascend NPU coreDim limit",
)
@pytest.mark.parametrize(
    "n_elements,description",
    [
        # Small tensor - baseline test
        (10240, "Small tensor (baseline)"),
        # Just below threshold: 65535 * 1024 - 1 = 67,107,839
        (67107839, "Just below coreDim threshold"),
        # Just above threshold: 65536 * 1024 = 67,108,864
        (67108864, "Just above coreDim threshold"),
        # From actual training error logs
        (141050 * 1024, "From device 0-3 error log (144,435,200)"),
        (169351 * 1024, "From device 8-11 error log (173,415,424)"),
        (310400 * 1024, "From device 4-7 error log (317,849,600)"),
        # Very large tensor - stress test
        # Note: This creates a ~4GB tensor (1G * 4 bytes), ensure device has enough memory
        pytest.param(
            1024 * 1024 * 1024,
            "Very large tensor (1G elements, 4GB)",
        ),
    ],
)
@pytest.mark.parametrize("scalar", [2.5, -1.5, 0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mul_large_tensor_scalar(n_elements, description, scalar, dtype):
    """Test mul operation with large tensors that trigger coreDim > 65535."""
    if n_elements == 1024 * 1024 * 1024:
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            pytest.skip("Requires an Ascend NPU with at least 8GB device memory")
        if npu.get_device_properties(0).total_memory < 8 * 1024**3:
            pytest.skip("Requires at least 8GB device memory")

    # Create large tensor
    inp = torch.randn(n_elements, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # Compute reference result
    ref_out = torch.mul(ref_inp, scalar)

    # Compute FlagGems result
    # This should not raise "coreDim can't be greater than UINT16_MAX" error
    res_out = flag_gems.mul(inp, scalar)

    # Verify correctness
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="This test is specific to Ascend NPU coreDim limit",
)
@pytest.mark.parametrize(
    "n_elements",
    [
        67108864,  # 65536 * 1024
        141050 * 1024,
        169351 * 1024,
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mul_large_tensor_scalar_dtypes(n_elements, dtype):
    """Test mul operation with large tensors across different dtypes."""
    if dtype == torch.bfloat16 and not flag_gems.runtime.device.support_bf16:
        pytest.skip("bfloat16 not supported on this device")

    inp = torch.randn(n_elements, dtype=dtype, device=flag_gems.device)
    scalar = 2.5
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mul(ref_inp, scalar)
    res_out = flag_gems.mul(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mul_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="This test is specific to Ascend NPU coreDim limit",
)
@pytest.mark.parametrize(
    "n_elements",
    [
        67108864,  # 65536 * 1024
        173415424,  # 169351 * 1024
    ],
)
@pytest.mark.parametrize("scalar", [2.0, -3.5])
def test_mul_large_tensor_scalar_inplace(n_elements, scalar):
    """Test inplace mul operation with large tensors."""
    inp = torch.randn(n_elements, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.mul_(scalar)
    res_out = flag_gems.mul_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend complex launch grid"
)
@pytest.mark.parametrize("runtime_meta", [False, True])
@pytest.mark.parametrize("n_elements", [2051, 65535 * 1024 + 1])
def test_mul_complex_grid_meta_review(monkeypatch, runtime_meta, n_elements):
    mul_ops = importlib.import_module(flag_gems.mul.__module__)
    assert "_ascend" in mul_ops.__name__
    monkeypatch.setattr(
        mul_ops, "_needs_runtime_meta_for_constexpr_tuple", lambda: runtime_meta
    )
    monkeypatch.setattr(mul_ops.torch_device_fn, "device", lambda device: nullcontext())
    launches = []

    class CaptureGrid:
        def __getitem__(self, grid):
            assert callable(grid)
            for block in (256, 512, 1024):
                expected = min(triton.cdiv(n_elements, block), 65535)
                assert grid({"BLOCK_SIZE": block}) == (expected,)

            def launch(*args, **kwargs):
                launches.append(True)

            return launch

    kernel_name = (
        "mul_complex_generic_nd_runtime_meta_kernel"
        if runtime_meta
        else "mul_complex_generic_nd_kernel"
    )
    monkeypatch.setattr(mul_ops, kernel_name, CaptureGrid())
    # Meta tensors test the real launcher above the cap without allocating GBs.
    output = torch.empty(n_elements, device="meta", dtype=torch.complex64)
    part = torch.empty(n_elements, device="meta")
    result = mul_ops._launch_complex_generic(
        part,
        part,
        part,
        part,
        output,
        (n_elements,),
        [(1,)] * 4,
        (2,),
        (2,),
        torch.complex64,
    )
    assert result is output
    assert launches == [True]


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend complex launch grid"
)
@pytest.mark.parametrize("block_size", [256, 512])
@pytest.mark.parametrize("runtime_meta", [False, True])
@pytest.mark.parametrize("n_elements", [2051, 262147])
def test_mul_complex_grid_stride_review(
    monkeypatch, block_size, runtime_meta, n_elements
):
    mul_ops = importlib.import_module(flag_gems.mul.__module__)
    monkeypatch.setattr(
        mul_ops, "_needs_runtime_meta_for_constexpr_tuple", lambda: runtime_meta
    )
    kernel_name = (
        "mul_complex_generic_nd_runtime_meta_kernel"
        if runtime_meta
        else "mul_complex_generic_nd_kernel"
    )
    kernel = getattr(mul_ops, kernel_name)
    while not isinstance(kernel, triton.runtime.JITFunction):
        kernel = kernel.fn
    launches = []

    class FixedTileKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                resolved = grid({"BLOCK_SIZE": block_size})
                assert resolved == (min(triton.cdiv(n_elements, block_size), 65535),)
                # Exercise multiple grid strides and the masked last tile with
                # both implementations, without requiring huge allocations.
                launches.append(resolved)
                return kernel[(3,)](*args, **kwargs, BLOCK_SIZE=block_size)

            return launch

    monkeypatch.setattr(mul_ops, kernel_name, FixedTileKernel())
    generator = torch.Generator().manual_seed(20261117)
    a_cpu = torch.randn((n_elements,), dtype=torch.complex64, generator=generator)
    b_cpu = torch.tensor([1.5 - 0.5j], dtype=torch.complex64)
    expected = a_cpu * b_cpu
    result = flag_gems.mul(a_cpu.to(flag_gems.device), b_cpu.to(flag_gems.device))
    torch.npu.synchronize()
    assert launches
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia" or triton.__version__ < "3.5",
    reason="Hopper tiled broadcast kernel requires triton >= 3.5",
)
@pytest.mark.parametrize("n_cols", [7, 96])
def test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2(
    monkeypatch, n_cols
):
    """The tiled broadcast kernel must not depend on a mutable triton global.

    Some downstream packages replace ``triton.next_power_of_2`` with an
    int-only implementation. The kernel evaluates next_power_of_2 on a
    ``tl.constexpr``, so a helper that only accepts ``int`` makes compilation
    fail. Here we install an int-only version (the one sglang uses) and assert
    the broadcast path still compiles and computes the right result.
    """
    hopper_mul = importlib.import_module(
        "flag_gems.runtime.backend._nvidia.hopper.ops.mul"
    )

    def _int_only_next_power_of_2(n):
        return 1 << (n - 1).bit_length() if n > 0 else 1

    monkeypatch.setattr(triton, "next_power_of_2", _int_only_next_power_of_2)

    rows = 262144
    inp1 = torch.randn((rows, 1), dtype=torch.float32, device=flag_gems.device)
    inp2 = torch.randn((1, n_cols), dtype=torch.float32, device=flag_gems.device)
    ref_out = utils.to_reference(inp1, True) * utils.to_reference(inp2, True)
    res_out = flag_gems.mul(inp1, inp2)

    assert res_out.shape == ref_out.shape, (
        f"Shape mismatch: FlagGems produced {res_out.shape}, "
        f"expected {ref_out.shape}"
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    # Guard against the fix silently losing the helper (e.g. helper removed but
    # call sites reverted): the module must own its constexpr-safe version.
    assert hasattr(hopper_mul, "_next_power_of_2")


@pytest.mark.mul
@pytest.mark.mul_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX FP8 2D kernel")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_mul_metax_fp8_broadcast_signed_zero(dtype, monkeypatch):
    backend = importlib.import_module(flag_gems.mul_.__module__)
    launch_2d = backend._REAL_LAUNCHERS[2]
    seen = []

    def tracked(*args, **kwargs):
        seen.append(True)
        return launch_2d(*args, **kwargs)

    monkeypatch.setattr(
        backend, "_REAL_LAUNCHERS", (*backend._REAL_LAUNCHERS[:2], tracked)
    )
    f8p1 = 0x38 if dtype is torch.float8_e4m3fn else 0x3C
    special = 0x7F if dtype is torch.float8_e4m3fn else 0x7C
    left_pattern = [0x00, 0x80, f8p1, f8p1 | 0x80, 0x01, 0x81, special, 0x7F]
    right_pattern = [f8p1 | 0x80, f8p1, 0x80, 0x00, 0x81, 0x01, 0x00, 0x80]
    if dtype is torch.float8_e5m2:
        # Include both infinite inputs and finite products outside E5M2 range.
        left_pattern += [0x7C, 0xFC, 0x7B, 0xFB]
        right_pattern += [0x3C, 0xBC, 0x40, 0xC0]
    left_codes = torch.tensor(left_pattern, dtype=torch.uint8)
    right_codes = torch.tensor(right_pattern, dtype=torch.uint8)
    rows, cols = 7, 17
    left_cpu = torch.full((rows, cols * 2), f8p1, dtype=torch.uint8)
    left_cpu[:, ::2] = left_codes[
        (torch.arange(rows)[:, None] + torch.arange(cols)) % left_codes.numel()
    ]
    right_cpu = (
        right_codes[torch.arange(cols) % right_codes.numel()].view(1, cols).view(dtype)
    )
    lhs32, rhs32 = left_cpu[:, ::2].view(dtype).float(), right_cpu.float()
    product = lhs32 * rhs32
    expected = product.to(dtype)
    if dtype is torch.float8_e5m2:
        assert (lhs32.isfinite() & rhs32.isfinite() & (product.abs() >= 61440)).any()
        assert product.isinf().any()

    def compare(actual):
        got = actual.cpu()
        wanted_nan = expected.float().isnan()
        utils.gems_assert_equal(got.float().isnan(), wanted_nan)
        # Equality of converted floats cannot distinguish +0 from -0.
        utils.gems_assert_equal(
            got.view(torch.uint8)[~wanted_nan], expected.view(torch.uint8)[~wanted_nan]
        )

    assert (expected.view(torch.uint8) == 0x80).any()
    left = left_cpu.view(dtype).to(flag_gems.device)
    right = right_cpu.to(flag_gems.device)
    view = left[:, ::2]
    compare(flag_gems.mul(view, right))
    compare(flag_gems.mul(right, view))
    out = torch.full_like(left_cpu, f8p1).view(dtype).to(flag_gems.device)
    out_view = out[:, ::2]
    assert flag_gems.mul(view, right, out=out_view) is out_view
    compare(out_view)
    assert flag_gems.mul_(view, right) is view
    compare(view)
    utils.gems_assert_equal(left.cpu().view(torch.uint8)[:, 1::2], left_cpu[:, 1::2])
    utils.gems_assert_equal(out.cpu().view(torch.uint8)[:, 1::2], left_cpu[:, 1::2])
    assert len(seen) == 4


@pytest.mark.mul
@pytest.mark.mul_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX FP8 scalar kernel")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("n", [1024, 1025])
def test_mul_metax_fp8_scalar_signed_zero(dtype, n, monkeypatch):
    backend = importlib.import_module(flag_gems.mul_.__module__)
    scalar_launcher = backend._REAL_LAUNCHERS[1]
    alias_calls = []

    def tracked(tensor, scalar, output, result_dtype):
        alias_calls.append(torch._C._is_alias_of(output, tensor))
        return scalar_launcher(tensor, scalar, output, result_dtype)

    contiguous, _, broadcast = backend._REAL_LAUNCHERS
    monkeypatch.setattr(backend, "_REAL_LAUNCHERS", (contiguous, tracked, broadcast))
    values = [0.0, -0.0, 0.5, -1.0, float("nan")]
    if dtype is torch.float8_e5m2:
        values += [57344.0, -57344.0, float("inf"), float("-inf")]
    pattern = torch.tensor(values, dtype=torch.float32)
    physical = ((n + 1023) // 1024) * 1024 + 1
    source = torch.full((physical,), 1.0, dtype=torch.float32)
    source[:n] = pattern[torch.arange(n) % pattern.numel()]
    source = source.to(dtype)

    for factor in (-1.5, 1):
        expected = (source[:n].float() * factor).to(dtype)
        nan = expected.float().isnan()
        bits = expected.view(torch.uint8)
        assert int(bits[0 if factor < 0 else 1]) == 0x80

        def compare(actual):
            actual = actual.cpu()
            utils.gems_assert_equal(actual.float().isnan(), nan)
            utils.gems_assert_equal(actual.view(torch.uint8)[~nan], bits[~nan])

        backing = source.to(flag_gems.device).clone()
        view = backing[:n]
        compare(flag_gems.mul(view, factor))
        compare(flag_gems.mul(factor, view))
        utils.gems_assert_equal(
            backing.cpu().view(torch.uint8), source.view(torch.uint8)
        )
        assert flag_gems.mul_(view, factor) is view
        compare(view)
        utils.gems_assert_equal(
            backing.cpu().view(torch.uint8)[n:], source.view(torch.uint8)[n:]
        )

    assert alias_calls == [False, False, True] * 2


@pytest.mark.mul
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX E5M2 mul kernels")
def test_mul_metax_e5m2_overflow_rounding(monkeypatch):
    backend = importlib.import_module(flag_gems.mul_.__module__)
    contiguous, scalar, broadcast = backend._REAL_LAUNCHERS
    calls = []

    def track(kind, launch):
        def tracked(*args, **kwargs):
            calls.append(kind)
            return launch(*args, **kwargs)

        return tracked

    monkeypatch.setattr(
        backend,
        "_REAL_LAUNCHERS",
        (track("contiguous", contiguous), track("scalar", scalar), broadcast),
    )
    dtype = torch.float8_e5m2

    # The finite values straddle the exact round-to-nearest-even overflow tie.
    midpoint = torch.tensor(61440.0, dtype=torch.float32)
    below = midpoint.nextafter(torch.tensor(0.0)).item()
    above = midpoint.nextafter(torch.tensor(float("inf"))).item()
    unit = torch.tensor([1.0, -1.0], dtype=dtype, device="cpu").to(flag_gems.device)
    for factor, code in ((below, 0x7B), (midpoint.item(), 0x7C), (above, 0x7C)):
        want = torch.tensor([code, code | 0x80], dtype=torch.uint8)
        utils.gems_assert_equal(
            (unit.cpu().float() * factor).to(dtype).view(torch.uint8), want
        )
        utils.gems_assert_equal(
            flag_gems.mul(unit, factor).cpu().view(torch.uint8), want
        )

    left = torch.tensor([0x7B, 0xFB, 0x7C, 0xFC, 0x00, 0x80, 0x7F], dtype=torch.uint8)
    right = torch.tensor([0x40, 0x40, 0x3C, 0x3C, 0xBC, 0x3C, 0x3C], dtype=torch.uint8)
    left, right = left.view(dtype), right.view(dtype)
    expected = (left.float() * right.float()).to(dtype)
    want_nan = expected.float().isnan()
    got = flag_gems.mul(left.to(flag_gems.device), right.to(flag_gems.device)).cpu()
    utils.gems_assert_equal(got.float().isnan(), want_nan)
    utils.gems_assert_equal(
        got.view(torch.uint8)[~want_nan], expected.view(torch.uint8)[~want_nan]
    )
    assert calls == ["scalar"] * 3 + ["contiguous"]


@pytest.mark.mul
@pytest.mark.skipif(
    flag_gems.vendor_name not in {"hygon", "mthreads"},
    reason="Covers the Hygon and Mthreads outer-broadcast kernels",
)
@pytest.mark.parametrize("n_cols", [17, 32])
def test_mul_outer_broadcast_survives_int_only_next_power_of_2(monkeypatch, n_cols):
    def int_only_next_power_of_2(n):
        return 1 << (n - 1).bit_length() if n > 0 else 1

    inp1 = torch.randn((1024, 1), dtype=torch.bfloat16, device=flag_gems.device)
    inp2 = torch.randn((1, n_cols), dtype=torch.bfloat16, device=flag_gems.device)
    expected = inp1.cpu() * inp2.cpu()

    monkeypatch.setattr(triton, "next_power_of_2", int_only_next_power_of_2)
    actual = flag_gems.mul(inp1, inp2)
    torch.testing.assert_close(actual.cpu(), expected)


# The fused backward is implemented for the NVIDIA general-operator path and is
# also specialized on the enflame backend.
_MUL_BACKWARD_UNSUPPORTED = pytest.mark.skipif(
    (flag_gems.vendor_name != "nvidia" or flag_gems.device != "cuda")
    and flag_gems.vendor_name != "enflame",
    reason="mul_backward is an NVIDIA general-operator implementation",
)

_MUL_BACKWARD_NVIDIA_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia" or flag_gems.device != "cuda",
    reason="mul.Tensor is registered with the Autograd fallthrough on NVIDIA alone",
)


@pytest.mark.mul
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_mul_wide_integer():
    x = torch.tensor([-(2**42) + 3, -1, 0, 2**37 + 5])
    y = torch.tensor([7, -5, 3, -9])
    actual = flag_gems.mul(x.to(flag_gems.device), y.to(flag_gems.device))
    utils.gems_assert_equal(actual, torch.mul(x, y))


def _run_mul_backward_case(input, other):
    res_input = input.detach().requires_grad_()
    res_other = other.detach().requires_grad_()
    ref_input = utils.to_reference(input.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_output = flag_gems.mul(res_input, res_other)
    ref_output = torch.mul(ref_input, ref_other)
    grad = torch.randn_like(res_output)
    res_grads = torch.autograd.grad(res_output, (res_input, res_other), grad)
    ref_grads = torch.autograd.grad(
        ref_output, (ref_input, ref_other), utils.to_reference(grad)
    )
    return res_input, res_other, grad, res_grads, ref_grads


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize("shape", [(64,), (8, 16), (2, 3, 4)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_basic(shape, dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    _, _, grad, res_grads, ref_grads = _run_mul_backward_case(input, other)
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype, reduce_dim=2)

    direct = flag_gems.mul_backward(grad, input, other)
    for result, reference in zip(direct, ref_grads):
        utils.gems_assert_close(result, reference, dtype, reduce_dim=2)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "input_shape,other_shape",
    [
        ((8, 7, 5), (5,)),
        ((8, 7, 5), (1, 7, 1)),
        ((1, 7, 5), (8, 1, 5)),
        ((), (8, 7)),
        ((8, 7), ()),
    ],
)
def test_mul_backward_broadcast(input_shape, other_shape, dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    input = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    _, _, _, res_grads, ref_grads = _run_mul_backward_case(input, other)
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype, reduce_dim=8)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_noncontiguous_and_selective(dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    input = torch.randn((8, 16), dtype=dtype, device=flag_gems.device).T
    other = torch.randn((8, 16), dtype=dtype, device=flag_gems.device).T
    res_input, res_other, grad, res_grads, ref_grads = _run_mul_backward_case(
        input, other
    )
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype, reduce_dim=2)

    direct = flag_gems.mul_backward(grad, res_input, res_other, (True, False))
    assert direct[1] is None
    utils.gems_assert_close(direct[0], ref_grads[0], dtype, reduce_dim=2)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize(
    "input_dtype,other_dtype",
    [(torch.float16, torch.float32), (torch.float32, torch.float16)],
)
def test_mul_backward_mixed_dtype(input_dtype, other_dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    input = torch.randn((64, 64), dtype=input_dtype, device=flag_gems.device)
    other = torch.randn((64, 64), dtype=other_dtype, device=flag_gems.device)
    _, _, _, res_grads, ref_grads = _run_mul_backward_case(input, other)
    utils.gems_assert_close(res_grads[0], ref_grads[0], input_dtype, reduce_dim=2)
    utils.gems_assert_close(res_grads[1], ref_grads[1], other_dtype, reduce_dim=2)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize(
    "input_shape,other_shape", [((32, 32), (32, 32)), ((8, 1), (1, 7))]
)
def test_mul_backward_complex(input_shape, other_shape):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "complex64 mul backward is unsupported on enflame: the fused kernel "
            "returns a wrong gradient for every element and the autograd call "
            "aborts the process"
        )
    input = utils.randn(input_shape, dtype=torch.complex64, device=flag_gems.device)
    other = utils.randn(other_shape, dtype=torch.complex64, device=flag_gems.device)
    _, _, _, res_grads, ref_grads = _run_mul_backward_case(input, other)
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, torch.complex64, reduce_dim=2)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_registered_dispatch(dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "aten mul is registered without an autograd fallthrough key on "
            "enflame, so torch.mul records the native MulBackward0 node "
            "instead of MulFunction; the fused kernel is covered by the "
            "flag_gems.mul / flag_gems.mul_backward cases"
        )
    input = torch.randn(
        (32, 32), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    other = torch.randn_like(input, requires_grad=True)
    grad = torch.randn_like(input)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["mul"])
        output = torch.mul(input, other)
        assert "MulFunction" in type(output.grad_fn).__name__
        grads = torch.autograd.grad(output, (input, other), grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(grads[0], grad * other, dtype, reduce_dim=2)
    utils.gems_assert_close(grads[1], grad * input, dtype, reduce_dim=2)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
@pytest.mark.parametrize("shape", [(64,), (8, 16)])
@pytest.mark.parametrize("number", [2, -0.5])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_number(shape, number, dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    # The tensor next to a number, on either side, has the gradient ATen gives.
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    for res_call, ref_call in (
        (lambda v: flag_gems.mul(v, number), lambda v: torch.mul(v, number)),
        (lambda v: flag_gems.mul(number, v), lambda v: torch.mul(number, v)),
    ):
        res_input = input.detach().requires_grad_()
        ref_input = utils.to_reference(input.detach()).requires_grad_()
        res_output = res_call(res_input)
        ref_output = ref_call(ref_input)
        res_grad = torch.autograd.grad(res_output, res_input, grad)[0]
        ref_grad = torch.autograd.grad(ref_output, ref_input, utils.to_reference(grad))[
            0
        ]
        utils.gems_assert_close(res_output, ref_output, dtype)
        utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
@pytest.mark.parametrize(
    "dtype, grad_dtype",
    [(torch.float32, torch.float32), (torch.complex64, torch.complex64)],
)
def test_mul_backward_number_complex(dtype, grad_dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    # The output gradient is complex; ATen gives a real tensor the real part of the gradient.
    input = utils.randn((64,), dtype=dtype, device=flag_gems.device)
    grad = utils.randn((64,), dtype=torch.complex64, device=flag_gems.device)

    for res_call, ref_call in (
        (lambda v: flag_gems.mul(v, 3j), lambda v: torch.mul(v, 3j)),
        (lambda v: flag_gems.mul(3j, v), lambda v: torch.mul(3j, v)),
    ):
        res_input = input.detach().requires_grad_()
        ref_input = utils.to_reference(input.detach()).requires_grad_()
        res_output = res_call(res_input)
        ref_output = ref_call(ref_input)
        res_grad = torch.autograd.grad(res_output, res_input, grad)[0]
        ref_grad = torch.autograd.grad(ref_output, ref_input, utils.to_reference(grad))[
            0
        ]
        utils.gems_assert_close(res_output, ref_output, torch.complex64)
        utils.gems_assert_close(res_grad, ref_grad, grad_dtype)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_number_registered_dispatch(dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    # The operator of PyTorch with FlagGems registered, a number on either side.
    input = torch.randn((64, 64), dtype=dtype, device=flag_gems.device).requires_grad_()
    grad = torch.randn_like(input)
    ref_input = utils.to_reference(input.detach()).requires_grad_()
    ref_grad_output = utils.to_reference(grad)
    calls = (
        lambda v: v * 2,
        lambda v: 2 * v,
        lambda v: torch.mul(v, 0.5),
    )
    ref_grads = [
        torch.autograd.grad(call(ref_input), ref_input, ref_grad_output)[0]
        for call in calls
    ]
    cpu_input = torch.randn((64, 64), dtype=dtype, requires_grad=True)
    ref_cpu_grad = torch.autograd.grad(
        cpu_input * 2, cpu_input, torch.ones_like(cpu_input)
    )[0]

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["mul"])
        for call, ref_grad in zip(calls, ref_grads):
            res_out = call(input)
            assert "MulNumberFunction" in type(res_out.grad_fn).__name__
            res_grad = torch.autograd.grad(res_out, input, grad)[0]
            utils.gems_assert_close(res_grad, ref_grad, dtype)
        # A CPU tensor has no FlagGems kernel and keeps the node of ATen.
        cpu_out = cpu_input * 2
        assert type(cpu_out.grad_fn).__name__ == "MulBackward0"
        cpu_grad = torch.autograd.grad(cpu_out, cpu_input, torch.ones_like(cpu_out))[0]
        utils.gems_assert_close(cpu_grad, ref_cpu_grad, dtype)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
def test_mul_backward_number_strided_gradient():
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    # The output gradient that comes back through a transpose is strided.
    inp = torch.randn((8, 16), dtype=torch.float16, device=flag_gems.device)

    def loss(v):
        return (v.t() * 10000).sum(dtype=torch.float32)

    res_inp = inp.detach().requires_grad_()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_grad = torch.autograd.grad(loss(res_inp), res_inp)[0]
    ref_grad = torch.autograd.grad(loss(ref_inp), ref_inp)[0]
    utils.gems_assert_close(res_grad, ref_grad, torch.float16, atol=0)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
def test_mul_backward_number_expanded_gradient():
    # An expanded output gradient, as the backward of a reduction gives it, takes
    # the broadcast path. The number was made a tensor of the dtype of the input
    # there first, and 1e-8 is zero as a half: the gradient was zero where ATen
    # gives 1e-4.
    inp = torch.randn((8, 16), dtype=torch.float16, device=flag_gems.device)
    number = 1e-8
    res_inp = inp.detach().requires_grad_()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_grad = torch.autograd.grad(
        res_inp * number,
        res_inp,
        torch.full((1, 1), 10000, dtype=torch.float16, device=flag_gems.device).expand(
            8, 16
        ),
    )[0]
    ref_grad = torch.autograd.grad(
        ref_inp * number,
        ref_inp,
        torch.full((8, 16), 10000, dtype=torch.float16, device=ref_inp.device),
    )[0]
    assert res_grad.abs().sum() > 0
    utils.gems_assert_close(res_grad, ref_grad, torch.float16, atol=0)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
@pytest.mark.parametrize(
    "dtype, grad_dtype, number",
    [
        (torch.float32, torch.float32, 2),
        (torch.float32, torch.complex64, 1 + 2j),
        (torch.complex64, torch.complex64, 2),
        (torch.complex64, torch.complex64, 1 + 2j),
    ],
)
def test_mul_backward_number_lazy_bits_on_the_gradient(dtype, grad_dtype, number):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    # A conjugate or negative view as the output gradient keeps its values in
    # the storage, which is what the kernels read.
    inp = utils.randn((64,), dtype=dtype, device=flag_gems.device)
    grad = utils.randn((64,), dtype=grad_dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_grad_plain = utils.to_reference(grad)

    for bits in ("conjugate", "negative", "both"):
        if "conjugate" in bits and not grad.is_complex():
            continue
        view, ref_view = grad, ref_grad_plain
        if "negative" in bits:
            view = torch._neg_view(view)
            ref_view = torch._neg_view(ref_view)
        if "conjugate" in bits:
            view = view.conj()
            ref_view = ref_view.conj()
        ref_grad = torch.autograd.grad(ref_inp * number, ref_inp, ref_view)[0]
        res_inp = inp.detach().requires_grad_()
        res_grad = torch.autograd.grad(flag_gems.mul(res_inp, number), res_inp, view)[0]
        # A dense tensor: its values do not depend on a consumer that resolves the bits.
        assert not res_grad.is_conj() and not res_grad.is_neg()
        utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.mul_backward
@_MUL_BACKWARD_NVIDIA_ONLY
@pytest.mark.parametrize("number", [2, 1 + 2j])
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_mul_backward_number_conjugated_gradient_registered(number, dtype):
    # With conj, _conj, resolve_conj and conj_physical of FlagGems registered, a
    # gradient that carries the conjugate bit must not be sent through them.
    inp = utils.randn((64,), dtype=dtype, device=flag_gems.device)
    grad = utils.randn((64,), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_view = utils.to_reference(grad).conj()
    ref_grad = torch.autograd.grad(ref_inp * number, ref_inp, ref_view)[0]
    # Made before the registration: conj of FlagGems materialises.
    view = grad.conj()
    assert view.is_conj()

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(
            lib=lib, include=["conj", "_conj", "resolve_conj", "conj_physical"]
        )
        res_inp = inp.detach().requires_grad_()
        res_grad = torch.autograd.grad(flag_gems.mul(res_inp, number), res_inp, view)[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert not res_grad.is_conj() and not res_grad.is_neg()
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.mul_backward
@_MUL_BACKWARD_UNSUPPORTED
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mul_backward_fused_kernel_count(dtype):
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("Triton backward suite; skipped under --ref=cpu")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "GCU profiler reports device_time_total==0 for every event, so this "
            "case cannot count mul_backward launches on enflame"
        )
    from torch.profiler import ProfilerActivity, profile

    input = torch.randn(
        (4096,), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    other = torch.randn_like(input, requires_grad=True)
    output = flag_gems.mul(input, other)
    grad = torch.randn_like(output)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(output, (input, other), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [(name, count) for name, count in launches if "mul_backward" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.mul
def test_mul_noncontiguous_scalar_allocates_one_output():
    module = importlib.import_module("flag_gems.ops.mul")
    source = torch.arange(35, dtype=torch.float32).reshape(5, 7).t()
    x = source.to(flag_gems.device)
    calls = []

    def allocate(a, b, out=None):
        calls.append((a.shape, b.shape))
        return module._real_output(a, b, out=out)

    actual = module.mul_broadcast_func(x, 2.0, real_output=allocate)
    assert len(calls) == 1
    utils.gems_assert_close(actual, source * 2, torch.float32, atol=1e-5)


@pytest.mark.mul
def test_mul_number_next_to_a_strided_half_tensor():
    # 1e-8 is zero as a half: ATen multiplies in float32 and rounds the product.
    base = (torch.arange(16, dtype=torch.float32).reshape(4, 4) + 4) * 3300
    base = base.to(torch.float16).to(flag_gems.device)
    number = 1e-8
    # The views are taken on the device: a copy to another dtype makes them dense.
    for inp in (base[:1].expand(4, 4), base.t(), base[:, ::2]):
        assert not inp.is_contiguous()
        reference = inp.cpu()

        res_out = flag_gems.mul(inp, number)
        utils.gems_assert_close(res_out, reference * number, torch.float16, atol=0)
        res_out = flag_gems.mul(number, inp)
        utils.gems_assert_close(res_out, reference * number, torch.float16, atol=0)


@pytest.mark.mul
def test_mul_runtime_layouts_and_strided_output():
    module = importlib.import_module("flag_gems.ops.mul")
    for n in range(17, 49):
        ref = torch.arange(n * 12, dtype=torch.float32).reshape(n, 3, 4)
        x = ref.to(flag_gems.device).permute(1, 0, 2)
        b = torch.ones((3, 1, 4), device=x.device) * 3
        backing = torch.full((3, n, 8), -777.0, device=x.device)
        out = backing[..., ::2]
        actual = module.mul_broadcast_func(x, b, out=out)
        assert actual is out
        utils.gems_assert_close(
            actual, ref.permute(1, 0, 2) * 3, torch.float32, atol=1e-5
        )
        utils.gems_assert_close(
            backing[..., 1::2], torch.full((3, n, 4), -777.0), torch.float32, atol=1e-5
        )


@pytest.mark.mul
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_AUDIT_LARGE_MEMORY") != "1",
    reason="requires an explicitly provisioned >2 GiB device allocation",
)
def test_mul_small_numel_wide_storage_span():
    # Three elements can overflow a signed int32 element address.
    x = torch.empty_strided(
        (3, 1), (2**30, 1), dtype=torch.uint8, device=flag_gems.device
    )
    x[0, 0], x[1, 0], x[2, 0] = 3, 5, 7
    y = torch.full((3, 1), 2, dtype=x.dtype, device=x.device)
    actual = flag_gems.mul(x, y)
    utils.gems_assert_equal(actual, torch.tensor([[6], [10], [14]], dtype=x.dtype))


@pytest.mark.mul
@pytest.mark.parametrize("shape", [(3, 34), (3, 5, 34)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float32, torch.complex64])
def test_mul_inplace_strided_broadcast_once(shape, dtype):
    base = (torch.arange(torch.Size(shape).numel()).reshape(shape) % 17 - 8).to(dtype)
    source = base.to(flag_gems.device)
    destination = source[..., ::2]
    weights = torch.full((1,) * (len(shape) - 1) + (17,), 2, dtype=dtype)
    weights_on_device = weights.to(flag_gems.device)
    cpu = base.clone()
    cpu[..., ::2].mul_(weights)
    result = flag_gems.mul_(destination, weights_on_device)
    assert result.data_ptr() == destination.data_ptr()
    utils.gems_assert_equal(source, cpu)


@pytest.mark.mul
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_AUDIT_LARGE_MEMORY") != "1",
    reason="requires an explicitly provisioned >2 GiB device allocation",
)
def test_mul_wide_nd_stride_after_narrow_layout():
    shape = (2, 3, 4)
    weights = torch.full((1, 3, 1), 2, dtype=torch.uint8, device=flag_gems.device)
    expected = torch.empty(shape, dtype=torch.uint8)
    expected[0].fill_(6)
    expected[1].fill_(14)

    for stride in (16, 2**31 + 1):
        x = torch.empty_strided(
            shape, (stride, 4, 1), dtype=torch.uint8, device=flag_gems.device
        )
        x[0].fill_(3)
        x[1].fill_(7)
        actual = flag_gems.mul(x, weights)
        utils.gems_assert_equal(actual, expected)


@pytest.fixture
def hopper_device():
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.major != 9
        or props.multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    return flag_gems.device


@pytest.mark.mul
def test_hopper_head_mul(hopper_device):
    from flag_gems.runtime.backend._nvidia.hopper.ops.mul import try_head_mul as fn

    d = hopper_device
    a = torch.randn(2049, 8, 128, device=d, dtype=torch.float32)
    b = torch.randn(2049, 1, 128, device=d, dtype=torch.float32)
    assert fn(a, b) is not None
    expected = utils.to_reference(a) * utils.to_reference(b)
    utils.gems_assert_equal(flag_gems.mul(a, b), expected)
    assert fn(a[:1], b[:1]) is None
    assert fn(a.requires_grad_(), b) is None
    u = torch.randn((16, 1025, 64), dtype=torch.float32, device=d).transpose(0, 1)
    w = torch.randn((1025, 1, 64), dtype=torch.float32, device=d)
    result = fn(u, w)
    if triton.__version__ == "3.6.0":
        expected = utils.to_reference(u) * utils.to_reference(w)
        utils.gems_assert_equal(result, expected)
        assert result.stride() == expected.stride()
    else:
        assert result is None
    assert fn(u[:, :, ::2], w[:, :, ::2]) is None


@pytest.mark.mul
def test_train_heads(hopper_device):
    if triton.__version__ != "3.6.0":
        pytest.skip("training specialization requires Triton 3.6")
    from flag_gems.runtime.backend._nvidia.hopper.ops.mul import try_train_head_mul

    for trans in (False, True):
        a = torch.randn(
            (16, 1025, 64) if trans else (1025, 16, 64), device=hopper_device
        )
        if trans:
            a = a.transpose(0, 1)
        w = torch.randn((1025, 1, 64), device=a.device)
        w = torch.nn.Parameter(w)
        assert try_train_head_mul(a[:1023], w[:1023]) is None
        for left, right in [(True, True), (False, True), (True, False)]:
            a.requires_grad_(left)
            w.requires_grad_(right)
            y = flag_gems.mul(a, w)
            ref_a, ref_w = utils.to_reference(a), utils.to_reference(w)
            ref = ref_a * ref_w
            params = [v for v in (a, w) if v.requires_grad]
            refs = [v for v in (ref_a, ref_w) if v.requires_grad]
            utils.gems_assert_equal(y, ref)
            g = torch.randn((1025, 16, 128), device=a.device)[:, :, ::2]
            for v, r in zip(
                torch.autograd.grad(y, params, g),
                torch.autograd.grad(ref, refs, utils.to_reference(g)),
            ):
                utils.gems_assert_close(v, r, torch.float32, reduce_dim=16)
