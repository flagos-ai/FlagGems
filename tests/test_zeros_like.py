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
import math
import types

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

device = flag_gems.device


@pytest.mark.zeros_like
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_zeros_like(shape, dtype):
    inp = torch.empty(size=shape, dtype=dtype, device=device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.zeros_like(ref_inp)

    res_out = flag_gems.zeros_like(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.zeros_like
def test_zeros_like_capped_grid_covers_all_tiles(monkeypatch):
    # The factory shares the zeros launcher; force several grid-stride rounds
    # and check that every element is written (Issue #8848).
    zeros_like_ops = importlib.import_module(flag_gems.zeros_like.__module__)
    kernel_module = importlib.import_module(zeros_like_ops.zeros_kernel.__module__)
    if kernel_module.__name__ != "flag_gems.ops.zeros":
        pytest.skip(f"{kernel_module.__name__} overrides the generic zeros launcher")
    monkeypatch.setattr(
        kernel_module,
        "get_codegen_config",
        lambda: types.SimpleNamespace(max_grid_size=(2, 1, 1)),
    )
    numel = 9 * 1024 + 257
    inp = torch.full((numel,), 7, dtype=torch.int8, device=flag_gems.device)
    out = flag_gems.zeros_like(inp)
    torch.testing.assert_close(
        out.cpu(), torch.zeros(numel, dtype=torch.int8), rtol=0, atol=0
    )


# Ascend coreDim and capped-grid regressions for zeros_like.
BLOCK_SIZE = 32768
CORE_DIM_LIMIT = 65535


@pytest.fixture
def zeros_like_ops():
    ops = importlib.import_module(flag_gems.zeros_like.__module__)
    assert "_ascend" in ops.__name__
    return ops


@pytest.fixture
def checked_zeros_like_launches(zeros_like_ops, monkeypatch):
    kernel = zeros_like_ops.zeros_kernel
    launches = []

    class CheckedKernel:
        def __getitem__(self, grid):
            def checked_grid(meta):
                resolved = grid(meta) if callable(grid) else grid
                assert 0 < math.prod(resolved) <= CORE_DIM_LIMIT
                launches.append((resolved, meta["BLOCK_SIZE"], meta["BLOCK_SIZE_SUB"]))
                return resolved

            return kernel[checked_grid]

    monkeypatch.setattr(zeros_like_ops, "zeros_kernel", CheckedKernel())
    return launches


@pytest.mark.zeros_like
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend zero kernel")
@pytest.mark.parametrize("logical_blocks", [65534, 65535, 65536, 131072])
def test_zeros_like_launch_core_dim_limit(zeros_like_ops, monkeypatch, logical_blocks):
    # Check launch planning without allocating a multi-GiB tensor.
    numel = logical_blocks * BLOCK_SIZE

    class MetadataOnlyTensor:
        device = torch.device(flag_gems.device)

        def numel(self):
            return numel

    tensor = MetadataOnlyTensor()
    launches = []

    class CaptureKernel:
        def __getitem__(self, grid):
            def capture(out, size, **meta):
                assert out is tensor and size == numel
                launches.append(grid(meta) if callable(grid) else grid)

            return capture

    monkeypatch.setattr(zeros_like_ops, "zeros_kernel", CaptureKernel())
    monkeypatch.setattr(zeros_like_ops.torch, "empty_like", lambda *a, **kw: tensor)
    result = zeros_like_ops.zeros_like(tensor, dtype=torch.bool)
    assert result is tensor
    assert launches
    for grid in launches:
        assert (
            0 < math.prod(grid) <= CORE_DIM_LIMIT
        ), f"zeros_like: numel={numel}, grid={grid}, coreDim must be <= {CORE_DIM_LIMIT}"


@pytest.mark.zeros_like
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend zero kernel")
def test_zeros_like_factory_capped_grid_exact(
    zeros_like_ops, checked_zeros_like_launches, monkeypatch
):
    # _zeros_grid resolves its cap from the zeros module shared by zeros_like.
    zeros_ops = importlib.import_module(flag_gems.zeros.__module__)
    monkeypatch.setattr(zeros_ops, "_MAX_CORE_DIM", 2)
    shape = (9 * BLOCK_SIZE + 17,)
    original_empty_like = torch.empty_like

    def poisoned_empty_like(*args, **kwargs):
        out = original_empty_like(*args, **kwargs)
        out.fill_(7)
        return out

    inp = torch.empty(shape, device=flag_gems.device, dtype=torch.float32)
    with monkeypatch.context() as patch:
        patch.setattr(zeros_like_ops.torch, "empty_like", poisoned_empty_like)
        result = flag_gems.zeros_like(inp, device=inp.device, dtype=inp.dtype)
    torch.npu.synchronize()
    assert result.device == inp.device
    torch.testing.assert_close(
        result.cpu(), torch.zeros(shape, dtype=inp.dtype), rtol=0, atol=0
    )
    assert checked_zeros_like_launches
    assert all(grid == (2,) for grid, _, _ in checked_zeros_like_launches)


@pytest.mark.zeros_like
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend zero kernel")
@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (0, 3, 4, 5)])
@pytest.mark.parametrize(
    "memory_format",
    [torch.preserve_format, torch.contiguous_format, torch.channels_last],
)
@pytest.mark.parametrize("target", ["same", "cpu"])
def test_zeros_like_ascend_review_options(
    zeros_like_ops, monkeypatch, shape, memory_format, target
):
    cpu_x = torch.empty(shape, memory_format=torch.channels_last)
    x = torch.empty_strided(shape, cpu_x.stride(), device=flag_gems.device)
    options = dict(
        dtype=torch.float16,
        layout=torch.strided,
        memory_format=memory_format,
        device=x.device if target == "same" else torch.device("cpu"),
        pin_memory=False,
    )
    ref = torch.zeros_like(cpu_x, **{**options, "device": "cpu"})
    if target == "cpu" or x.numel() == 0:

        class NoLaunch:
            def __getitem__(self, grid):
                pytest.fail(f"factory request must not launch an NPU kernel: {grid}")

        monkeypatch.setattr(zeros_like_ops, "zeros_kernel", NoLaunch())
    result = flag_gems.zeros_like(x, **options)
    torch.npu.synchronize()
    assert result.device == options["device"]
    assert result.stride() == ref.stride()
    torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)


@pytest.mark.zeros_like
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend zero kernel")
def test_zeros_like_compiled():
    from torch._higher_order_ops.triton_kernel_wrap import identify_mutated_tensors

    from flag_gems.runtime.backend._ascend.ops.zeros import zeros_kernel

    x = torch.linspace(-1.0, 1.0, 64, device=flag_gems.device).reshape(4, 16)
    ref = torch.zeros_like(x.cpu())

    # PyTorch 2.10's Triton mutation analysis requires all 6 kernel parameters
    # (including SHAPE and STRIDES) and must identify output_ptr as mutated.
    mutated = identify_mutated_tensors(
        zeros_kernel,
        {
            "output_ptr": x,
            "n_elements": x.numel(),
            "BLOCK_SIZE": 32768,
            "BLOCK_SIZE_SUB": 1024,
            "SHAPE": (),
            "STRIDES": (),
        },
        {},
    )
    assert mutated == ["output_ptr"]

    compiled = torch.compile(flag_gems.zeros_like, backend="aot_eager")
    for _ in range(3):
        scratch = x.clone()
        del scratch
        y = compiled(x)
        torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)
        del y

    yt = compiled(x.t())
    torch.testing.assert_close(yt.cpu(), torch.zeros_like(x.t().cpu()), rtol=0, atol=0)

    xe = torch.empty((0, 4), dtype=x.dtype, device=flag_gems.device)
    ye = compiled(xe)
    assert ye.shape == (0, 4) and ye.numel() == 0
