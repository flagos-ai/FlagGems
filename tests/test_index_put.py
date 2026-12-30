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

import ast
import importlib.util
import inspect
import math
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import flag_gems
from flag_gems.utils.indexing_kernels import (
    _check_kunlun_indices,
    _kernel_source,
    launch_index,
)

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

INDEX_PUT_SHAPE_ACC_FALSE = (
    ((2**28,), ((2**16,),), (2**16,), False),
    # M = 2**18 requires more than 65535 programs with BLOCK_SIZE0 = 2.
    ((2**19,), ((2**18,),), (2**18,), False),
    ((32, 32), ((8,), (8,)), (8,), False),
    ((32, 32), ((8,), (2, 8)), (8,), False),
    ((32, 32), ((2, 8),), (32,), False),
    ((512, 512, 512), ((128,), (128,), (128,)), (128,), False),
    ((512, 512, 512), ((2, 128), (128,), (128,)), (128,), False),
    ((512, 512, 512), ((2, 128),), (512,), False),
    (
        (64, 64, 64),
        (
            (2, 8),
            (2, 8),
        ),
        (2, 8, 64),
        False,
    ),
    ((100,), ((100,),), (100,), True),
    ((32, 32), ((32, 32),), (32, 32), True),
    ((16, 16, 4), ((16, 16, 4),), (16, 16, 4), True),
)

INDEX_PUT_SHAPE_ACC_TRUE = (
    ((2**28,), ((2**16,),), (2**16,), False),
    ((32, 32), ((8,), (8,)), (8,), False),
    ((512, 512, 512), ((128,), (128,), (128,)), (128,), False),
    ((64, 64, 64), ((2, 8), (2, 8), (2, 8)), (2, 8), False),
    ((32, 32), ((32, 32),), (32 * 32,), True),
)

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.index_put
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("op", [flag_gems.index_put_, flag_gems._index_put_impl_])
def test_index_put_large_grid_stride(op):
    generator = torch.Generator().manual_seed(7205)
    indices = torch.randperm(1 << 19, generator=generator)[:300_000]
    values = torch.randn((300_000, 8), generator=generator)
    inp = torch.zeros((1 << 19, 8), dtype=values.dtype)
    expected = inp.clone().index_put_((indices,), values)
    actual = inp.to(flag_gems.device)
    op(actual, [indices.to(flag_gems.device)], values.to(flag_gems.device))
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.index_put
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("op", [flag_gems.index_put_, flag_gems._index_put_impl_])
def test_index_put_empty_mask_and_negative_indices(op):
    inp = torch.arange(32, dtype=torch.float32).reshape(4, 8).t()
    actual = inp.to(flag_gems.device)
    mask = torch.zeros(inp.shape, dtype=torch.bool, device=flag_gems.device)
    scalar = torch.tensor(7.0, device=flag_gems.device)
    op(actual, [mask], scalar)
    utils.gems_assert_equal(actual.cpu(), inp)
    indices = torch.tensor([-8, -1, 2])
    values = torch.arange(12, dtype=inp.dtype).reshape(3, 4)
    expected = inp.clone().index_put_((indices,), values)
    op(actual, [indices.to(flag_gems.device)], values.to(flag_gems.device))
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.index_put
@pytest.mark.index_put_impl_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon ordered scatter")
@pytest.mark.parametrize("op", [flag_gems.index_put_, flag_gems._index_put_impl_])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_index_put_ordered_accumulation(op, dtype):
    generator = torch.Generator().manual_seed(7205)
    inp = torch.randn((32, 16), generator=generator).t().to(dtype)
    indices = torch.randint(-16, 16, (389,), generator=generator)
    values = torch.randn((32, 389), generator=generator).t().to(dtype)
    expected = inp.double().index_add_(0, indices % 16, values.double())
    device_indices = indices.to(flag_gems.device)
    device_values = values.to(flag_gems.device)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(dtype == torch.float32)
        results = []
        for _ in range(4):
            target = inp.to(flag_gems.device)
            op(target, [device_indices], device_values, True)
            results.append(target.cpu())
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
    for result in results[1:]:
        utils.gems_assert_equal(result, results[0])
    utils.gems_assert_close(results[0], expected, dtype)


@pytest.mark.index_put
@pytest.mark.index_put_impl_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon ordered scatter")
@pytest.mark.parametrize("op", [flag_gems.index_put_, flag_gems._index_put_impl_])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_index_put_ordered_bounds(op, dtype):
    x = torch.zeros(4, device=flag_gems.device, dtype=dtype)
    values = torch.ones(2, device=x.device, dtype=dtype)
    for invalid in (4, -5):
        index = torch.tensor([0, invalid], device=x.device)
        with pytest.raises(IndexError, match="out of bounds"):
            op(x, [index], values, True)
        utils.gems_assert_equal(x.cpu(), torch.zeros(4, dtype=dtype))
    op(x, [torch.tensor([-4, -1], device=x.device)], values, True)
    utils.gems_assert_equal(x.cpu(), torch.tensor([1, 0, 0, 1], dtype=dtype))


def gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool):
    """
    Generate indices for torch.index_put.
    This function supports multi-dimensional integer index shapes (e.g., (2, 8))
    when is_bool is False, and generates a single boolean mask tensor when
    is_bool is True. This is unlike gen_indices which is designed for
    torch.ops.aten.index that requires broadcastable indices.
    """
    indices = []

    if is_bool:
        mask_shape = indices_shape[0]
        mask = torch.randint(
            0, 2, size=mask_shape, dtype=torch.bool, device=flag_gems.device
        )
        return [mask]

    for i, shape in enumerate(indices_shape):
        # np.random.choice can accept tuple as size parameter
        index = np.random.choice(
            np.arange(input_shape[i]), size=shape, replace=accumulate
        )
        indices.append(torch.tensor(index, device=flag_gems.device))

    return indices


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.index_put
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_FALSE
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put_acc_false(input_shape, indices_shape, values_shape, is_bool, dtype):
    accumulate = False
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        if flag_gems.vendor_name == "tsingmicro":
            K = indices[0].to(device="cpu").sum().item()
        else:
            K = indices[0].sum().item()

        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp)
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values)
    ref_out = torch.index_put(ref_inp, ref_indices, ref_values, accumulate)
    out = flag_gems.index_put(inp, indices, values, accumulate)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.index_put
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_TRUE
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_put_acc_true(input_shape, indices_shape, values_shape, is_bool, dtype):
    utils.init_seed(0)

    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(24)
        torch.mlu.manual_seed_all(24)

    accumulate = True
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        if flag_gems.vendor_name == "tsingmicro":
            K = indices[0].to(device="cpu").sum().item()
        else:
            K = indices[0].sum().item()
        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp, upcast=True)
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values, upcast=True)
    ref_out = torch.index_put(ref_inp, ref_indices, ref_values, accumulate)
    out = flag_gems.index_put(inp, indices, values, accumulate)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.index_put_
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_FALSE
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put__acc_false(input_shape, indices_shape, values_shape, is_bool, dtype):
    accumulate = False
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        if flag_gems.vendor_name == "tsingmicro":
            K = indices[0].to(device="cpu").sum().item()
        else:
            K = indices[0].sum().item()
        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values)
    torch.index_put_(ref_inp, ref_indices, ref_values, accumulate)
    flag_gems.index_put_(inp, indices, values, accumulate)

    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.index_put_
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_TRUE
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_put__acc_true(input_shape, indices_shape, values_shape, is_bool, dtype):
    utils.init_seed(0)

    if flag_gems.vendor_name == "metax":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    if flag_gems.vendor_name == "mthreads":
        torch.manual_seed(0)
        torch.musa.manual_seed_all(0)

    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    accumulate = True
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        if flag_gems.vendor_name == "tsingmicro":
            K = indices[0].to(device="cpu").sum().item()
        else:
            K = indices[0].sum().item()
        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp, upcast=True).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values, upcast=True)
    torch.index_put_(ref_inp, ref_indices, ref_values, accumulate)
    flag_gems.index_put_(inp, indices, values, accumulate)

    # BUG #2820: This is a hack
    if flag_gems.vendor_name in ["cambricon", "sunrise"] and dtype == torch.float16:
        inp = utils.to_cpu(inp, ref_inp)
        ref_inp = ref_inp.to(dtype)
        torch.testing.assert_close(inp, ref_inp, atol=3e-3, rtol=3e-2)
    else:
        utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.index_put
@pytest.mark.parametrize("dtype", [torch.float32])
def test_index_put_error_all_none(dtype):
    inp = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    indices = [None, None]
    values = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)

    with pytest.raises(
        ValueError, match="At least one non-None index tensor is required"
    ):
        flag_gems.index_put(inp, indices, values, accumulate=False)


@pytest.mark.index_put_
@pytest.mark.parametrize("dtype", [torch.float32])
def test_index_put__error_all_none(dtype):
    inp = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    indices = [None, None]
    values = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)

    with pytest.raises(
        ValueError, match="At least one non-None index tensor is required"
    ):
        flag_gems.index_put_(inp, indices, values, accumulate=False)


# Format: (input_shape, indices_config)
# 0 in indices_config means a Tensor, 1 in indices_config means None
MIXED_INDEX_SHAPES = [
    ((1024, 1024), (0, 1)),
    ((1024, 1024), (1, 0)),
    ((32, 32, 32), (0, 0, 1)),
    ((32, 32, 32), (0, 1, 0)),
    ((32, 32, 32), (1, 0, 0)),
    ((64, 64, 64), (1, 0, 1)),
    ((12, 12, 12, 12), (1, 0, 0, 0)),
    ((12, 12, 12, 12), (0, 1, 0, 0)),
    ((16, 16, 16, 16), (1, 0, 0, 1)),
    ((16, 16, 16, 16), (0, 1, 1, 0)),
    ((8, 8, 8, 8), (0, 1, 1, 1)),
    ((8, 8, 8, 8), (1, 1, 0, 1)),
]


@pytest.mark.index_put
@pytest.mark.parametrize("input_shape, indices_config", MIXED_INDEX_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put_mixed_none_and_tensor(input_shape, indices_config, dtype):
    accumulate = False
    inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)

    tensor_dims = [
        input_shape[i] for i, is_none in enumerate(indices_config) if is_none == 0
    ]
    min_dim = min(tensor_dims)
    idx_len = random.randint(3, min(min_dim, 32))
    unique_pool = torch.randperm(min_dim, device=flag_gems.device)[:idx_len]

    indices, ref_indices = [], []
    for i, is_none in enumerate(indices_config):
        if is_none:
            indices.append(None)
            ref_indices.append(slice(None))
        else:
            indices.append(unique_pool)
            ref_indices.append(unique_pool.cpu())

    ref_inp = utils.to_reference(inp)
    # Kunlunxin native advanced indexing is incorrect when multiple tensor
    # indices are mixed with slices; when the reference runs on-device, compute
    # it on CPU and move the result back for comparison.
    use_cpu_ref = flag_gems.vendor_name == "kunlunxin" and ref_inp.device.type != "cpu"
    if use_cpu_ref:
        ref_inp = ref_inp.cpu()
    target_shape = ref_inp[tuple(ref_indices)].shape

    values = torch.randn(target_shape, dtype=dtype, device=flag_gems.device)
    ref_values = utils.to_reference(values)
    if use_cpu_ref:
        ref_values = ref_values.cpu()

    ref_out = ref_inp.clone()
    ref_out[tuple(ref_indices)] = ref_values
    if use_cpu_ref:
        ref_out = ref_out.to(flag_gems.device)

    out = flag_gems.index_put(inp, indices, values, accumulate)
    utils.gems_assert_close(out, ref_out, dtype)


# The next two tests guard against signed int32 address overflow in the kernel
# shared by `index_put_` and `_index_put_impl_`. `index * input_stride` for
# int32 indices can exceed 2**31 on large strided tensors and wrap before the
# pointer offset is formed, silently redirecting the store to a wrapped
# address. A `2**31`-element prefix guard contains those writes so the defect is
# observable instead of corrupting unrelated memory. See Issue #6411.

_INDEX_PUT_ENTRIES = ["index_put_", "_index_put_impl_"]


@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", _INDEX_PUT_ENTRIES)
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put__large_n_grid(op_name, accumulate):
    """Trailing tiles beyond grid.y=65535 must all receive their writes."""
    if flag_gems.device != "cuda":
        pytest.skip("requires CUDA-compatible memory accounting")
    # BLOCK_SIZE1 = 2048; this extent needs 65536 trailing tiles.
    width = 2048 * 65535 + 1
    if torch.cuda.mem_get_info()[0] < width * 4 + 2**30:
        pytest.skip("requires ~1.5 GiB of free memory")
    inp = torch.empty((1, width), device=flag_gems.device, dtype=torch.float32)
    inp.fill_(1)
    index = torch.tensor([0], dtype=torch.int64, device=inp.device)
    values = torch.tensor([[3.0]], dtype=inp.dtype, device=inp.device)
    values = values.expand(1, width)
    getattr(flag_gems, op_name)(inp, [index], values, accumulate)
    expected = 4.0 if accumulate else 3.0
    assert torch.all(inp == expected).item()


def _assert_index_put_grid(kernel, monkeypatch):
    step = next(
        node.value
        for node in kernel.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "step" for t in node.targets)
    )
    loop = next(node for node in kernel.body if isinstance(node, ast.For))
    assert "tl.num_programs(0)" in ast.unparse(step)
    assert ast.unparse(loop.iter) == "range(start, n, step)"

    # Call the real host planner using metadata-only tensors. Capture grid
    # and block at the kernel ABI instead of matching an inlined expression.
    module = importlib.import_module("flag_gems.utils.indexing_kernels")
    calls = []

    class CaptureKernel:
        def __getitem__(self, grid):
            def capture(*args, BLOCK):
                calls.append((grid, args[-1], BLOCK))

            return capture

    monkeypatch.setattr(module, "_index_kernel", lambda *args, **kw: CaptureKernel())
    monkeypatch.setattr(
        module, "torch_device_fn", SimpleNamespace(device=lambda _: nullcontext())
    )
    monkeypatch.setattr(module, "device", SimpleNamespace(vendor_name="nvidia"))
    base = torch.empty(1, device="meta")
    for n in (1, 256, 257, 65535 * 256, 65535 * 256 + 1):
        other = torch.empty(n, device="meta")
        index = torch.empty(n, dtype=torch.int64, device="meta")
        assert launch_index(base, (0,), [index], other, mode="put") is other
        assert calls[-1] == ((min((n + 255) // 256, 65535),), n, 256)


def test_index_put__logical_grid_is_capped_and_stride_covers_all_tiles(monkeypatch):
    """The logical-index kernel walks further tiles when its grid is capped."""
    module = ast.parse(_kernel_source(1, (0,), 1, "put", True))
    kernel = next(node for node in module.body if isinstance(node, ast.FunctionDef))
    _assert_index_put_grid(kernel, monkeypatch)


@pytest.mark.index_put_
def test_mthreads_index_put__generated_kernel_widens_offsets_and_caps_grid(monkeypatch):
    """Check #11114 on the actual MUSA route, now backed by the shared generator."""
    source_path = (
        Path(__file__).resolve().parents[1]
        / "src/flag_gems/runtime/backend/_mthreads/ops/index_put.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_mthreads_index_put_under_test", source_path
    )
    backend_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend_module)

    # Capture the launch metadata on a one-element CPU input; there is no need
    # to allocate a large tensor or launch a device kernel for this regression.
    common = importlib.import_module("flag_gems.ops.index_put")
    assert common.launch_index is launch_index
    calls = []
    default_wrap = inspect.signature(launch_index).parameters["negative"].default

    def capture(base, axes, indices, other, mode, negative=default_wrap):
        calls.append((base.ndim, tuple(axes), indices[0].ndim, mode, negative))

    monkeypatch.setattr(common, "launch_index", capture)
    inp = torch.zeros(1, device="cpu")
    index = torch.tensor([-1], dtype=torch.int32, device="cpu")
    assert backend_module.index_put_(inp, [index], torch.ones_like(inp)) is inp
    assert calls == [(1, (0,), 1, "put", True)]

    module = ast.parse(_kernel_source(*calls[0]))
    kernel = next(node for node in module.body if isinstance(node, ast.FunctionDef))
    kernel_src = ast.unparse(kernel)
    load = kernel_src.index("idx0 = tl.load(")
    widen = kernel_src.index(".to(tl.int64)", load)
    wrap = kernel_src.index("idx0 = tl.where(idx0 < 0, idx0 + size0, idx0)")
    offset = kernel_src.index("base_offset += idx0 * stride0")
    assert load < widen < wrap < offset
    _assert_index_put_grid(kernel, monkeypatch)


def _read_physical_rows_cpu(storage, guard, rows, stride, width):
    # Read small contiguous views of the physical backing, independently of
    # any advanced gather implementation or the operator's logical indexing.
    result = []
    for row in rows:
        offset = guard + row * stride
        view = storage.narrow(0, offset, width)
        assert view.storage_offset() == offset
        assert view.data_ptr() == storage.data_ptr() + offset * storage.element_size()
        result.append(view.cpu())
    return torch.stack(result)


def _assert_prefix_untouched(storage, guard):
    # Preserve the entire prefix check with bounded temporary storage.
    for offset in range(0, guard, 2**24):
        chunk = storage.narrow(0, offset, min(2**24, guard - offset))
        assert chunk.eq(17).all().item()


@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", _INDEX_PUT_ENTRIES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put__large_strided_offset(op_name, index_dtype, accumulate):
    """`index * stride` must not wrap in int32 on large strided tensors."""
    if flag_gems.device != "cuda":
        pytest.skip("requires CUDA-compatible memory accounting")

    guard = 2**31
    stride = 102400
    row = (guard + stride - 1) // stride
    size = guard + (row + 1) * stride + 1
    if torch.cuda.mem_get_info()[0] < size * 4 + 2**30:
        pytest.skip("requires the full backing allocation plus 1 GiB scratch")

    storage = torch.full((size,), 17, dtype=torch.float32, device=flag_gems.device)
    try:
        inp = storage[guard:].as_strided((row + 2, 1), (stride, 1))
        index = torch.tensor(
            [row - 1, row, row + 1], dtype=index_dtype, device=inp.device
        )
        values = torch.tensor([[1], [2], [3]], dtype=inp.dtype, device=inp.device)
        expected = values + 17 if accumulate else values

        # Kunlun native ATen does not preserve this large strided selection.
        # Keep the candidate checked on all devices using physical readback
        # and the independent, analytically known values. Other platforms
        # also retain the original same-device native control.
        if flag_gems.vendor_name != "kunlunxin":
            getattr(torch.ops.aten, op_name).default(inp, [index], values, accumulate)
            utils.gems_assert_equal(inp[index], utils.to_reference(expected))
            inp[index] = 17

        getattr(flag_gems, op_name)(inp, [index], values, accumulate)
        torch.cuda.synchronize()

        physical = _read_physical_rows_cpu(
            storage, guard, [row - 1, row, row + 1], stride, 1
        )
        utils.gems_assert_equal(physical, expected.cpu())
        # A wrapped int32 offset lands in the prefix guard; it must stay intact.
        _assert_prefix_untouched(storage, guard)
    finally:
        del storage


@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", _INDEX_PUT_ENTRIES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_index_put__bf16_strided_boundary(op_name, index_dtype):
    """A row whose tail crosses 2**31 must not redirect its wrapped writes."""
    if flag_gems.device != "cuda":
        pytest.skip("requires CUDA-compatible memory accounting")

    guard = 2**31
    stride = 294912
    width = 16 * 128 * 128
    rows = [7280, 7281, 7282, 7415, 9108]
    size = guard + rows[-1] * stride + width
    if torch.cuda.mem_get_info()[0] < size * 2 + 2**30:
        pytest.skip("requires ~10 GiB of free memory including the guard")

    storage = torch.full((size,), 17, dtype=torch.bfloat16, device=flag_gems.device)
    try:
        inp = storage[guard:].as_strided(
            (rows[-1] + 1, 16, 128, 128), (stride, 16384, 128, 1)
        )
        index = torch.tensor(rows, dtype=index_dtype, device=inp.device)
        # Non-contiguous index and values exercise independent offset paths.
        index = torch.stack((index, index), dim=1)[:, 0]
        values = torch.ones(
            (len(rows), 16, 128, 256), dtype=inp.dtype, device=inp.device
        )[..., ::2]

        if flag_gems.vendor_name != "kunlunxin":
            values.fill_(3)
            getattr(torch.ops.aten, op_name).default(inp, [index], values, False)
            utils.gems_assert_equal(inp[index], utils.to_reference(values))
            inp[index] = 17

        values.fill_(7)
        getattr(flag_gems, op_name)(inp, [index], values, False)
        torch.cuda.synchronize()

        physical = _read_physical_rows_cpu(storage, guard, rows, stride, width).view(
            values.shape
        )
        utils.gems_assert_equal(physical, values.cpu())
        _assert_prefix_untouched(storage, guard)
    finally:
        del storage


# #4020 / #4280: an index tensor holding a single element used to abort the
# Ascend MLIR pipeline. The generated kernel receives the index extent as a
# scalar argument, and triton specializes such an argument whose value is 1 into
# a compile-time constant, which collapsed the block mask into a constant mask.
# Two real workloads reach this: SGLang's Mamba cache-pool write
# `t[:, select_index] = z` on a rank-4 tensor, and its request-id to mamba-index
# mapping `mapping[select_index] = mamba_index_tensor` on a rank-1 tensor.
SINGLE_ELEMENT_INDEX_CASES = (
    ((8, 64, 1, 128), 1),
    ((4, 8, 16, 32), 1),
    ((4, 1, 16, 32), 1),
    ((2, 128, 1, 64), 1),
    ((1, 8, 16, 32), 1),
    ((256,), 0),
    ((4,), 0),
)


@pytest.mark.parametrize("input_shape, index_dim", SINGLE_ELEMENT_INDEX_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put__single_element_index(input_shape, index_dim, dtype):
    """An index tensor with one element must not break the generated kernel."""
    inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    index = torch.randint(0, input_shape[index_dim], (1,), device=flag_gems.device)
    values = torch.randn(
        input_shape[:index_dim] + (1,) + input_shape[index_dim + 1 :],
        dtype=dtype,
        device=flag_gems.device,
    )
    indices = [None] * len(input_shape)
    indices[index_dim] = index
    ref_slices = [slice(None)] * len(input_shape)
    # The independent CPU slice assignment avoids executing the same index
    # scatter in Ascend's native reference implementation.
    if flag_gems.vendor_name == "ascend":
        ref_slices[index_dim] = index.cpu()
        ref_inp = inp.cpu().clone()
        ref_values = values.cpu()
    else:
        ref_slices[index_dim] = utils.to_reference(index)
        # Clone when to_reference() returns the original tensor.
        ref_inp = utils.to_reference(inp).clone()
        ref_values = utils.to_reference(values)
    # the write SGLang performs, and what `aten::index_put_` receives for it
    ref_inp[tuple(ref_slices)] = ref_values
    flag_gems.index_put_(inp, indices, values, False)
    utils.gems_assert_close(inp, ref_inp, dtype)


INDEX_PUT_BACKWARD_CASES = [((1024, 64), 0), ((2048, 32), 0)]


@pytest.mark.index_put_backward
@pytest.mark.parametrize("shape, dim", INDEX_PUT_BACKWARD_CASES)
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put_backward(shape, dim, accumulate, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    index_len = shape[dim] // 2
    index = torch.randperm(index_len, device=flag_gems.device)
    values = torch.randn(
        (index_len, *shape[dim + 1 :]),
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=True,
    )

    res_out = flag_gems.index_put(inp, (index,), values, accumulate=accumulate)
    # Use an independent CPU reference for Ascend's backward comparison;
    # avoid relying on NPU-native autograd/repr during numerical validation.
    if flag_gems.vendor_name == "ascend":
        ref_index = index.cpu()
        ref_inp = inp.detach().cpu().double().requires_grad_()
        ref_values = values.detach().cpu().double().requires_grad_()
    else:
        ref_index = utils.to_reference(index, False)
        ref_inp = utils.to_reference(inp, True)
        ref_values = utils.to_reference(values, True)
    ref_out = torch.index_put(ref_inp, (ref_index,), ref_values, accumulate=accumulate)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = (
        out_grad.cpu().double()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(out_grad, True)
    )

    res_dinp, res_dval = torch.autograd.grad(res_out, (inp, values), out_grad)
    ref_dinp, ref_dval = torch.autograd.grad(
        ref_out, (ref_inp, ref_values), ref_out_grad
    )
    utils.gems_assert_close(res_dinp, ref_dinp, dtype)
    utils.gems_assert_close(res_dval, ref_dval, dtype)

    res_dinp_direct, res_dval_direct = flag_gems.index_put_backward(
        out_grad, (index,), shape, accumulate
    )
    utils.gems_assert_close(res_dinp_direct, ref_dinp, dtype)
    utils.gems_assert_close(res_dval_direct, ref_dval, dtype)


@pytest.mark.index_put_backward
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("requires_grad", [(True, False), (False, True)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put_backward_single_grad_operand(accumulate, requires_grad, dtype):
    inp = torch.randn((16, 32), device=flag_gems.device, dtype=dtype).requires_grad_(
        requires_grad[0]
    )
    values = torch.randn((4, 32), device=flag_gems.device, dtype=dtype).requires_grad_(
        requires_grad[1]
    )
    index = torch.tensor([1, 3, 6, 9], device=flag_gems.device)
    out = flag_gems.index_put(inp, (index,), values, accumulate=accumulate)
    grad = torch.randn_like(out)
    ref_inp = inp.detach().cpu().double().requires_grad_(requires_grad[0])
    ref_val = values.detach().cpu().double().requires_grad_(requires_grad[1])
    ref = torch.index_put(ref_inp, (index.cpu(),), ref_val, accumulate=accumulate)
    operand = inp if requires_grad[0] else values
    ref_operand = ref_inp if requires_grad[0] else ref_val
    (actual,) = torch.autograd.grad(out, operand, grad)
    (expected,) = torch.autograd.grad(ref, ref_operand, grad.cpu().double())
    utils.gems_assert_close(actual, expected, dtype)


@pytest.mark.index_put_backward
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "rows, value_shape",
    [
        ([1, -1, 1], (3, 4)),
        ([], (0, 4)),
        ([1, 4], (1, 4)),
        ([1, 4], ()),
        ([[1, 2], [2, 4]], (2, 2, 4)),
    ],
)
def test_index_put_row_backward_contract(rows, value_shape, accumulate, dtype):
    x_cpu = torch.arange(24, dtype=dtype).reshape(6, 4) / 8
    # Equal duplicate-row values make the overwrite forward unambiguous;
    # repeated indices still contribute separately to grad_values.
    v_cpu = torch.full(value_shape, 0.5, dtype=dtype)
    index_cpu = torch.tensor(rows, dtype=torch.int64)
    x = x_cpu.to(flag_gems.device).requires_grad_()
    v = v_cpu.to(flag_gems.device).requires_grad_()
    index = index_cpu.to(flag_gems.device)
    grad_cpu = torch.arange(24, dtype=dtype).reshape(6, 4) / 16
    grad = grad_cpu.to(flag_gems.device)
    a = x_cpu.double().requires_grad_()
    b = v_cpu.double().requires_grad_()
    ref = torch.index_put(a, (index_cpu,), b, accumulate)
    expected = torch.autograd.grad(ref, (a, b), grad_cpu.double())
    out = flag_gems.index_put(x, (index,), v, accumulate=accumulate)
    actual = torch.autograd.grad(out, (x, v), grad)
    utils.gems_assert_equal(out, ref.to(dtype))
    for result, gold in zip(actual, expected):
        utils.gems_assert_equal(result, gold.to(dtype))

    # The standalone helper returns the unreduced selection gradient.
    direct_dx, direct_dv = flag_gems.index_put_backward(
        grad, (index,), x.shape, accumulate
    )
    utils.gems_assert_equal(direct_dx, expected[0].to(dtype))
    utils.gems_assert_equal(direct_dv, grad_cpu[index_cpu])


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("width, count", [(3, 0), (3, 1), (3, 3), (4, 4)])
def test_index_put_boolean_coordinate_views(width, count):
    from flag_gems.utils.indexing_kernels import normalize_indices

    mask = torch.arange(2 * width).reshape(width, 2).T < count
    x = torch.zeros((2, width, 4), device=flag_gems.device)
    _, axes, coords, shape = normalize_indices(x, [mask.to(x.device)])
    assert axes == (0, 1)
    assert shape == (count, 4)
    for coord, ref in zip(coords, mask.nonzero(as_tuple=True)):
        utils.gems_assert_equal(coord.cpu(), ref)
        if x.device.type == "npu":
            assert coord.is_contiguous() and coord.storage_offset() == 0


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("kind", ["none", "mask", "separated"])
def test_index_put_checked_broadcast(kind, accumulate):
    inp = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    indices = {
        "none": [None, torch.tensor([-1, 0]), None],
        "mask": [torch.tensor([[True, False, True], [False, True, False]])],
        "separated": [torch.tensor([0, -1]), None, torch.tensor([1, 3])],
    }[kind]
    values = torch.tensor(7.0)
    expected = torch.ops.aten._index_put_impl_.default(
        inp.clone(), indices, values, accumulate, False
    )
    device_indices = [
        i.to(flag_gems.device) if i is not None else None for i in indices
    ]
    x = inp.to(flag_gems.device)
    v = values.to(flag_gems.device)
    result = flag_gems.index_put(x, device_indices, v, accumulate)
    utils.gems_assert_close(result, expected, expected.dtype, atol=0)
    utils.gems_assert_equal(x, inp)
    result = flag_gems._index_put_impl_(x, device_indices, v, accumulate, False)
    assert result is x
    utils.gems_assert_close(x, expected, expected.dtype, atol=0)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 5, 3), (2, 2, 3, 4)])
@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("scalar", [7.0, -1e20, float("nan"), float("inf"), -0.0])
def test_index_put_short_joint_scalar_accumulate(shape, duplicate, scalar):
    # Distinct joint tuples must not form a Cartesian product. Duplicate
    # tuples add twice, in order, even when multiplication by a count would
    # give a different rounded value or sign.
    source = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    source[(0,) * len(shape)] = 1e20
    source.flatten()[-2::2] = -0.0
    indices = [None] * len(shape)
    indices[0] = torch.tensor([0, 0 if duplicate else -1])
    indices[-1] = torch.tensor([0, 0 if duplicate else -1])
    v_cpu = torch.tensor(scalar, dtype=torch.float32)
    gold = torch.ops.aten._index_put_impl_.default(
        source.clone(), indices, v_cpu, True, False
    )
    dev = flag_gems.device
    ix = [i.to(dev) if i is not None else None for i in indices]
    x = source.to(dev)
    value = v_cpu.to(dev)
    actual = flag_gems.index_put(x, ix, value, accumulate=True)
    utils.gems_assert_equal(actual.cpu(), gold, equal_nan=True)
    utils.gems_assert_equal(x.cpu(), source, equal_nan=True)
    assert not torch._C._is_alias_of(actual, x)
    result = flag_gems._index_put_impl_(x, ix, value, True, False)
    assert result is x
    utils.gems_assert_equal(x.cpu(), gold, equal_nan=True)
    zero = gold == 0
    utils.gems_assert_equal(torch.signbit(x.cpu()[zero]), torch.signbit(gold[zero]))


@pytest.mark.index_put_
@pytest.mark.index_put
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize(
    "shape,mask_shape",
    [((2, 3, 4), (2, 3)), ((4, 3), (4,)), ((2, 0, 4), (2,)), ((3, 4), (3, 4))],
)
@pytest.mark.parametrize("pattern", ["empty", "alternating", "full"])
def test_ascend_scalar_mask_inplace_preserves_storage(
    accumulate, shape, mask_shape, pattern
):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend scalar-mask dense select regression")
    # Build a noncontiguous logical destination by selecting an independent
    # last axis, and check the adjacent storage slots remain untouched.
    storage = torch.arange(math.prod(shape) * 2, dtype=torch.float32).reshape(*shape, 2)
    raw = torch.arange(math.prod(mask_shape)).reshape(mask_shape)
    mask = (
        raw < 0
        if pattern == "empty"
        else raw >= 0 if pattern == "full" else raw % 2 == 0
    )
    scalar = torch.tensor(7.0)
    reference = storage.clone()
    reference[..., 1].index_put_((mask,), scalar, accumulate=accumulate)
    for name in ("index_put_", "_index_put_impl_"):
        dev_storage = storage.to(flag_gems.device)
        dev_dst = dev_storage[..., 1]
        ptr, strides = dev_dst.data_ptr(), dev_dst.stride()
        if name == "_index_put_impl_":
            result = flag_gems._index_put_impl_(
                dev_dst,
                [mask.to(dev_dst.device)],
                scalar.to(dev_dst.device),
                accumulate,
                False,
            )
        else:
            result = flag_gems.index_put_(
                dev_dst,
                [mask.to(dev_dst.device)],
                scalar.to(dev_dst.device),
                accumulate,
            )
        assert (
            result is dev_dst
            and dev_dst.data_ptr() == ptr
            and dev_dst.stride() == strides
        )
        utils.gems_assert_equal(dev_storage, reference)

    # The functional entry must also avoid scatter for a scalar prefix mask.
    original = storage.to(flag_gems.device)
    src = original[..., 1]
    expected = storage[..., 1].index_put((mask,), scalar, accumulate=accumulate)
    actual = flag_gems.index_put(
        src, [mask.to(src.device)], scalar.to(src.device), accumulate
    )
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(original, storage)
    assert actual.stride() == expected.stride()


@pytest.mark.index_put_
def test_index_put_duplicate_accumulate():
    idx = torch.tensor([1, -3, 3])
    values = torch.tensor([2.0, 4.0, 8.0])
    expected = torch.zeros(4).index_put_((idx,), values, accumulate=True)
    x = torch.zeros(4, device=flag_gems.device)
    actual = flag_gems.index_put_(
        x, (idx.to(flag_gems.device),), values.to(flag_gems.device), accumulate=True
    )
    assert actual is x
    utils.gems_assert_close(actual, expected, torch.float32, atol=1e-5)


@pytest.mark.index_put_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="XPU ordered slice schedule"
)
@pytest.mark.parametrize("op_name", _INDEX_PUT_ENTRIES)
@pytest.mark.parametrize("separated", [False, True])
def test_kunlun_index_put_ordered_duplicate_strided_slices(op_name, separated):
    backing = torch.arange(3 * 1031 * 10, dtype=torch.float32).reshape(3, 1031, 10) / 8
    base = backing[..., 1::2]
    dev_backing = backing.to(flag_gems.device)
    dest = dev_backing[..., 1::2]
    first = torch.tensor([[0], [0], [-1]])
    if separated:
        indices = [first, None, torch.tensor([[1, 1, -1]])]
        selected_shape = (3, 3, 1031)
    else:
        indices = [first, torch.tensor([[1, 1, -1]]), None]
        selected_shape = (3, 3, 5)
    values_backing = torch.empty((*selected_shape, 2), dtype=base.dtype)
    values_backing[..., 1] = (
        torch.arange(math.prod(selected_shape)).reshape(selected_shape) % 7 - 3
    ) / 8
    values = values_backing[..., 1]
    torch.ops.aten._index_put_impl_.default(base, indices, values, True, False)
    device_indices = [i.to(dest.device) if i is not None else None for i in indices]
    device_values = values_backing.to(dest.device)[..., 1]
    result = getattr(flag_gems, op_name)(dest, device_indices, device_values, True)
    assert result is dest
    utils.gems_assert_equal(dev_backing.cpu(), backing)


@pytest.mark.index_put_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="XPU last-write fast path"
)
def test_kunlun_index_put_empty_slice_no_fast_launch():
    import importlib

    backend = importlib.import_module(
        "flag_gems.runtime.backend._kunlunxin.ops.index_put_impl"
    )
    inp = torch.empty((3, 0), dtype=torch.float32)
    indices = [torch.tensor([0, 2])]
    values = torch.empty((2, 0), dtype=inp.dtype)
    assert not backend._can_use_last_write_rows(inp, indices, values, False)


@pytest.mark.index_put
def test_index_put_accepts_expanded_input_without_mutation():
    base = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    src = base.to(flag_gems.device).expand(3, 4)
    indices = torch.tensor([1])
    values = torch.full((1, 4), 7.0)
    expected = torch.index_put(base.expand(3, 4), [indices], values)
    actual = flag_gems.index_put(src, [indices.to(src.device)], values.to(src.device))
    utils.gems_assert_close(actual, expected, expected.dtype, atol=1e-5)
    utils.gems_assert_equal(src, base.expand(3, 4))


@pytest.mark.index_put
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend expanded short-row update"
)
@pytest.mark.parametrize(
    "shape,expand_axis", [((3, 4), 0), ((4, 3, 2), 2), ((5, 7), 1)]
)
@pytest.mark.parametrize("rows", [[-1], [0, -1], [0, 0]])
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_expanded_short_rows(shape, expand_axis, rows, accumulate):
    if not accumulate and len(set(rows)) != len(rows):
        # Repeated overwrite is only deterministic for equal payloads.
        # Use identical values to keep that contract fully defined.
        equal_values = True
    else:
        equal_values = False
    seed_shape = list(shape)
    seed_shape[expand_axis] = 1
    base = torch.arange(math.prod(seed_shape), dtype=torch.float32).reshape(seed_shape)
    src = base.expand(shape)
    indices = torch.tensor(rows)
    values = (
        torch.arange(len(rows) * math.prod(shape[1:]), dtype=torch.float32).reshape(
            (len(rows), *shape[1:])
        )
        - 3
    )
    if equal_values:
        values = values[:1].expand_as(values)
    expected = torch.index_put(src, [indices], values, accumulate)
    device_base = base.to(flag_gems.device)
    device_src = device_base.expand(shape)
    actual = flag_gems.index_put(
        device_src,
        [indices.to(device_src.device)],
        values.to(device_src.device),
        accumulate,
    )
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert not torch._C._is_alias_of(actual, device_src)
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(device_base.cpu(), base)


@pytest.mark.index_put
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend expanded short-row update"
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_expanded_short_row_autograd(accumulate):
    base = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    values = torch.tensor([[2.0, -1.0, 5.0, 3.0]], dtype=torch.float32)
    row = torch.tensor([-1])
    gold_base = base.double().requires_grad_()
    gold_values = values.double().requires_grad_()
    gold = torch.index_put(gold_base.expand(3, 4), [row], gold_values, accumulate)
    grad_out = torch.arange(12, dtype=torch.float64).reshape_as(gold) / 8
    ref_grads = torch.autograd.grad(gold, (gold_base, gold_values), grad_out)
    x = base.to(flag_gems.device).requires_grad_()
    v = values.to(flag_gems.device).requires_grad_()
    out = flag_gems.index_put(x.expand(3, 4), [row.to(x.device)], v, accumulate)
    grads = torch.autograd.grad(out, (x, v), grad_out.float().to(x.device))
    for got, ref in zip(grads, ref_grads):
        utils.gems_assert_equal(got.cpu(), ref.float())


@pytest.mark.index_put_
@pytest.mark.parametrize("operand", ["values", "indices"])
def test_index_put_overlap_guard_precedes_prepare(monkeypatch, operand):
    import importlib

    common = importlib.import_module("flag_gems.ops.index_put")
    inp = torch.arange(4, dtype=torch.int64)
    indices = [inp[:2] if operand == "indices" else torch.tensor([1, 2])]
    values = inp[:2] if operand == "values" else torch.tensor([7, 8])
    before = inp.clone()
    # ATen source requires rejection; the repaired host guard is tested below.

    def no_prepare(*args, **kwargs):
        pytest.fail("overlap must be rejected before normalization or launch")

    monkeypatch.setattr(common, "_prepare", no_prepare)
    with pytest.raises(RuntimeError, match="single memory location"):
        common.index_put_(inp, indices, values)
    utils.gems_assert_equal(inp, before)


@pytest.mark.index_put
@pytest.mark.parametrize(
    "shape,axis",
    [((3,), 0), ((4, 3), 0), ((5, 7), 1), ((4, 2, 3), 1)],
)
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_expanded_leading_bool_rows(shape, axis, count, accumulate):
    # Use a real leading boolean selection with exact values, including
    # empty selection and expanded stride-zero dimensions. The functional
    # result must always own independent dense storage.
    small = list(shape)
    small[axis] = 1
    cpu_base = torch.arange(math.prod(small), dtype=torch.float32).reshape(small)
    cpu_base.flatten()[0] = -0.0
    mask = torch.zeros(shape[0], dtype=torch.bool)
    if count:
        mask[0] = True
    if count == 2:
        mask[-1] = True
    values = (
        torch.arange(count * math.prod(shape[1:]), dtype=torch.float32).reshape(
            count, *shape[1:]
        )
        / 8
    )
    expected = torch.index_put(cpu_base.expand(shape), [mask], values, accumulate)
    backing = cpu_base.to(flag_gems.device)
    operand = backing.expand(shape)
    actual = flag_gems.index_put(
        operand, [mask.to(operand.device)], values.to(operand.device), accumulate
    )
    assert actual.shape == expected.shape and actual.stride() == expected.stride()
    assert not torch._C._is_alias_of(actual, operand)
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(backing.cpu(), cpu_base)
    utils.gems_assert_equal(torch.signbit(actual.cpu()), torch.signbit(expected))


@pytest.mark.index_put
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("prefix_mask", [False, True])
def test_index_put_boolean_normalized_once_public(monkeypatch, expanded, prefix_mask):
    import importlib

    common = importlib.import_module("flag_gems.ops.index_put")
    shape = (4, 3) if prefix_mask else (4,)
    cpu = (
        torch.tensor(1.0).expand(shape)
        if expanded
        else torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    )
    mask = torch.tensor([True, False, True, False])
    values = (
        torch.arange(6.0).reshape(2, 3) + 7 if prefix_mask else torch.tensor([7.0, 9.0])
    )
    expected = torch.ops.aten.index_put.default(cpu, [mask], values, False)
    original = common.normalize_indices
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(common, "normalize_indices", counted)
    direct_mask_hits = []
    if flag_gems.vendor_name == "nvidia":
        # The accepted CUDA full-mask kernel consumes the mask directly;
        # follow the public callable rather than assuming coordinate expansion.
        dispatch = importlib.import_module(flag_gems.index_put.__module__)
        assert dispatch.index_put is flag_gems.index_put
        original_full_mask = dispatch._index_put_full_mask

        def counted_full_mask(*args, **kwargs):
            result = original_full_mask(*args, **kwargs)
            direct_mask_hits.append(True)
            return result

        monkeypatch.setattr(dispatch, "_index_put_full_mask", counted_full_mask)
    elif flag_gems.vendor_name == "kunlunxin":
        # The runtime imports vendor ops through its selected module name
        # (e.g. _kunlunxin.ops), not necessarily the package-qualified alias.
        # Follow the public registered callable to the actual implementation.
        dispatch = importlib.import_module(flag_gems.index_put.__module__)
        vendor = importlib.import_module(dispatch._index_put_impl_.__module__)
        assert vendor._index_put_impl_ is dispatch._index_put_impl_
        original_blend = vendor._bool_blend

        def counted_blend(*args, **kwargs):
            result = original_blend(*args, **kwargs)
            if result is not None:
                direct_mask_hits.append(True)
            return result

        monkeypatch.setattr(vendor, "_bool_blend", counted_blend)
    inp = (
        torch.tensor(1.0, device=flag_gems.device).expand(shape)
        if expanded
        else cpu.to(flag_gems.device)
    )
    with _registered_dispatch("index_put"):
        assert "index_put" in flag_gems.current_work_registrar.get_all_keys()
        actual = torch.ops.aten.index_put.default(
            inp, [mask.to(flag_gems.device)], values.to(flag_gems.device), False
        )
    # Direct full-mask providers do not expand coordinates. Count exactly one
    # successful route, and require the correct CUDA eligibility for this fixture.
    assert len(calls) + len(direct_mask_hits) == 1
    if flag_gems.vendor_name == "nvidia":
        expected_counts = (1, 0) if expanded or prefix_mask else (0, 1)
        assert (len(calls), len(direct_mask_hits)) == expected_counts
    elif prefix_mask:
        assert len(calls) == 1 and not direct_mask_hits
    utils.gems_assert_close(actual, expected, expected.dtype, atol=1e-5)
    utils.gems_assert_equal(inp, cpu)


@pytest.mark.index_put_
def test_index_put_disjoint_values_shared_storage_public():
    expected = torch.arange(8, dtype=torch.float32)
    expected[:4].index_put_((torch.tensor([0, 2]),), expected[6:])
    storage = torch.arange(8, dtype=torch.float32, device=flag_gems.device)
    target = storage[:4]
    with _registered_dispatch("index_put_"):
        result = torch.ops.aten.index_put_.default(
            target, [torch.tensor([0, 2], device=flag_gems.device)], storage[6:], False
        )
    assert result is target
    utils.gems_assert_equal(storage, expected)


# #7205: an empty selection used to launch a zero-sized grid, which Ascend
# rejects (coreDim must not be 0). Both the bool-mask expansion and an empty
# integer index reach the same generated kernel.
@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", ["index_put", "index_put_"])
@pytest.mark.parametrize("case", ["bool_mask", "bool_mask_1d", "int_index"])
def test_index_put__empty_selection_noop(op_name, case):
    device = flag_gems.device
    if case == "bool_mask":
        inp = torch.ones((1, 1024), dtype=torch.float32, device=device)
        indices = [torch.zeros((1, 1024), dtype=torch.bool, device=device)]
        values = torch.tensor(0.0, dtype=torch.float32, device=device)
    elif case == "bool_mask_1d":
        inp = torch.ones((1024,), dtype=torch.float32, device=device)
        indices = [torch.zeros((1024,), dtype=torch.bool, device=device)]
        values = torch.tensor(0.0, dtype=torch.float32, device=device)
    else:
        inp = torch.ones((8, 4), dtype=torch.float32, device=device)
        indices = [torch.empty((0,), dtype=torch.int64, device=device)]
        values = torch.empty((0, 4), dtype=torch.float32, device=device)

    ref_inp = utils.to_reference(inp).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values)
    torch.index_put_(ref_inp, ref_indices, ref_values, False)

    out = getattr(flag_gems, op_name)(inp, indices, values, False)
    utils.gems_assert_close(out, ref_inp, torch.float32)


# #7205: negative indices are offsets from the end of the dimension, as in
# PyTorch; the generated kernel used to mask them out and silently skip the
# write.
@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", ["index_put", "index_put_"])
@pytest.mark.parametrize("input_shape", [(8, 4), (8,)])
def test_index_put__negative_index_wraps(op_name, input_shape):
    device = flag_gems.device
    inp = torch.zeros(input_shape, dtype=torch.float32, device=device)
    index = torch.tensor([-1, -3, 0], dtype=torch.int64, device=device)
    values = torch.ones((3,) + input_shape[1:], dtype=torch.float32, device=device)

    # Use the independent CPU reference for negative-index normalization on
    # Ascend; there is no need to run the same negative-index scatter in the
    # native reference implementation to check these exact expected values.
    if flag_gems.vendor_name == "ascend":
        ref_inp = inp.cpu().clone()
        ref_index, ref_values = index.cpu(), values.cpu()
    else:
        ref_inp = utils.to_reference(inp).clone()
        ref_index, ref_values = utils.to_reference(index), utils.to_reference(values)
    torch.index_put_(ref_inp, [ref_index], ref_values, False)

    out = getattr(flag_gems, op_name)(inp, [index], values, False)
    utils.gems_assert_close(out, ref_inp, torch.float32)


# #7205: half-precision accumulate atomics round on every addition and their
# order is unspecified, so duplicates drift from the reference and the result
# varies run to run. The kernel now accumulates in an fp32 buffer.
@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("op_name", ["index_put", "index_put_"])
@pytest.mark.parametrize(
    "dtype", [torch.float16] + ([torch.bfloat16] if utils.bf16_is_supported else [])
)
def test_index_put__half_accumulate_duplicates(op_name, dtype):
    device = flag_gems.device
    utils.init_seed(0)
    inp = torch.zeros((64, 128), dtype=dtype, device=device)
    index = torch.randint(0, 64, (4096,), device=device)
    values = torch.randn((4096, 128), dtype=dtype, device=device)

    ref_inp = utils.to_reference(inp, upcast=True).clone()
    ref_index = utils.to_reference(index)
    ref_values = utils.to_reference(values, upcast=True)
    torch.index_put_(ref_inp, [ref_index], ref_values, True)

    out = getattr(flag_gems, op_name)(inp, [index], values, True)
    utils.gems_assert_close(out, ref_inp, dtype)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.parametrize("size", [63, 100, 129])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_put_mask_overwrite_partial_tile(size, dtype):
    # Keep both interior and last-vector lanes live with distinct sources.
    x = torch.arange(size, dtype=dtype)
    mask = torch.arange(size) % 3 == 1
    mask[-2:] = True
    values = -torch.arange(1, int(mask.sum()) + 1, dtype=x.dtype)
    expected = torch.index_put(x, (mask,), values, False)
    dst = x.to(flag_gems.device).clone()
    indices = [mask.to(flag_gems.device)]
    src = values.to(flag_gems.device)
    actual = flag_gems.index_put(dst, indices, src, False)
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(dst.cpu(), x)
    result = flag_gems.index_put_(dst, indices, src, False)
    assert result is dst
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend row accumulate provider"
)
@pytest.mark.parametrize(
    "dtype", [torch.float16] + ([torch.bfloat16] if utils.bf16_is_supported else [])
)
@pytest.mark.parametrize("op_name", ["index_put", "index_put_"])
@pytest.mark.parametrize("rows", [[0, -1, 0, 2], [0, -1, 1, 2]])
def test_index_put_half_accumulate_row_broadcast(dtype, op_name, rows):
    base = torch.full((5, 24), 0.25, dtype=dtype, device="cpu")
    index = torch.tensor(rows, dtype=torch.int64, device="cpu")
    values = torch.tensor([128.0, 0.125, -128.0, 0.5], dtype=dtype, device="cpu")[
        :, None
    ]
    # Accumulate in fp32 and cast only after all repeated updates, as in the
    # public half index_put contract. Dyadic values make ordering irrelevant.
    expected = torch.index_put(base.float(), (index,), values.float(), True).to(dtype)
    dst = base.to(flag_gems.device).clone()
    actual = getattr(flag_gems, op_name)(
        dst, [index.to(flag_gems.device)], values.to(flag_gems.device), True
    )
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(dst.cpu(), expected if op_name == "index_put_" else base)
    assert (actual is dst) == (op_name == "index_put_")


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin eager bounds contract"
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bound", [1 << 24, 1 << 28])
def test_kunlun_integer_bounds_preserve_legal_edges(dtype, bound):
    # Only the eight valid indices reside on the device. Shape metadata is
    # sufficient for the guard; no destination storage or scatter is needed.
    base = torch.empty((bound,), dtype=torch.uint8, device="meta")
    index = torch.tensor(
        [-bound, -bound + 1, -1, 0, 1, bound - 8, bound - 2, bound - 1],
        dtype=dtype,
        device=flag_gems.device,
    )
    _check_kunlun_indices(base, (0,), [index], True)
    _check_kunlun_indices(base, (0,), [index[4:]], False)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend TensorView row-tile tail"
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("width,count", [(32, 7), (64, 8), (128, 31), (64, 33)])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_ascend_index_put_complete_row_tail(dtype, width, count, accumulate, broadcast):
    n = max(count + 1, 40)
    source = (torch.arange(n * width).reshape(n, width) % 17 - 8).to(dtype) / 8
    rows = torch.roll(torch.arange(count), shifts=3)
    rows[0] = -1
    # In overwrite mode indices are unique. In accumulate mode include a
    # negative/positive alias of the final row and use dyadic payloads.
    if accumulate:
        rows[-1] = n - 1
    values = ((torch.arange(count * width).reshape(count, width) % 11) - 5).to(
        dtype
    ) / 8
    if broadcast:
        values = values[:, :1]
    expected = torch.index_put(source.float(), (rows,), values.float(), accumulate).to(
        dtype
    )
    dev_rows = rows.to(flag_gems.device)
    dev_values = values.to(flag_gems.device)
    for name in ("index_put", "index_put_", "_index_put_impl_"):
        dst = source.to(flag_gems.device).clone()
        out = getattr(flag_gems, name)(dst, [dev_rows], dev_values, accumulate)
        utils.gems_assert_equal(out.cpu(), expected)
        utils.gems_assert_equal(dst.cpu(), source if name == "index_put" else expected)
        assert (out is dst) == (name != "index_put")


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend sub-granule ordered owner"
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4,), (5, 3), (4, 2, 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_ascend_index_put_narrow_owner_accumulate(dtype, shape, strided):
    n = math.prod(shape)
    source = ((torch.arange(n).reshape(shape) % 7) - 3).to(dtype) / 8
    source[0].fill_(-0.0)
    # Negative aliases repeat a real row. Index shape is not restricted to
    # one dimension; payload broadcasts across every trailing dimension.
    rows = torch.tensor([[1, 1 - shape[0], -1], [1, -1, 1 - shape[0]]])
    values = torch.tensor([[128.0, 0.125, 0.5], [-128.0, -0.25, 0.125]], dtype=dtype)
    values = values.reshape((*rows.shape, *((1,) * (len(shape) - 1))))
    expected = source.float().clone()
    prepared = values.expand((*rows.shape, *shape[1:])).reshape(-1, *shape[1:])
    for idx, value in zip(rows.flatten().tolist(), prepared):
        expected[idx] += value.float()
    expected = expected.to(dtype)

    dev_rows, dev_values = rows.to(flag_gems.device), values.to(flag_gems.device)
    for name in ("index_put", "index_put_", "_index_put_impl_"):
        if strided:
            storage = torch.full((*shape, 2), 23.0, dtype=dtype)
            storage[..., 1] = source
            backing = storage.to(flag_gems.device)
            dst = backing[..., 1]
        else:
            dst = source.to(flag_gems.device).clone()
        out = getattr(flag_gems, name)(dst, [dev_rows], dev_values, True)
        results = out.cpu()
        utils.gems_assert_equal(results, expected)
        utils.gems_assert_equal(torch.signbit(results[0]), torch.signbit(source[0]))
        utils.gems_assert_equal(dst.cpu(), source if name == "index_put" else expected)
        assert (out is dst) == (name != "index_put")
        if strided:
            storage[..., 1] = source if name == "index_put" else expected
            utils.gems_assert_equal(backing.cpu(), storage)
            if name == "index_put":
                assert not torch._C._is_alias_of(out, dst)


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend sub-granule ordered owner VJP"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_ascend_index_put_narrow_owner_vjp(dtype):
    x = (torch.arange(15).reshape(5, 3) % 7).to(dtype) / 8
    idx = torch.tensor([1, -4, -1, 1, 2])
    values = torch.tensor([[0.5], [1.0], [0.125], [-0.5], [0.25]], dtype=dtype)
    ref_x = x.double().requires_grad_()
    ref_values = values.double().requires_grad_()
    ref = torch.index_put(ref_x, [idx], ref_values, True)
    weight = torch.arange(15, dtype=dtype).reshape(5, 3) / 8
    expected = torch.autograd.grad(ref, (ref_x, ref_values), weight.double())
    dev_x = x.to(flag_gems.device).requires_grad_()
    dev_values = values.to(flag_gems.device).requires_grad_()
    actual = flag_gems.index_put(dev_x, [idx.to(flag_gems.device)], dev_values, True)
    gradients = torch.autograd.grad(
        actual, (dev_x, dev_values), weight.to(actual.device)
    )
    utils.gems_assert_equal(actual.cpu(), ref.detach().to(dtype))
    for result, reference in zip(gradients, expected):
        utils.gems_assert_equal(result.cpu(), reference.to(dtype))


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend scalar slice stores"
)
@pytest.mark.parametrize("shape,axis", [((3, 5), 1), ((2, 3, 4), 1), ((2, 4, 5, 3), 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("idt", [torch.int32, torch.int64])
def test_ascend_index_put_scalar_slices(shape, axis, dtype, idt, monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    select = provider._dense_scalar_axes_update
    calls = []

    def observe(*args, **kwargs):
        calls.append(args[3])
        return select(*args, **kwargs)

    monkeypatch.setattr(provider, "_dense_scalar_axes_update", observe)
    host = (torch.arange(math.prod(shape)).reshape(shape) % 23).to(dtype) / 8
    positions = torch.tensor([0, -1, 0, -shape[axis]], dtype=idt)
    index = positions[1::2]
    indices = [None] * len(shape)
    indices[axis] = index
    device_indices = [None] * len(shape)
    device_indices[axis] = positions.to(flag_gems.device)[1::2]
    scalar = torch.tensor(-3.25, dtype=dtype)
    reference = torch.ops.aten._index_put_impl_.default(
        host.double(), indices, scalar.double(), False, False
    )
    expected = host.clone()
    expected.select(axis, shape[axis] - 1).fill_(-3.25)
    expected.select(axis, 0).fill_(-3.25)
    utils.gems_assert_equal(reference, expected.double())
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        buf = torch.full((host.numel() + 2,), 17, dtype=dtype)
        buf[1:-1].copy_(host.flatten())
        storage = buf.to(flag_gems.device)
        view = storage[1:-1].view(shape)
        out = op(view, device_indices, scalar.to(view.device), False)
        assert (out is view) == (op is not flag_gems.index_put)
        utils.gems_assert_equal(out.cpu(), expected)
        if op is not flag_gems.index_put:
            buf[1:-1].copy_(expected.flatten())
        utils.gems_assert_equal(storage.cpu(), buf)
    assert calls == [(axis,)] * 3


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend scalar slice gradients"
)
@pytest.mark.parametrize("shape,axis", [((3, 5), 1), ((2, 3, 4), 1), ((2, 4, 5, 3), 2)])
def test_ascend_index_put_scalar_slice_vjp(shape, axis):
    x = (torch.arange(math.prod(shape)).reshape(shape) % 23).float() / 8
    w = (torch.arange(math.prod(shape)).reshape(shape) % 13 - 6).double() / 8
    ids = [None] * len(shape)
    ids[axis] = torch.tensor([-1, 0], device=flag_gems.device)
    inp = x.to(flag_gems.device).requires_grad_()
    value = torch.tensor(7.0, device=inp.device, requires_grad=True)
    result = flag_gems.index_put(inp, ids, value)
    dx, dv = torch.autograd.grad(result, (inp, value), w.float().to(inp.device))
    ref = x.double()
    grad = w.clone()
    for i in (0, shape[axis] - 1):
        ref.select(axis, i).fill_(7.0)
        grad.select(axis, i).zero_()
    utils.gems_assert_equal(result.cpu(), ref.float())
    utils.gems_assert_equal(inp.cpu(), x)
    utils.gems_assert_equal(dx.cpu(), grad.float())
    utils.gems_assert_equal(dv.cpu(), (w - grad).sum().float())


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend packed boolean mask accumulation"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,mode",
    [
        ((32, 32), "packed"),
        ((3, 11, 31), "packed"),
        ((5, 205), "packed"),
        ((64, 64), "packed"),
        ((1,), "full"),
        ((13, 9), "full"),
        ((7, 17), "scalar"),
        ((32, 32), "empty"),
        ((3, 5), "last"),
    ],
)
def test_ascend_index_put_mask_accumulate(shape, mode, dtype, monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    run = provider._full_mask_accumulate
    calls = []

    def observe(*args, **kwargs):
        out = run(*args, **kwargs)
        calls.append(kwargs.get("inplace", False))
        return out

    monkeypatch.setattr(provider, "_full_mask_accumulate", observe)
    pos = torch.arange(math.prod(shape)).reshape(shape)
    mask = (pos * 17 + 3) % 11 < 5
    mask.flatten()[0] = False
    mask.flatten()[-1] = True
    if mode == "full":
        mask.fill_(True)
    elif mode in ("empty", "last"):
        mask.fill_(False)
        if mode == "last":
            mask.flatten()[-1] = True
    source = ((pos % 29) - 14).to(dtype) / 8
    source.flatten()[0] = -0.0
    count = int(mask.sum())
    values = ((torch.arange(count) % 23) - 11).to(dtype) / 16
    if mode == "scalar":
        values = torch.tensor(-0.25, dtype=dtype)
    expected = torch.index_put(source.double(), [mask], values.double(), True)
    gold = source.double()
    gold[mask] += values.double()
    utils.gems_assert_equal(expected, gold)
    dmask = mask.to(flag_gems.device)
    dvalues = values.to(flag_gems.device)
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        buf = torch.full((source.numel() + 2,), 17, dtype=dtype)
        buf[1:-1].copy_(source.flatten())
        storage = buf.to(flag_gems.device)
        x = storage[1:-1].view(shape)
        result = op(x, [dmask], dvalues, True)
        utils.gems_assert_equal(result.cpu(), gold.to(dtype))
        utils.gems_assert_equal(torch.signbit(result.cpu()), torch.signbit(gold))
        assert (result is x) == (op is not flag_gems.index_put)
        if op is flag_gems.index_put:
            assert not torch._C._is_alias_of(result, x)
        else:
            buf[1:-1].copy_(gold.flatten())
        utils.gems_assert_equal(storage.cpu(), buf)
    assert calls == [False, True, True]


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend packed boolean mask VJP"
)
@pytest.mark.parametrize("scalar", [True, False])
def test_ascend_index_put_mask_accumulate_vjp(scalar):
    pos = torch.arange(9 * 13).reshape(9, 13)
    mask = (pos % 5) >= 3
    source = ((pos % 11) - 5).double() / 4
    w = ((pos % 13) - 6).double() / 16
    v = torch.arange(int(mask.sum())).double() / 8
    if scalar:
        v = torch.tensor(1.25, dtype=torch.float64)
    x = source.float().to(flag_gems.device).requires_grad_()
    values = v.float().to(flag_gems.device).requires_grad_()
    result = flag_gems.index_put(x, [mask.to(x.device)], values, True)
    dx, dv = torch.autograd.grad(result, (x, values), w.float().to(x.device))
    expected = torch.index_put(source, [mask], v, True)
    utils.gems_assert_equal(result.cpu(), expected.float())
    utils.gems_assert_equal(dx.cpu(), w.float())
    utils.gems_assert_equal(dv.cpu(), (w[mask].sum() if scalar else w[mask]).float())


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend nonleading-slice overwrite"
)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("index_kind", ["int32", "int64"])
def test_ascend_index_put_mixed_nonleading_slice(dtype, index_kind, monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    mixed = provider._mixed_overwrite
    calls = []

    def observe(*args, **kwargs):
        out = mixed(*args, **kwargs)
        calls.append(kwargs.get("inplace", False))
        return out

    monkeypatch.setattr(provider, "_mixed_overwrite", observe)
    generic = importlib.import_module("flag_gems.ops.index_put")
    original_launch = generic.launch_index

    def no_indirect_store(base, axes, tensors, other, mode="gather", negative=True):
        if mode in ("put", "put_scalar", "add", "add_scalar"):
            raise AssertionError(
                f"nonleading slice must not use {mode} indirect stores"
            )
        return original_launch(base, axes, tensors, other, mode=mode, negative=negative)

    monkeypatch.setattr(generic, "launch_index", no_indirect_store)
    source = torch.arange(8**4).reshape(8, 8, 8, 8).double() / 80
    rows = [0, 7, -2, 3, 1, -1]  # Includes a repeated positive/negative alias.
    index = torch.tensor(rows, dtype=getattr(torch, index_kind))
    values = torch.arange(6 * 8**3).reshape(8, 8, 6, 8).double() / 80
    expected = source.clone()
    for pos, row in enumerate(rows):
        expected[:, :, row, :] = values[:, :, pos, :]
    device_indices = (None, None, index.to(flag_gems.device), None)
    device_values = values.to(dtype).to(flag_gems.device)
    for name in ("index_put", "index_put_", "_index_put_impl_"):
        buf = torch.full((source.numel() + 2,), 23, dtype=torch.float64)
        buf[1:-1].copy_(source.flatten())
        storage = buf.to(dtype).to(flag_gems.device)
        dst = storage[1:-1].view(source.shape)
        result = getattr(flag_gems, name)(dst, device_indices, device_values, False)
        utils.gems_assert_close(result.cpu(), expected.to(dtype), dtype)
        utils.gems_assert_close(
            dst.cpu(),
            expected.to(dtype) if name != "index_put" else source.to(dtype),
            dtype,
        )
        assert (result is dst) == (name != "index_put")
        if name != "index_put":
            buf[1:-1].copy_(expected.flatten())
        utils.gems_assert_close(storage.cpu(), buf.to(dtype), dtype)
    assert calls == [False, True, True]


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend nonleading-slice overwrite VJP"
)
def test_ascend_index_put_mixed_nonleading_slice_vjp(monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    mixed = provider._mixed_overwrite
    calls = []

    def observe(*args, **kwargs):
        out = mixed(*args, **kwargs)
        calls.append(kwargs.get("inplace", False))
        return out

    monkeypatch.setattr(provider, "_mixed_overwrite", observe)
    source = torch.arange(8**4).reshape(8, 8, 8, 8).float() / 80
    index = torch.tensor([0, 7, -2])
    values = torch.arange(8 * 8 * 1 * 8).reshape(8, 8, 1, 8).float()
    values = values.expand(8, 8, 3, 8) / 80
    source_ref = source.detach().requires_grad_()
    values_ref = values.detach().requires_grad_()
    expected = source_ref.clone()
    expected[:, :, index, :] = values_ref
    weight = (torch.arange(source.numel()).reshape(source.shape) % 7 - 3).float() / 4
    gradients = torch.autograd.grad(expected, (source_ref, values_ref), weight)
    x = source.to(flag_gems.device).requires_grad_()
    v = values.to(x.device).requires_grad_()
    result = flag_gems.index_put(x, (None, None, index.to(x.device), None), v, False)
    actual = torch.autograd.grad(result, (x, v), weight.to(x.device))
    for got, want in zip(actual, gradients):
        utils.gems_assert_equal(got.cpu(), want)
    # Forward plus the backward's zero-values call for grad_input.
    assert calls == [False, False]


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend paired-coordinate overwrite"
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,row_values,col_values,value_shape,scalar",
    [
        # Last-write ordering, including a negative/positive alias.
        ((4, 5, 17), [0, -1, 2, 3, -2, 1, -1], [4, 3, 2, 1, 0, -1, 3], (17,), False),
        # Distinct payloads for the same coordinate across a signed alias.
        ((4, 5, 7), [0, 3, 2, -1], [4, 3, 2, 3], (4, 7), False),
        # Original issue shape: the last pair aliases indices 1 and 2.
        (
            (32, 32, 32),
            [31, -1, -1, 0, 12, 17, 31],
            [1, 1, 1, 31, 12, -15, 1],
            (1, 32),
            False,
        ),
        ((2, 3, 7), [0, 1, -1], [0, -1, 2], (), True),
        # Also exceed a block's coordinate positions on the original dtype.
        (
            (32, 32, 32),
            [i % 32 for i in range(72)],
            [(i * 7) % 32 for i in range(72)],
            (32,),
            False,
        ),
    ],
)
def test_ascend_index_put_paired_overwrite(
    shape, row_values, col_values, value_shape, scalar, dtype, monkeypatch
):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    mixed = provider._mixed_overwrite
    calls = []

    def observe(*args, **kwargs):
        calls.append(kwargs.get("inplace", False))
        return mixed(*args, **kwargs)

    monkeypatch.setattr(provider, "_mixed_overwrite", observe)
    source = ((torch.arange(math.prod(shape)).reshape(shape) % 19) - 9).to(dtype) / 8
    rows = torch.tensor(row_values, dtype=torch.int64)
    cols = torch.tensor(col_values, dtype=torch.int32)
    values = (torch.arange(math.prod(shape[1:]) * len(row_values)) % 13 - 6).to(
        dtype
    ) / 16
    if scalar:
        values = values[:1].view(())
    else:
        values = values[: math.prod(value_shape)].view(value_shape)
    expected = source.clone()
    expanded = values.expand(len(row_values), shape[-1])
    for pos, (row, col) in enumerate(zip(row_values, col_values)):
        expected[row, col] = expanded[pos]
    device_indices = (rows.to(flag_gems.device), cols.to(flag_gems.device), None)
    device_values = values.to(flag_gems.device)
    for name in ("index_put", "index_put_", "_index_put_impl_"):
        # One element of padding proves that in-place writes preserve the whole
        # backing storage, rather than recloning and losing the view.
        buf = torch.full((source.numel() + 2,), 23, dtype=dtype)
        buf[1:-1].copy_(source.flatten())
        storage = buf.to(flag_gems.device)
        dst = storage[1:-1].view(shape)
        result = getattr(flag_gems, name)(dst, device_indices, device_values, False)
        utils.gems_assert_equal(result.cpu(), expected)
        utils.gems_assert_equal(dst.cpu(), expected if name != "index_put" else source)
        assert (result is dst) == (name != "index_put")
        if name != "index_put":
            buf[1:-1].copy_(expected.flatten())
        utils.gems_assert_equal(storage.cpu(), buf)
    assert calls == [False, True, True]


@pytest.mark.index_put
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend mixed-axis overwrite"
)
@pytest.mark.parametrize("axes", [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("count", [7, 127, 128, 129])
def test_ascend_index_put_shared_coordinates(axes, count, monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    mixed = provider._mixed_overwrite
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return mixed(*args, **kwargs)

    monkeypatch.setattr(provider, "_mixed_overwrite", observe)
    source = torch.arange(7 * 9 * 11).reshape(7, 9, 11).to(torch.bfloat16)
    # Both axes use the same strided index tensor. Varying values distinguish
    # the last occurrence even across multiple reduction tiles.
    index = torch.arange(2 * count)[1::2] % 7
    device_index = torch.arange(2 * count).remainder(7).to(flag_gems.device)[1::2]
    indices = [device_index if d in axes else None for d in range(source.ndim)]
    basic = next(d for d in range(source.ndim) if d not in axes)
    updates = -torch.arange(1, count + 1, dtype=source.dtype)
    values = updates.view(1, count) if basic == 0 else updates.view(count, 1)
    expected = source.clone()
    for row, value in zip(index.tolist(), updates):
        key = tuple(row if d in axes else slice(None) for d in range(source.ndim))
        expected[key] = value
    actual = flag_gems.index_put(
        source.to(flag_gems.device), indices, values.to(flag_gems.device)
    )
    utils.gems_assert_equal(actual.cpu(), expected)
    assert calls == [True]


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend paired-coordinate overwrite VJP"
)
def test_ascend_index_put_paired_overwrite_vjp():
    rows = torch.tensor([0, -1, 2, 3, -2, 1, -1])
    cols = torch.tensor([4, 3, 2, 1, 0, -1, 3], dtype=torch.int32)
    source = torch.arange(4 * 5 * 7).reshape(4, 5, 7).double() / 16
    # Zero strides exercise row-based broadcasting as well as the scalar case.
    values = (torch.arange(7).double() / 8).view(7, 1)
    x = source.float().to(flag_gems.device).requires_grad_()
    v = values.float().to(x.device).requires_grad_()
    result = flag_gems.index_put(x, (rows.to(x.device), cols.to(x.device), None), v)
    weight = (torch.arange(source.numel()).reshape(source.shape) % 7 - 3).double() / 4
    actual = torch.autograd.grad(result, (x, v), weight.float().to(x.device))
    expected = torch.index_put(
        source.requires_grad_(), (rows, cols), values.requires_grad_()
    )
    gradients = torch.autograd.grad(expected, (source, values), weight)
    for got, want in zip(actual, gradients):
        utils.gems_assert_equal(got.cpu(), want.float())


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend ordered integer point additions"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,count,broadcast",
    [
        ((32, 32), 8, False),
        ((3, 17), 1, False),
        ((17, 63), 7, False),
        ((3, 9, 7), 16, True),
        ((64, 64), 32, True),
    ],
)
def test_ascend_index_put_point_accumulate(shape, count, broadcast, dtype, monkeypatch):
    provider = importlib.import_module(flag_gems.index_put.__module__)
    run = provider._point_accumulate
    calls = []

    def observe(*args, **kwargs):
        out = run(*args, **kwargs)
        calls.append(kwargs.get("inplace", False))
        return out

    monkeypatch.setattr(provider, "_point_accumulate", observe)
    source = ((torch.arange(math.prod(shape)) % 9) - 4).to(dtype).view(shape) / 8
    source.flatten()[0] = -0.0
    coords = []
    for axis, size in enumerate(shape):
        i = torch.arange(count) * (axis + 3) % size
        i[0::2] -= size
        i[0] = -1
        i[-1] = size - 1
        if broadcast:
            i = i[: count // 2].view(-1, 1) if axis == 0 else i[:2].view(1, 2)
        coords.append(i.to(torch.int32 if axis % 2 else torch.int64))
    values = ((torch.arange(count * 2)[1::2] % 11) - 5).to(dtype) / 16
    if broadcast:
        values = values[:2].view(1, 2)
    gold = source.double()
    expanded = torch.broadcast_tensors(*coords)
    updates = values.expand(expanded[0].shape)
    for offset, value in enumerate(updates.flatten()):
        position = tuple(int(i.flatten()[offset]) for i in expanded)
        gold[position] += value.double()
    ref = torch.index_put(
        source.double(), [i.long() for i in coords], values.double(), True
    )
    utils.gems_assert_equal(ref, gold)
    device_indices = [i.to(flag_gems.device) for i in coords]
    device_values = values.to(flag_gems.device)
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        buf = torch.full((source.numel() + 2,), -17, dtype=dtype)
        buf[1:-1].copy_(source.flatten())
        storage = buf.to(flag_gems.device)
        x = storage[1:-1].view(shape)
        result = op(x, device_indices, device_values, True)
        assert (result is x) == (op is not flag_gems.index_put)
        if op is flag_gems.index_put:
            assert not torch._C._is_alias_of(result, x)
        else:
            buf[1:-1].copy_(gold.flatten())
        utils.gems_assert_equal(result.cpu(), gold.to(dtype))
        utils.gems_assert_equal(torch.signbit(result.cpu()), torch.signbit(gold))
        utils.gems_assert_equal(storage.cpu(), buf)
    assert calls == [False, True, True]


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend ordered integer point VJP"
)
@pytest.mark.parametrize("scalar", [True, False])
def test_ascend_index_put_point_accumulate_vjp(scalar):
    a = torch.tensor([[-1], [0], [2]])
    b = torch.tensor([0, 3, -1])
    w = (torch.arange(15).reshape(3, 5).double() - 7) / 8
    values = torch.tensor(0.5) if scalar else torch.tensor([1.0, -2.0, 0.25])
    x = w.float().to(flag_gems.device).requires_grad_()
    v = values.to(x.device).requires_grad_()
    result = flag_gems.index_put(x, [a.to(x.device), b.to(x.device)], v, True)
    dx, dv = torch.autograd.grad(result, (x, v), w.float().to(x.device))
    expected = torch.index_put(w, [a, b], values.double(), True)
    utils.gems_assert_equal(result.cpu(), expected.float())
    utils.gems_assert_equal(dx.cpu(), w.float())
    utils.gems_assert_equal(dv.cpu(), w[a, b].sum_to_size(values.shape).float())


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("separated", [False, True])
def test_index_put_mixed_index_gradients(accumulate, separated):
    # Negative columns must wrap against the last dimension. Separated
    # indices also broadcast across both axes.
    if separated:
        shape = (3, 4, 5)
        indices = [torch.tensor([[0], [-1]]), None, torch.tensor([[1, -1]])]
        values = torch.tensor([[[2.0], [-3.0]]])
    else:
        shape = (3, 5)
        indices = [None, torch.tensor([1, -1])]
        values = torch.arange(6.0).reshape(3, 2)
    source = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    grad = source.flip(-1) + 1
    ref_x = source.double().requires_grad_()
    ref_v = values.double().requires_grad_()
    gold = torch.ops.aten.index_put.default(ref_x, indices, ref_v, accumulate)
    expected = torch.autograd.grad(gold, (ref_x, ref_v), grad.double())

    x = source.to(flag_gems.device).requires_grad_()
    v = values.to(x.device).requires_grad_()
    ids = [i.to(x.device) if i is not None else None for i in indices]
    out = flag_gems.index_put(x, ids, v, accumulate)
    actual = torch.autograd.grad(out, (x, v), grad.to(x.device))
    utils.gems_assert_equal(out.cpu(), gold.float())
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got.cpu(), ref.float())

    # The standalone API has no values shape, so it returns each selected
    # gradient before reducing the broadcast dimensions.
    dx, dv = flag_gems.index_put_backward(grad.to(x.device), ids, shape, accumulate)
    utils.gems_assert_equal(dx.cpu(), expected[0].float())
    utils.gems_assert_equal(dv.cpu(), torch.ops.aten.index.Tensor(grad, indices))


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("negative_target", [True, False])
@pytest.mark.parametrize("op_name", ["index_put", "index_put_", "_index_put_impl_"])
def test_index_put_negative_view(negative_target, op_name):
    # Set the negative bit on one operand at a time. Applying it to both
    # could hide a raw-pointer copy that missed both sign changes.
    source = torch.arange(1.0, 7.0).reshape(3, 2)
    values = torch.tensor([[20.0, 30.0]])
    index = torch.tensor([1])
    expected = torch.index_put(
        -source if negative_target else source,
        [index],
        values if negative_target else -values,
    )
    storage = source.to(flag_gems.device).clone()
    x = torch._neg_view(storage) if negative_target else storage
    v = values.to(x.device)
    if not negative_target:
        v = torch._neg_view(v)
    result = getattr(flag_gems, op_name)(x, [index.to(x.device)], v)
    if op_name == "index_put":
        assert not torch._C._is_alias_of(result, x)
        utils.gems_assert_equal(result.cpu(), expected)
        utils.gems_assert_equal(storage.cpu(), source)
    else:
        # Some backends copy the physical bytes of a lazy negative view to
        # CPU. Verify the view metadata and read through the underlying storage.
        assert result is x
        assert result.is_neg() == negative_target
        assert torch._C._is_alias_of(result, storage)
        assert result.shape == storage.shape and result.stride() == storage.stride()
        assert result.storage_offset() == storage.storage_offset()
        physical = storage.cpu()
        utils.gems_assert_equal(physical, -expected if negative_target else expected)
        logical = -torch._neg_view(result).cpu() if result.is_neg() else result.cpu()
        utils.gems_assert_equal(logical, expected)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_index_put_zero_extent_prefix_mask(dtype):
    x = torch.empty((2, 0, 3), device=flag_gems.device)
    mask = torch.empty((2, 0), dtype=dtype, device=x.device)
    v = torch.empty((0, 3), device=x.device)
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        out = op(x, [mask], v)
        assert out.shape == x.shape and out.stride() == x.stride()
        assert (out is x) == (op is not flag_gems.index_put)
        with pytest.raises(RuntimeError):
            op(x, [mask], torch.empty((2, 3), device=x.device))


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("op_name", ["index_put", "index_put_", "_index_put_impl_"])
def test_index_put_two_row_updates_preserve_precision_and_layout(
    dtype, transposed, op_name
):
    # Two narrow-precision stores lose the original 0.25. The correct
    # updated row is 32.25, exactly representable even in bfloat16.
    source = torch.arange(80).reshape(5, 16).to(dtype) / 8
    source[0].fill_(0.25)
    index = torch.tensor([0, 0])
    values = torch.tensor([[4096.0], [-4064.0]], dtype=dtype)
    # Transfer a contiguous base. A transfer or clone after the transpose
    # can materialize a contiguous tensor before index_put even sees it.
    base = source.t().contiguous() if transposed else source
    device_base = base.to(flag_gems.device, copy=True)
    x = device_base.t() if transposed else device_base
    ref = base.t() if transposed else base
    stride, ptr = x.stride(), x.data_ptr()
    assert stride == ref.stride()
    expected = torch.index_put(ref.float(), [index], values.float(), True).to(dtype)

    result = getattr(flag_gems, op_name)(
        x, [index.to(x.device)], values.to(x.device), True
    )
    if op_name == "index_put":
        assert not torch._C._is_alias_of(result, x)
        assert result.stride() == expected.stride()
        utils.gems_assert_equal(x.cpu(), ref)
    else:
        assert result is x
        assert result.data_ptr() == ptr and result.stride() == stride
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.index_put_
@pytest.mark.index_put_impl_
def test_index_put_scalar_mask_overlap(monkeypatch):
    source = torch.tensor([True, False, True, False])
    value = torch.tensor(False, device="cpu")
    expected = source.clone()
    expected[:-1].masked_fill_(expected[:-1], False)
    for op in (flag_gems.index_put_, flag_gems._index_put_impl_):
        storage = source.to(flag_gems.device).clone()
        x = storage[:-1]
        with pytest.raises(RuntimeError, match="single memory location"):
            op(x, [storage[1:]], value)
        utils.gems_assert_equal(storage.cpu(), source)
        result = op(x, [x], value)
        assert result is x
        utils.gems_assert_equal(storage.cpu(), expected)

    # Observe the registered provider, so a native ATen call cannot satisfy
    # the same numerical assertion without executing FlagGems.
    provider = importlib.import_module(flag_gems._index_put_impl_.__module__)
    messages = []
    monkeypatch.setattr(
        provider.logger, "debug", lambda msg, *a, **kw: messages.append(msg)
    )
    x = source.to(flag_gems.device).clone()
    with _registered_dispatch("_index_put_impl_"):
        result = torch.ops.aten._index_put_impl_.default(x, [x], value, False, False)
    assert result is x
    assert any("_INDEX_PUT_IMPL_" in message for message in messages)
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.index_put
@pytest.mark.index_put_backward
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_index_put_nonleading_mask_gradient(dtype):
    source = torch.zeros(3, 5, device=flag_gems.device, requires_grad=True)
    mask = torch.tensor([1, 0, 1, 0, 0], device=source.device, dtype=dtype)
    value = torch.tensor(2.0, device=source.device, requires_grad=True)
    grad = torch.arange(1.0, 16.0).reshape(3, 5)
    out = flag_gems.index_put(source, [None, mask], value)
    dx, dv = torch.autograd.grad(out, (source, value), grad.to(source.device))
    expected = grad.clone()
    expected[:, [0, 2]] = 0
    utils.gems_assert_equal(dx.cpu(), expected)
    utils.gems_assert_equal(dv.cpu(), torch.tensor(42.0))


@pytest.mark.index_put
@pytest.mark.index_put_
def test_index_put_broadcast_accumulation_workspace(monkeypatch):
    # Exercise the real planner without allocating a multi-GiB broadcast.
    common = importlib.import_module("flag_gems.ops.index_put")
    source = torch.empty((8, 4096), device="meta", dtype=torch.float16)
    index = torch.empty(2**18, device="meta", dtype=torch.int64)
    scalar = torch.empty((), device="meta", dtype=source.dtype)
    calls = []

    def observe(base, axes, tensors, other, mode="gather", negative=True):
        if mode == "add":
            calls.append((base.dtype, other.dtype, other.shape, other.stride()))
        return other

    monkeypatch.setattr(common, "launch_index", observe)
    monkeypatch.setattr(
        importlib.import_module(launch_index.__module__), "launch_index", observe
    )
    flag_gems.index_put_(source, [index], scalar, True)
    assert calls == [(torch.float32, torch.float16, (2**18, 4096), (0, 0))]


@pytest.mark.index_put
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend flattened grid limit"
)
def test_ascend_index_put_row_grid_limit():
    provider = importlib.import_module(flag_gems.index_put.__module__)
    # A full TensorView tile can still overflow the worker count.
    assert not provider._tensorview_complete_tiles(8, 4, 2**21, False)
    index = torch.empty(3, dtype=torch.int64, device="meta")
    for dtype, width in [(torch.float16, 32769), (torch.float32, 262152)]:
        # Both grid dimensions fit, but their product is 2 * 32769.
        inp = torch.empty((3, width), dtype=dtype, device="meta")
        assert not provider._row_accumulate_eligible(inp, [index], inp)


@pytest.mark.index_put
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend repeated indexed reads"
)
def test_ascend_index_put_repeated_mixed_updates():
    # A single launch did not expose the vector assertion failure. Keep the
    # same process and vary both coordinate aliasing and the selection size.
    source = torch.zeros((32, 32, 32), dtype=torch.bfloat16)
    x = source.to(flag_gems.device)
    pool = torch.arange(32)
    for axes in ((1, 2), (0, 2), (0, 1)):
        for count in range(3, pool.numel() + 1):
            index = pool[:count]
            key = tuple(index if d in axes else slice(None) for d in range(3))
            expected = source.clone()
            values = torch.arange(count * 32).to(source.dtype)
            values = values.reshape(source[key].shape)
            expected[key] = values
            ids = [None] * source.ndim
            ids[axes[0]] = index.to(x.device)
            v = values.to(x.device)
            for column in (ids[axes[0]], ids[axes[0]].clone()):
                ids[axes[1]] = column
                actual = flag_gems.index_put(x, ids, v)
                utils.gems_assert_equal(actual.cpu(), expected)
