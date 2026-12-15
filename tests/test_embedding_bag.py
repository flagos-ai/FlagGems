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

import json
import os
import signal
import subprocess
import sys

import pytest
import torch
import triton
from packaging import version

import flag_gems
from flag_gems import _embedding_bag, _embedding_bag_forward_only

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

DTYPES = [
    torch.float16,
    torch.float32,
    pytest.param(
        torch.bfloat16,
        marks=pytest.mark.skipif(
            not utils.bf16_is_supported, reason="Device does not support bfloat16"
        ),
    ),
    pytest.param(
        torch.float64,
        marks=pytest.mark.skipif(
            not utils.fp64_is_supported, reason="Device does not support float64"
        ),
    ),
]
INDEX_DTYPES = [torch.int32, torch.int64]
FORWARD_OPS = [
    pytest.param(_embedding_bag, marks=pytest.mark.underscore_embedding_bag),
    pytest.param(
        _embedding_bag_forward_only, marks=pytest.mark.embedding_bag_forward_only
    ),
]
ASCEND_ABI = flag_gems.vendor_name == "ascend"
_LEGACY_ASCEND = ASCEND_ABI and version.parse(triton.__version__) < version.parse("3.5")
# enflame (torch_gcu) native _embedding_bag / _embedding_bag_forward_only only guarantees that output
# is correct; the four auxiliary outputs do not follow the ATen contract: in mode 0/1 offset2bag returns an empty
# tensor, bag_size
# is uninitialized (all zeros), max_indices degenerates to a [num_bags] tensor of zeros, and max_indices of empty bags
# is set to 0
# rather than -1. This implementation therefore cannot serve as an ABI reference baseline (it directly conflicts
# with the mathematical-contract assertions of _check_forward), so native cross-checking is skipped for this backend;
# the ABI of the auxiliary outputs is covered by the contract assertions of _check_forward.
# kunlunxin (XPU) native _embedding_bag_forward_only has the same limitation: reproduced independently without
# flag_gems on 72 cases, its output matches a CPU oracle but offset2bag, bag_size and max_indices do not follow the
# ATen auxiliary contract. It therefore cannot serve as an auxiliary-ABI reference either; the numeric and
# auxiliary contracts remain covered by the CPU-oracle assertions of _check_forward.
_NATIVE_AUX_ABI = flag_gems.vendor_name not in ("enflame", "kunlunxin")
_ERROR_CHILD = "FLAGGEMS_EMBEDDING_BAG_ERROR_CHILD"


def _gpu_is_exclusive_process():
    """True when the current GPU refuses a second CUDA context.

    The isolated error tests below start a fresh Python process whose first act
    is to move a tensor to the device.  Under ``EXCLUSIVE_PROCESS`` the driver
    rejects that second context with ``cudaErrorDevicesUnavailable``, so the
    child dies before it can exercise anything; on a ``Default`` device the same
    tests pass.  Detect the mode so those cases skip instead of failing.
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_mode", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "Exclusive_Process" in proc.stdout


_ISOLATED_ERRORS_SKIP = (
    flag_gems.vendor_name in ("nvidia", "hygon", "mthreads", "ascend")
    and _gpu_is_exclusive_process()
)
_EXCLUSIVE_REASON = (
    "GPU runs in EXCLUSIVE_PROCESS mode, so the isolated child process cannot "
    "create a CUDA context; run this suite on a Default-mode device"
)

CASES = [
    pytest.param([1, 2, 0, 1, 4, 7, 2], [0, 0, 2, 2, 5], False, 0, id="ragged"),
    pytest.param([1, 2, 0, 1, 4, 7, 2], [0, 0, 2, 2, 5, 7], True, 0, id="terminal"),
    pytest.param([0, 0, 0], [0, 2], False, 0, id="padding-only"),
    pytest.param([], [0, 0, 0], False, -1, id="empty-bags"),
    pytest.param([], [], False, -1, id="zero-bags"),
    pytest.param([], [0], True, -1, id="zero-bags-terminal"),
]


def _run_isolated_error(test_name, args):
    # CUDA device assertions invalidate their context. Test each invalid input
    # in a fresh process, with debug disabled in the environment to ensure that
    # operator validation does not depend on a user-supplied debug setting.
    code = """
import json
import sys
import importlib
name, args = json.loads(sys.argv[1])
module = "test_embedding_bag_backward" if name.startswith("test_embedding_bag_backward") else "test_embedding_bag"
suite = importlib.import_module(f"tests.{module}")
if name in ('test_embedding_bag_invalid_values', 'test_embedding_bag_invalid_after_warmup'):
    args[0] = getattr(suite, args[0])
getattr(suite, name)(*args)
"""
    env = dict(os.environ, TRITON_DEBUG="0")
    # CI may expose the source tree through pytest's pythonpath configuration
    # rather than an editable install. Preserve that path in the fresh process.
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    env[_ERROR_CHILD] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code, json.dumps((test_name, args))],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=360 if ASCEND_ABI else 180,
    )
    output = result.stdout + result.stderr
    target = (
        "_embedding_bag_backward"
        if test_name.startswith("test_embedding_bag_backward")
        else args[0]
    )
    marker = f"ISOLATED_EMBEDDING_BAG_ENTERING_INVALID_CALL hygon {target}\n"
    _, entered, diagnostics = result.stderr.partition(marker)
    expected_assertions = (
        (
            "device assertion failed: 'embedding_bag_backward received invalid "
            "indices, offsets, or auxiliary data'",
        )
        if target == "_embedding_bag_backward"
        else (
            "device assertion failed: 'embedding_bag: invalid index or offset'",
            "device assertion failed: 'embedding_bag: invalid terminal offset'",
        )
    )
    # DTK aborts on a device assertion. Require its exact target diagnostic after
    # preparation synchronized successfully; the marker is not error evidence.
    asserted_hygon = (
        flag_gems.vendor_name == "hygon"
        and result.returncode == -signal.SIGABRT
        and entered
        and any(message in diagnostics for message in expected_assertions)
    )
    assert result.returncode == 0 or asserted_hygon, output


def _mark_invalid_call(target):
    flag_gems.runtime.torch_device_fn.synchronize()
    if os.environ.get(_ERROR_CHILD) == "1":
        print(
            "ISOLATED_EMBEDDING_BAG_ENTERING_INVALID_CALL",
            flag_gems.vendor_name,
            target,
            file=sys.stderr,
            flush=True,
        )


def _inputs(index_values, offset_values, dtype, index_dtype, dim=17, strided=False):
    generator = torch.Generator().manual_seed(2026)
    weight = torch.randn((8, dim), generator=generator, dtype=torch.float64).to(dtype)
    indices = torch.tensor(index_values, dtype=index_dtype)
    offsets = torch.tensor(offset_values, dtype=index_dtype)
    if strided and flag_gems.vendor_name == "kunlunxin":
        # P800 hangs on non-contiguous device copies; build the same values
        # and strides as views over contiguous device buffers.
        weight = weight.t().contiguous().to(flag_gems.device).t()
        stacked = torch.empty(
            (indices.numel(), 2), dtype=indices.dtype, device="cpu"
        )
        stacked[:, 0] = indices
        stacked[:, 1] = indices
        indices = stacked.to(flag_gems.device)[:, 0]
        stacked = torch.empty(
            (offsets.numel(), 2), dtype=offsets.dtype, device="cpu"
        )
        stacked[:, 0] = offsets
        stacked[:, 1] = offsets
        offsets = stacked.to(flag_gems.device)[:, 0]
        return weight, indices, offsets
    weight = weight.to(flag_gems.device)
    indices = indices.to(flag_gems.device)
    offsets = offsets.to(flag_gems.device)
    if strided:
        weight = weight.t().contiguous().t()
        indices = torch.stack((indices, indices), dim=1)[:, 0]
        offsets = torch.stack((offsets, offsets), dim=1)[:, 0]
    return weight, indices, offsets


def _oracle_values_to_cpu(tensor):
    if (
        flag_gems.vendor_name == "kunlunxin"
        and tensor.device.type != "cpu"
        and not tensor.is_contiguous()
    ):
        # P800 hangs on a non-contiguous device->host copy.  Copy the
        # contiguous backing storage instead and rebuild the same strided
        # view on CPU, preserving shape, strides and values.
        base = tensor._base
        if base is not None and base.is_contiguous() and base.device.type != "cpu":
            offset = tensor.storage_offset() - base.storage_offset()
            return base.cpu().as_strided(tensor.shape, tensor.stride(), offset)
    return tensor.cpu()


def _oracle(weight, indices, offsets, mode, include_last, padding, psw=None):
    weight = _oracle_values_to_cpu(weight).double()
    rows = _oracle_values_to_cpu(indices).tolist()
    starts = _oracle_values_to_cpu(offsets).tolist()
    num_bags = len(starts) - int(include_last)
    out = torch.zeros((num_bags, weight.shape[1]), dtype=torch.float64)
    sizes = torch.zeros(num_bags, dtype=indices.dtype)
    mapping = torch.zeros(len(rows), dtype=indices.dtype)
    maximum = torch.full(out.shape, 0 if ASCEND_ABI else -1, dtype=indices.dtype)
    sample_weights = psw.cpu().double() if psw is not None else None
    for bag in range(num_bags):
        end = starts[bag + 1] if bag + 1 < len(starts) else len(rows)
        positions = [p for p in range(starts[bag], end) if rows[p] != padding]
        mapping[starts[bag] : end] = bag
        sizes[bag] = len(positions)
        if not positions:
            continue
        row_ids = torch.tensor([rows[p] for p in positions], dtype=torch.int64)
        values = weight[row_ids]
        if mode == 2:
            out[bag], winners = values.max(dim=0)
            maximum[bag] = row_ids[winners].to(indices.dtype)
        else:
            if sample_weights is not None:
                values = values * sample_weights[positions, None]
            out[bag] = values.sum(dim=0)
            if mode == 1:
                out[bag] /= len(positions)
    return out, mapping, sizes, maximum


def _check_forward(
    op, values, starts, include_last, padding, mode, dtype, index_dtype, dim=17
):
    weight, indices, offsets = _inputs(values, starts, dtype, index_dtype, dim)
    expected = _oracle(weight, indices, offsets, mode, include_last, padding)
    actual = op(
        weight, indices, offsets, False, mode, False, None, include_last, padding
    )
    assert len(actual) == 4
    assert actual[0].device == weight.device
    flag_gems.testing.assert_close(
        actual[0].cpu(), expected[0], dtype, reduce_dim=max(1, len(values))
    )
    for tensor in actual[1:]:
        assert tensor.dtype == index_dtype
        assert tensor.device == indices.device
    expected_mapping = (
        expected[1][:0] if ASCEND_ABI and mode == 0 and padding == -1 else expected[1]
    )
    torch.testing.assert_close(actual[1].cpu(), expected_mapping, rtol=0, atol=0)
    expected_sizes = (
        torch.zeros_like(expected[2]) if ASCEND_ABI and mode == 0 else expected[2]
    )
    sizes_per_bag = ASCEND_ABI or (
        flag_gems.vendor_name == "mthreads" and op is _embedding_bag
    )
    assert actual[2].shape == (
        (len(starts) - int(include_last),) if sizes_per_bag else (len(starts),)
    )
    torch.testing.assert_close(
        actual[2][: expected[0].shape[0]].cpu(), expected_sizes, rtol=0, atol=0
    )
    if mode == 2:
        torch.testing.assert_close(actual[3].cpu(), expected[3], rtol=0, atol=0)
    elif ASCEND_ABI:
        torch.testing.assert_close(actual[3].cpu(), expected_sizes, rtol=0, atol=0)
    else:
        assert actual[3].numel() == 0


@pytest.mark.underscore_embedding_bag
@pytest.mark.parametrize("values,starts,include_last,padding", CASES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_embedding_bag(values, starts, include_last, padding, index_dtype, dtype, mode):
    _check_forward(
        _embedding_bag, values, starts, include_last, padding, mode, dtype, index_dtype
    )


@pytest.mark.embedding_bag_forward_only
@pytest.mark.parametrize("values,starts,include_last,padding", CASES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_embedding_bag_forward_only(
    values, starts, include_last, padding, index_dtype, dtype, mode
):
    _check_forward(
        _embedding_bag_forward_only,
        values,
        starts,
        include_last,
        padding,
        mode,
        dtype,
        index_dtype,
    )


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("dim", [1, 33])
@pytest.mark.parametrize("num_indices", [2, 33])
def test_embedding_bag_single_bag(op, mode, dim, num_indices):
    _check_forward(
        op,
        [1 + i % 7 for i in range(num_indices)],
        [0],
        False,
        0,
        mode,
        torch.float32,
        torch.int64,
        dim,
    )


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("padding", [-1, 1])
@pytest.mark.parametrize("include_last", [False, True])
@pytest.mark.parametrize("dim", [0, 1, 33])
def test_embedding_bag_single_index(op, mode, padding, include_last, dim):
    starts = [0, 0, 1, 1] if include_last else [0, 0, 1]
    weight, indices, offsets = _inputs([1], starts, torch.float32, torch.int64, dim)
    expected = _oracle(weight, indices, offsets, mode, include_last, padding)
    actual = op(
        weight, indices, offsets, False, mode, False, None, include_last, padding
    )
    torch.testing.assert_close(actual[0].cpu().double(), expected[0])
    expected_mapping = (
        expected[1][:0] if ASCEND_ABI and mode == 0 and padding == -1 else expected[1]
    )
    torch.testing.assert_close(actual[1].cpu(), expected_mapping, rtol=0, atol=0)
    sizes = torch.zeros_like(expected[2]) if ASCEND_ABI and mode == 0 else expected[2]
    torch.testing.assert_close(actual[2][:3].cpu(), sizes, rtol=0, atol=0)
    if mode == 2:
        torch.testing.assert_close(actual[3].cpu(), expected[3], rtol=0, atol=0)


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dim", [1, 33] if QUICK_MODE else [0, 1, 33, 128, 129])
def test_embedding_bag_strided_weighted(op, dtype, weighted, dim):
    weight, indices, offsets = _inputs(
        [1, 2, 1, 0, 5, 6], [0, 3, 3, 6], dtype, torch.int64, dim, True
    )
    psw = (
        torch.tensor([0.5, -1, 2, 0.25, 1.5, -2], dtype=dtype, device=weight.device)
        if weighted
        else None
    )
    expected = _oracle(weight, indices, offsets, 0, True, 0, psw)
    result = op(weight, indices, offsets, False, 0, False, psw, True, 0)
    flag_gems.testing.assert_close(result[0].cpu(), expected[0], dtype, reduce_dim=3)
    torch.testing.assert_close(result[1].cpu(), expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize(
    "index_dtype,offset_dtype", [(torch.int32, torch.int64), (torch.int64, torch.int32)]
)
def test_embedding_bag_mixed_indices_negative_padding(op, index_dtype, offset_dtype):
    weight, indices, offsets = _inputs([1, 6, 2, 6], [0, 2], torch.float32, index_dtype)
    offsets = offsets.to(offset_dtype)
    out = op(weight, indices, offsets, padding_idx=-2)
    expected = _oracle(
        weight, indices.to(torch.int64), offsets.to(torch.int64), 0, False, 6
    )
    flag_gems.testing.assert_close(out[0].cpu(), expected[0], torch.float32)
    assert all(t.dtype == torch.int64 for t in out[1:])


@pytest.mark.skipif(
    not _NATIVE_AUX_ABI,
    reason="native auxiliary outputs (offset2bag/bag_size/max_indices) undefined on this backend",
)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("include_last", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("padding", [-1, 0])
def test_embedding_bag_native_abi(op, include_last, mode, padding):
    # MUSA 5.2's native forward asserts on int32 helpers without a terminal
    # offset. The independent mathematical cases above still cover int32.
    index_dtype = torch.int64 if flag_gems.vendor_name == "mthreads" else torch.int32
    weight, indices, offsets = _inputs(
        [1, 0, 2, 1],
        [0, 0, 2, 4] if include_last else [0, 0, 2],
        torch.float32,
        index_dtype,
    )
    native = getattr(torch.ops.aten, op.__name__).default
    args = (weight, indices, offsets, False, mode, False, None, include_last, padding)
    expected = native(*args)
    actual = op(*args)
    num_bags = actual[0].shape[0]
    for i, (result, reference) in enumerate(zip(actual, expected)):
        assert result.dtype == reference.dtype
        assert result.shape == reference.shape
        if i == 2:
            result, reference = result[:num_bags], reference[:num_bags]
        torch.testing.assert_close(result.cpu(), reference.cpu())


def _unaligned_copy(tensor):
    storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    result = storage[1:].view(tensor.shape)
    result.copy_(tensor)
    return result


@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon cached-launch pointer alignment"
)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_embedding_bag_hygon_alignment(op, dtype, mode):
    inputs = _inputs([1, 2, 1, 0, 2, 2, 5], [0, 0, 3, 3], dtype, torch.int64, 33)
    shifted = tuple(_unaligned_copy(tensor) for tensor in inputs)
    shifted[0].add_(0.75)
    # Same metadata, different pointers, alignment and values after warmup.
    for weight, indices, offsets in (inputs, shifted):
        args = (weight, indices, offsets, False, mode, False, None, False, 0)
        expected = getattr(torch.ops.aten, op.__name__).default(*args)
        actual = op(*args)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)


def _check_tuned_forward(
    bags,
    dim,
    bag_length,
    mode,
    weighted,
    include_last,
    dtype,
    index_dtype,
    contiguous=False,
    op=None,
):
    weight = torch.randn((8, dim * 2), dtype=dtype, device=flag_gems.device)[:, ::2]
    if contiguous:
        weight = weight.contiguous()
    weight[2] = weight[1]
    if mode == 2:
        weight[1, 0] = float("nan")
        weight[3, 1] = float("inf")
        weight[:, 2] = float("-inf")
        weight[:, 3] = -1
        weight[1, 3], weight[2, 3] = -0.0, 0.0
    indices = torch.arange(bags * bag_length, device=weight.device) % 8
    indices = indices.to(index_dtype)
    indices[3 * bag_length : 4 * bag_length] = 0
    offsets = torch.arange(
        0,
        indices.numel() + int(include_last),
        bag_length,
        dtype=index_dtype,
        device=weight.device,
    )
    offsets[1] = 0  # An empty bag followed by a double-length bag.
    psw = torch.randn_like(indices, dtype=weight.dtype) if weighted else None
    args = (weight, indices, offsets, False, mode, False, psw, include_last, 0)
    # Native MUSA requires contiguous weights; Gems still receives the view.
    reference_args = (
        (weight.contiguous(), *args[1:])
        if flag_gems.vendor_name == "mthreads"
        else args
    )
    for op in (
        (op,) if op is not None else (_embedding_bag, _embedding_bag_forward_only)
    ):
        expected = getattr(torch.ops.aten, op.__name__).default(*reference_args)
        actual = op(*args)
        for index, (result, reference) in enumerate(zip(actual, expected)):
            assert result.shape == reference.shape
            if index == 2:
                result, reference = result[:bags], reference[:bags]
            torch.testing.assert_close(result, reference, equal_nan=True)


@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend contiguous short-bag tiles"
)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize(
    "mode,weighted", [(0, False), (1, False), (2, False), (0, True)]
)
def test_embedding_bag_ascend_short_bags(op, dtype, dim, mode, weighted):
    # Small inputs retain empty, padding-only, double-length, NaN and tie cases.
    _check_tuned_forward(
        4, dim, 8, mode, weighted, True, dtype, torch.int32, contiguous=True, op=op
    )


@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA large-bag float64 specialization"
)
@pytest.mark.underscore_embedding_bag
@pytest.mark.embedding_bag_forward_only
@pytest.mark.parametrize("dim,bag_length", [(64, 64), (128, 8), (256, 32), (513, 8)])
@pytest.mark.parametrize(
    "mode,weighted", [(0, False), (1, False), (2, False), (0, True)]
)
@pytest.mark.parametrize("include_last", [False, True])
def test_embedding_bag_large_float64(dim, bag_length, mode, weighted, include_last):
    # At least 128 bags are required to enter the tuned FP64 launch paths.
    _check_tuned_forward(
        128,
        dim,
        bag_length,
        mode,
        weighted,
        include_last,
        torch.float64,
        torch.int32 if include_last else torch.int64,
    )


@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="Mthreads float32 launch specialization"
)
@pytest.mark.underscore_embedding_bag
@pytest.mark.embedding_bag_forward_only
@pytest.mark.parametrize(
    "bags,dim,bag_length", [(8, 16, 4), (32, 64, 8), (128, 256, 32), (128, 513, 8)]
)
@pytest.mark.parametrize(
    "mode,weighted", [(0, False), (1, False), (2, False), (0, True)]
)
@pytest.mark.parametrize("include_last", [False, True])
def test_embedding_bag_mthreads_launch(
    bags, dim, bag_length, mode, weighted, include_last
):
    # Native MUSA's public entry requires int64 auxiliary tensors.
    _check_tuned_forward(
        bags, dim, bag_length, mode, weighted, include_last, torch.float32, torch.int64
    )


@pytest.mark.skipif(
    not _NATIVE_AUX_ABI,
    reason="native auxiliary outputs (offset2bag/bag_size/max_indices) undefined on this backend",
)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("weighted", [False, True])
def test_embedding_bag_nonfinite_and_ties(op, weighted):
    weight = torch.tensor(
        [
            [0, 0, 0],
            [float("nan"), 2, float("-inf")],
            [3, 2, float("-inf")],
            [4, float("nan"), 5],
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    indices = torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=weight.device)
    offsets = torch.tensor([0, 0, 3], dtype=torch.int64, device=weight.device)
    psw = (
        torch.tensor([1, 1, 1, float("inf")], device=weight.device)
        if weighted
        else None
    )
    mode = 0 if weighted else 2
    args = (weight, indices, offsets, False, mode, False, psw, False, 0)
    expected = getattr(torch.ops.aten, op.__name__).default(*args)
    actual = op(*args)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference.cpu(), equal_nan=True)


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("dim", [0, 7])
@pytest.mark.parametrize("num_bags", [0, 3])
def test_embedding_bag_empty_table(op, mode, dim, num_bags):
    weight = torch.empty((0, dim), device=flag_gems.device)
    indices = torch.empty(0, dtype=torch.int64, device=weight.device)
    offsets = torch.zeros(num_bags, dtype=torch.int64, device=weight.device)
    output, mapping, sizes, maximum = op(weight, indices, offsets, mode=mode)
    torch.testing.assert_close(output.cpu(), torch.zeros((num_bags, dim)))
    assert mapping.numel() == 0
    torch.testing.assert_close(sizes.cpu(), torch.zeros(num_bags, dtype=sizes.dtype))
    if mode == 2:
        torch.testing.assert_close(
            maximum.cpu(),
            torch.full((num_bags, dim), 0 if ASCEND_ABI else -1, dtype=maximum.dtype),
        )


@pytest.mark.skipif(_ISOLATED_ERRORS_SKIP, reason=_EXCLUSIVE_REASON)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize(
    "values,starts,last",
    [
        ([1], [1], False),
        ([1, 2], [0, 2, 1], False),
        ([1], [0, 2], False),
        ([1], [0, -1], False),
        ([8], [0], False),
        ([-2], [0], False),
        ([1], [0, 0], True),
        ([1], [], False),
    ],
)
def test_embedding_bag_invalid_values(op, values, starts, last):
    uses_device_assert = flag_gems.vendor_name in (
        "nvidia",
        "hygon",
        "mthreads",
        "ascend",
    ) or (flag_gems.vendor_name == "thead" and op is _embedding_bag_forward_only)
    if uses_device_assert and os.environ.get(_ERROR_CHILD) != "1":
        _run_isolated_error(
            "test_embedding_bag_invalid_values", [op.__name__, values, starts, last]
        )
        return
    weight, indices, offsets = _inputs(values, starts, torch.float32, torch.int64)
    if flag_gems.vendor_name == "iluvatar" and starts:
        # IX masks unsafe device data instead of asserting or printing. Host
        # metadata errors (including nonempty indices with no bags) still raise.
        actual = op(weight, indices, offsets, include_last_offset=last)[0]
        expected = torch.zeros_like(actual, device="cpu")
        host_weight = weight.cpu()
        for bag in range(len(starts) - int(last)):
            begin = starts[bag]
            end = starts[bag + 1] if bag + 1 < len(starts) else len(values)
            valid = 0 <= begin <= end <= len(values)
            valid &= bag != 0 or begin == 0
            if last and bag == len(starts) - 2:
                valid &= end == len(values)
            if valid:
                rows = [row for row in values[begin:end] if 0 <= row < len(host_weight)]
                if rows:
                    expected[bag] = host_weight[rows].sum(0)
        torch.testing.assert_close(actual.cpu(), expected)
        return
    _mark_invalid_call(op.__name__)
    with pytest.raises((ValueError, RuntimeError)):
        op(weight, indices, offsets, include_last_offset=last)
        flag_gems.runtime.torch_device_fn.synchronize()


@pytest.mark.skipif(_ISOLATED_ERRORS_SKIP, reason=_EXCLUSIVE_REASON)
@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize("mode", [1, 2])
def test_embedding_bag_invalid_after_warmup(op, mode):
    if flag_gems.vendor_name != "iluvatar" and os.environ.get(_ERROR_CHILD) != "1":
        _run_isolated_error(
            "test_embedding_bag_invalid_after_warmup", [op.__name__, mode]
        )
        return
    weight, indices, offsets = _inputs([1, 2, 1], [0, 2], torch.float32, torch.int64)
    op(weight, indices, offsets, mode=0)
    flag_gems.runtime.torch_device_fn.synchronize()
    # Loading a different valid specialization must not disable later errors.
    indices[0] = weight.shape[0]
    if flag_gems.vendor_name == "iluvatar":
        actual = op(weight, indices, offsets, mode=mode)[0]
        expected = torch.stack((weight[2], weight[1]))
        torch.testing.assert_close(actual, expected)
        return
    _mark_invalid_call(op.__name__)
    with pytest.raises(RuntimeError):
        op(weight, indices, offsets, mode=mode)
        flag_gems.runtime.torch_device_fn.synchronize()


@pytest.mark.parametrize("op", FORWARD_OPS)
@pytest.mark.parametrize(
    "error",
    [
        "weight-rank",
        "indices-rank",
        "offsets-rank",
        "indices-dtype",
        "mode",
        "padding",
        "weights-mode",
        "weights-size",
        "weights-dtype",
    ],
)
def test_embedding_bag_invalid_metadata(op, error):
    weight, indices, offsets = _inputs([1, 2], [0], torch.float32, torch.int64)
    kwargs = {}
    if error == "weight-rank":
        weight = weight.flatten()
    elif error == "indices-rank":
        indices = indices.unsqueeze(0)
    elif error == "offsets-rank":
        offsets = offsets.unsqueeze(0)
    elif error == "indices-dtype":
        indices = indices.float()
    elif error == "mode":
        kwargs["mode"] = 3
    elif error == "padding":
        kwargs["padding_idx"] = 8
    elif error == "weights-mode":
        kwargs.update(mode=1, per_sample_weights=torch.ones(2, device=weight.device))
    elif error == "weights-size":
        kwargs["per_sample_weights"] = torch.ones(1, device=weight.device)
    elif error == "weights-dtype":
        kwargs["per_sample_weights"] = torch.ones(
            2, dtype=torch.float16, device=weight.device
        )
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        op(weight, indices, offsets, **kwargs)


# The public entry only supplies padding_idx=-1 to _embedding_bag. Keep the
# full computation matrix above; exercise the forwarding interface with every
# dtype/index/mode plus representative layout and terminal-offset combinations.
@pytest.mark.embedding_bag
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "mode,weighted", [(0, False), (0, True), (1, False), (2, False)]
)
def test_embedding_bag_default(index_dtype, dtype, mode, weighted):
    include_last = index_dtype == torch.int64
    values = [1, 2, 0, 1, 4, 7, 2]
    starts = [0, 0, 2, 2, 5] + ([len(values)] if include_last else [])
    weight, indices, offsets = _inputs(
        values, starts, dtype, index_dtype, strided=include_last
    )
    psw = torch.ones_like(indices, dtype=dtype) * 0.5 if weighted else None
    expected = _oracle(weight, indices, offsets, mode, include_last, -1, psw)
    actual = flag_gems.embedding_bag(
        weight, indices, offsets, False, mode, False, psw, include_last
    )
    flag_gems.testing.assert_close(
        actual[0].cpu(), expected[0], dtype, reduce_dim=len(values)
    )


@pytest.mark.embedding_bag
@pytest.mark.parametrize("values,starts,include_last,padding", CASES[2:])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_embedding_bag_default_empty(values, starts, include_last, padding, mode):
    weight, indices, offsets = _inputs(values, starts, torch.float32, torch.int64)
    expected = _oracle(weight, indices, offsets, mode, include_last, -1)
    actual = flag_gems.embedding_bag(
        weight, indices, offsets, False, mode, False, None, include_last
    )
    flag_gems.testing.assert_close(
        actual[0].cpu(), expected[0], torch.float32, reduce_dim=max(1, len(values))
    )


@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar", reason="CoreX masked MAX specialization"
)
@pytest.mark.underscore_embedding_bag
@pytest.mark.embedding_bag_forward_only
@pytest.mark.parametrize("dtype_name", ["float16", "float32", "bfloat16"])
@pytest.mark.parametrize(
    "shape",
    [
        (8, 16, 128, 4),
        (32, 64, 1024, 8),
        (128, 128, 4096, 16),
        (256, 256, 4096, 32),
        (1024, 64, 16384, 64),
        (128, 512, 4096, 8),
        (5, 33, 8, 7),
        (4, 0, 8, 3),
    ],
)
def test_embedding_bag_iluvatar_max(dtype_name, shape):
    """Only the changed MAX paths: strides, ties, NaNs and masked indirect loads."""
    import torch

    import flag_gems

    if dtype_name == "bfloat16" and not flag_gems.runtime.device.support_bf16:
        pytest.skip("Device does not support bfloat16")
    dtype = getattr(torch, dtype_name)
    bags, dim, rows, length = shape
    device = flag_gems.device
    torch.manual_seed(5764)
    weight = torch.randn((rows, dim * 2), dtype=dtype)[:, ::2]
    values = torch.randint(1, rows, (bags * length,), dtype=torch.int64)
    # Invalid rows and padding must have exactly the same masking as before.
    values[::11] = rows + 100
    values[1::13] = -2
    values[2::17] = 0
    values[:length] = rows
    offsets = torch.arange(0, values.numel() + 1, length, dtype=torch.int64)
    if dim == 33:
        values[length : 2 * length] = torch.tensor([1, 2, 3, 4, 4, 5, 6])
        values[2 * length : 3 * length] = torch.tensor([2, 1, 3, 4, 4, 5, 6])
        offsets[4] = offsets[3]  # An empty bag before the final bag.
        weight[1, :4] = float("nan")
        weight[2, :4] = float("inf")
        weight[3, :4] = float("-inf")
        weight[4:, 4:8] = 0
    expected = torch.zeros((bags, dim), dtype=dtype)
    winners = torch.full((bags, dim), -1, dtype=torch.int64)
    counts = torch.zeros(bags, dtype=torch.int64)
    for bag in range(bags):
        valid = values[offsets[bag].item() : offsets[bag + 1].item()]
        valid = valid[(valid > 0) & (valid < rows)]
        counts[bag] = valid.numel()
        for position, row in enumerate(valid.tolist()):
            replace = (
                torch.ones(dim, dtype=torch.bool)
                if position == 0
                else weight[row] > expected[bag]
            )
            expected[bag] = torch.where(replace, weight[row], expected[bag])
            winners[bag] = torch.where(replace, row, winners[bag])
    # Transfer the backing storage then slice, retaining noncontiguous strides.
    weight_gpu = torch.empty((rows, dim * 2), dtype=dtype, device=device)[:, ::2]
    weight_gpu.copy_(weight)
    indices_gpu, offsets_gpu = values.to(device), offsets.to(device)
    grad = torch.randn((bags, dim * 2), dtype=dtype)[:, ::2]
    grad_gpu = torch.empty((bags, dim * 2), dtype=dtype, device=device)[:, ::2]
    grad_gpu.copy_(grad)
    for variant in ("_embedding_bag", "_embedding_bag_forward_only"):
        out, mapping, sizes, maximum = getattr(flag_gems, variant)(
            weight_gpu,
            indices_gpu,
            offsets_gpu,
            mode=2,
            include_last_offset=True,
            padding_idx=0,
        )
        torch.testing.assert_close(out.cpu(), expected, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(maximum.cpu(), winners, rtol=0, atol=0)
        # IX keeps one bag_size entry per offset, including a zero terminal
        # entry when include_last_offset=True. Check the complete ABI tensor.
        expected_sizes = torch.cat((counts, counts.new_zeros(1)))
        torch.testing.assert_close(sizes.cpu(), expected_sizes, rtol=0, atol=0)
    flag_gems.runtime.torch_device_fn.synchronize()


@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar", reason="CoreX masks invalid embedding rows"
)
@pytest.mark.underscore_embedding_bag
@pytest.mark.embedding_bag_forward_only
@pytest.mark.parametrize("dtype_name", ["float16", "float32", "float64", "bfloat16"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("padding", [-1, 0])
def test_embedding_bag_iluvatar_masked_indices(dtype_name, index_dtype, mode, padding):
    """Invalid rows act like padding, including all-invalid and empty bags."""
    import torch

    import flag_gems

    if dtype_name == "bfloat16" and not flag_gems.runtime.device.support_bf16:
        pytest.skip("Device does not support bfloat16")
    if dtype_name == "float64" and not flag_gems.runtime.device.support_fp64:
        pytest.skip("Device does not support float64")
    dtype = getattr(torch, dtype_name)
    idtype = getattr(torch, index_dtype)
    device = flag_gems.device
    weight = torch.arange(24, device=device, dtype=dtype).reshape(6, 4)
    indices = torch.tensor([1, -2, 6, 2, -100, 100], device=device, dtype=idtype)
    offsets = torch.tensor([0, 4, 6, 6], device=device, dtype=idtype)
    # Reference uses an explicit padding row, not native's unsafe OOB behavior.
    safe = torch.tensor([1, 0, 0, 2, 0, 0], device=device, dtype=idtype)
    for variant in ("_embedding_bag", "_embedding_bag_forward_only"):
        op = getattr(flag_gems, variant)
        actual = op(weight, indices, offsets, mode=mode, padding_idx=padding)
        expected = op(weight, safe, offsets, mode=mode, padding_idx=0)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref)
    flag_gems.runtime.torch_device_fn.synchronize()
