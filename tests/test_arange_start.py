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
from . import conftest as cfg

device = flag_gems.device


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.parametrize("start", utils.ARANGE_START)
@pytest.mark.parametrize("step", [1] if cfg.QUICK_MODE else [1, 2, 5])
@pytest.mark.parametrize("end", [128] if cfg.QUICK_MODE else [128, 256, 1024])
@pytest.mark.parametrize(
    "dtype",
    (
        [torch.float32]
        if cfg.QUICK_MODE
        else utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + [None]
    ),
)
@pytest.mark.parametrize(
    "device", [flag_gems.device] if cfg.QUICK_MODE else [flag_gems.device, None]
)
# Since triton only target to GPU, pin_memory only used in CPU tensors.
@pytest.mark.parametrize("pin_memory", [False] if cfg.QUICK_MODE else [False, None])
def test_arange(start, step, end, dtype, device, pin_memory):
    target_device = device or flag_gems.device
    use_cpu_reference = cfg.TO_CPU or (
        flag_gems.vendor_name == "ascend" and dtype == torch.int16
    )

    ref_out = torch.arange(
        start,
        end,
        step,
        dtype=dtype,
        device="cpu" if use_cpu_reference else target_device,
        pin_memory=pin_memory,
    )

    res_out = flag_gems.arange_start(
        start, end, step, dtype=dtype, device=device, pin_memory=pin_memory
    )

    assert res_out.device.type == torch.device(target_device).type
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.parametrize(
    "start,end,step,dtype",
    [
        (1 / 70, 1.0, 1 / 70, None),
        (-0.5, 0.5, 0.125, None),
        (0.0, 3.0, 1, None),
        (2, 11, 3, None),
        (2, 11, 3.0, None),
        (0, 0, 1, None),
        (11, 2, -3, None),
        (0.0, 1000 / 70, 1 / 70, None),
        (0.1, 5.9, 1.0, torch.int64),
    ],
)
def test_arange_start_dtype_inference(start, end, step, dtype):
    if flag_gems.vendor_name == "enflame" and dtype is torch.int64 and not cfg.TO_CPU:
        pytest.skip(
            "enflame GCU native aten torch.arange with float bounds and "
            "dtype=torch.int64 aborts rc=250 in torch_gcu; the CPU reference path passes"
        )
    target_device = "cpu" if cfg.TO_CPU else flag_gems.device
    ref_out = torch.arange(start, end, step, dtype=dtype, device=target_device)
    res_out = flag_gems.arange_start(
        start, end, step, dtype=dtype, device=flag_gems.device
    )
    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    if (cfg.TO_CPU or flag_gems.vendor_name == "ascend") and (
        ref_out.dtype.is_floating_point
    ):
        utils.gems_assert_close(
            res_out,
            ref_out,
            ref_out.dtype,
            atol=torch.finfo(ref_out.dtype).eps,
        )
    else:
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
def test_arange_start_float_args_follow_default_dtype():
    start, end, step = 1 / 70, 1.0, 1 / 70
    target_device = "cpu" if cfg.TO_CPU else flag_gems.device
    ref_out = torch.arange(start, end, step, device=target_device)
    res_out = flag_gems.arange_start(start, end, step, device=flag_gems.device)
    assert torch.get_default_dtype() is torch.float32
    assert res_out.dtype == torch.float32
    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    if cfg.TO_CPU or flag_gems.vendor_name == "ascend":
        utils.gems_assert_close(
            res_out,
            ref_out,
            torch.float32,
            atol=torch.finfo(torch.float32).eps,
        )
    else:
        utils.gems_assert_equal(res_out, ref_out)


# Large `arange(0, n, 1)` constant-run fast paths (kunlunxin fp16/bf16).
#
# The reference is built on CPU with `torch.arange` in float64 and a single
# cast to the output dtype: CPU half-precision `torch.arange` in the pinned
# torch build rounds the base of each vectorized lane block to the half dtype
# before adding the lane offsets, which is one ulp off at run boundaries (e.g.
# fp16 index 32785 yields 32768 instead of 32800).  Device `torch.arange` and
# the kernel round once from the exact integer value, so the float64 CPU
# arange + cast is the bitwise oracle.  Sizes cover both the fill and the
# non-multiple tail paths, the bf16 run-boundary ties, and the bf16 fallback
# above the 2^24 constant-run limit.
_CONST_RUN_CASES = (
    pytest.param(torch.float16, 1 << 19, id="fp16-2p19"),
    pytest.param(torch.float16, (1 << 19) + 1, id="fp16-2p19-plus1"),
    pytest.param(torch.float16, (1 << 19) + 4096, id="fp16-2p19-plus4096"),
    pytest.param(torch.float16, 1 << 20, id="fp16-2p20"),
    pytest.param(torch.bfloat16, 1 << 21, id="bf16-2p21"),
    pytest.param(torch.bfloat16, (1 << 21) + 1, id="bf16-2p21-plus1"),
    pytest.param(torch.bfloat16, (1 << 21) + 4096, id="bf16-2p21-plus4096"),
    pytest.param(torch.bfloat16, 1 << 22, id="bf16-2p22"),
    pytest.param(
        torch.bfloat16,
        (1 << 24) + 1,
        id="bf16-2p24-plus1-fallback",
    ),
)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="bitwise constant-run coverage for the kunlunxin arange fast path",
)
@pytest.mark.parametrize("dtype,size", _CONST_RUN_CASES)
def test_arange_start_const_runs_bitwise(dtype, size):
    if dtype is torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("bfloat16 is not supported on this backend")

    res_out = flag_gems.arange_start(0, size, 1, dtype=dtype, device=flag_gems.device)
    assert res_out.dtype == dtype
    assert res_out.shape == (size,)

    ref_out = torch.arange(0, size, 1, dtype=torch.float64, device="cpu").to(dtype)

    res_bits = res_out.cpu().view(torch.int16)
    ref_bits = ref_out.view(torch.int16)
    utils.gems_assert_equal(res_out, ref_out)

    if dtype is torch.bfloat16:
        # Run-boundary ties of each bf16 segment: odd multiples of half the run
        # length inside [2^b, 2^(b+1)), the positions rewritten by
        # arange_bf16_tie with round-half-to-even.
        for b in range(20, 25):
            if (1 << b) >= size:
                break
            run_half = (1 << b) >> 8
            first = (1 << b) + run_half
            if first >= size:
                continue
            ties = torch.arange(
                first, min(size, 1 << (b + 1)), 2 * run_half, dtype=torch.int64
            )
            assert ties.numel() > 0
            utils.gems_assert_equal(res_bits[ties], ref_bits[ties])


# `arange(0, n, 1)` on the kunlunxin float path routes through
# `arange_func_index` below the constant-run thresholds (and below the tle.raw
# fast path at 2**20 for float32). Its block size changes at 1024 / 8192 /
# 65536 elements and each tier has a masked tail variant. The sizes below
# cover every tier, unmasked (4096, 65536, 2**17) and masked with a trailing
# block (4097, 65535, 2**17 + 1), for float32 / float16 / bfloat16. The
# reference is the exact integer range cast once to the dtype, matching the
# kernel's single rounding step (the CPU half-precision `torch.arange` rounding
# artifact noted above does not apply).
_INDEX_PATH_SIZES = (4096, 4097, 65535, 65536, 1 << 17, (1 << 17) + 1)
_INDEX_PATH_CASES = tuple(
    pytest.param(dtype, size, id=f"{name}-{size}")
    for name, dtype in (
        ("fp32", torch.float32),
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
    )
    for size in _INDEX_PATH_SIZES
)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="index-path size tiers are specific to the kunlunxin arange kernel",
)
@pytest.mark.parametrize("dtype,size", _INDEX_PATH_CASES)
def test_arange_start_index_path_bitwise(dtype, size):
    if dtype is torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("bfloat16 is not supported on this backend")

    res_out = flag_gems.arange_start(0, size, 1, dtype=dtype, device=flag_gems.device)
    assert res_out.dtype == dtype
    assert res_out.shape == (size,)

    ref_out = torch.arange(0, size, 1, dtype=torch.float64, device="cpu").to(dtype)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.parametrize(
    "start,end,step",
    [
        (5, 5, 1),
        (5.0, 5.0, -0.5),
    ],
)
def test_arange_start_empty_range(start, end, step):
    target_device = "cpu" if cfg.TO_CPU else flag_gems.device
    ref_out = torch.arange(start, end, step, device=target_device)
    res_out = flag_gems.arange_start(start, end, step, device=flag_gems.device)
    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape == (0,)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.arange_start
@pytest.mark.arange_start_step
@pytest.mark.parametrize(
    "start,end,step",
    [
        (5, 1, 1),
        (1.0, 5.0, -0.5),
        (0, 5, 0),
        (0.0, 5.0, 0.0),
    ],
)
def test_arange_start_invalid_bounds_or_step(start, end, step):
    with pytest.raises(RuntimeError):
        flag_gems.arange_start(start, end, step, device=flag_gems.device)
