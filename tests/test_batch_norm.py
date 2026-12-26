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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]

SHAPES = [
    (16, 3),
    (32, 32, 32),
    (8, 32, 224, 224),
    (2050, 16, 32, 32),
    (8, 16, 3, 224, 224),
]


@pytest.mark.native_batch_norm
# Cover representative 3D and 4D batch-normalization inputs.
@pytest.mark.parametrize("shape", [(4, 3, 8, 8), (2, 4, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_batch_norm(shape, dtype, affine, caplog):
    channel_count = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(channel_count, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None
    running_mean = torch.zeros(channel_count, dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(channel_count, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)
    ref_result = torch.ops.aten.native_batch_norm.default(
        ref_inp,
        ref_weight,
        ref_bias,
        ref_running_mean,
        ref_running_var,
        True,
        0.1,
        1e-5,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_batch_norm)
    ):
        result = flag_gems.native_batch_norm(
            inp,
            weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems.native_batch_norm)} NATIVE_BATCH_NORM"
        in caplog.text
    )
    assert len(result) == len(ref_result) == 3
    reduce_dim = math.prod(shape) // channel_count
    utils.gems_assert_close(result[0], ref_result[0], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[1], ref_result[1], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[2], ref_result[2], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm(shape, dtype, affine):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(23)
        torch.mlu.manual_seed_all(23)

    C = shape[1]
    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = None
    bias = None
    if affine:
        weight = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
        bias = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)

    running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)

    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    ref_out = torch.nn.functional.batch_norm(
        ref_inp,
        ref_running_mean,
        ref_running_var,
        weight=ref_weight,
        bias=ref_bias,
        eps=eps,
    )

    res_out = flag_gems.native_batch_norm(
        inp,
        weight,
        bias,
        running_mean,
        running_var,
        False,
        0.1,
        eps,
    )[0]

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm_backward
@pytest.mark.native_batch_norm_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm_backward(shape, dtype, affine):
    C = shape[1]
    res_grad = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    res_inp = torch.randn_like(res_grad)
    res_weight = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    res_running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    res_running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)
    res_save_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    res_save_invstd = torch.randn(C, dtype=torch.float32, device=flag_gems.device)

    ref_grad = utils.to_reference(res_grad, True)
    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_running_mean = utils.to_reference(res_running_mean, True)
    ref_running_var = utils.to_reference(res_running_var, True)
    ref_save_mean = utils.to_reference(res_save_mean, True)
    ref_save_invstd = utils.to_reference(res_save_invstd, True)

    train = True
    eps = 1e-05
    if affine:
        output_mask = [True, True, True]
    else:
        output_mask = [True, False, False]

    (
        ref_in_grad,
        ref_weight_grad,
        ref_bias_grad,
    ) = torch.ops.aten.native_batch_norm_backward(
        ref_grad,
        ref_inp,
        ref_weight,
        ref_running_mean,
        ref_running_var,
        ref_save_mean,
        ref_save_invstd,
        train,
        eps,
        output_mask,
    )
    (
        res_in_grad,
        res_weight_grad,
        res_bias_grad,
    ) = flag_gems.batch_norm_backward(
        res_grad,
        res_inp,
        res_weight,
        res_running_mean,
        res_running_var,
        res_save_mean,
        res_save_invstd,
        train,
        eps,
        output_mask,
    )

    reduce_dim = math.prod(shape) // C
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=reduce_dim)
    if affine:
        utils.gems_assert_close(
            res_weight_grad, ref_weight_grad, dtype, reduce_dim=reduce_dim
        )
        utils.gems_assert_close(
            res_bias_grad, ref_bias_grad, dtype, reduce_dim=reduce_dim
        )


@pytest.mark.native_batch_norm
@pytest.mark.parametrize("shape", [(4, 3, 8, 8), (2, 4, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_batch_norm_no_running_stats(shape, dtype, affine):
    channel_count = shape[1]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    original = utils.to_reference(inp).clone()

    weight = (
        torch.randn(channel_count, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None

    ref_result = torch.ops.aten.native_batch_norm.default(
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        None,
        None,
        True,
        0.1,
        1e-5,
    )

    result = flag_gems.native_batch_norm(
        inp,
        weight,
        bias,
        None,
        None,
        True,
        0.1,
        1e-5,
    )

    for actual, expected in zip(result, ref_result):
        utils.gems_assert_close(actual, expected, dtype)

    utils.gems_assert_equal(inp, original)


@pytest.mark.native_batch_norm
@pytest.mark.parametrize("missing", ["mean", "var"])
def test_native_batch_norm_mismatched_running_stats(missing):
    channel_count = 3
    inp = torch.randn(
        (4, channel_count, 8, 8),
        dtype=torch.float32,
        device=flag_gems.device,
    )

    running_mean = torch.zeros(
        channel_count, dtype=torch.float32, device=flag_gems.device
    )
    running_var = torch.ones(
        channel_count, dtype=torch.float32, device=flag_gems.device
    )

    if missing == "mean":
        running_mean = None
    else:
        running_var = None

    with pytest.raises(
        ValueError,
        match="running_mean and running_var must either both be None or neither be None",
    ):
        flag_gems.native_batch_norm(
            inp,
            None,
            None,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )


@pytest.mark.native_batch_norm
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA PTX check")
def test_batch_norm_forward_training_running_stats_barrier():
    import re

    import triton

    from flag_gems.ops.batch_norm import batch_norm_forward_kernel

    x = torch.randn((16, 32, 16), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty_like(x)
    weight = torch.ones(32, dtype=torch.float32, device=flag_gems.device)
    bias = torch.zeros(32, dtype=torch.float32, device=flag_gems.device)
    running_mean = torch.zeros(32, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.ones(32, dtype=torch.float32, device=flag_gems.device)
    save_mean = torch.empty(32, dtype=torch.float32, device=flag_gems.device)
    save_invstd = torch.empty(32, dtype=torch.float32, device=flag_gems.device)

    fn = batch_norm_forward_kernel
    while not isinstance(fn, triton.runtime.JITFunction):
        fn = fn.fn
    compiled = fn.warmup(
        x,
        weight,
        bias,
        out,
        save_mean,
        save_invstd,
        running_mean,
        running_var,
        16,
        16,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        0.1,
        1e-5,
        is_train=True,
        BLOCK_M=16,
        BLOCK_N=16,
        num_warps=4,
        grid=(32,),
    )
    ptx_lines = compiled.asm["ptx"].splitlines()
    ld_re = re.compile(r"ld\.global\.b32\s+\{[^}]+\},\s*\[\s*(%rd\d+)\s*\+\s*0\s*\]")
    st_re = re.compile(r"st\.global\.b32\s+\[\s*(%rd\d+)\s*\+\s*0\s*\]")

    loaded_at = {}
    barrier_indices = []
    matched_pairs = 0
    for idx, line in enumerate(ptx_lines):
        if "bar.sync" in line:
            barrier_indices.append(idx)
        elif m := ld_re.search(line):
            loaded_at[m.group(1)] = idx
        elif m := st_re.search(line):
            reg = m.group(1)
            if reg in loaded_at:
                load_idx = loaded_at[reg]
                matched_pairs += 1
                assert any(
                    load_idx < b_idx < idx for b_idx in barrier_indices
                ), f"Missing bar.sync between scalar load ({load_idx}) and store ({idx}) on {reg}"

    assert (
        matched_pairs >= 2
    ), f"Expected running_mean/running_var load-store pairs in PTX, found {matched_pairs}"

    ref_rm = running_mean.clone()
    ref_rv = running_var.clone()
    ref_out, ref_sm, ref_si = torch.ops.aten.native_batch_norm(
        x, weight, bias, ref_rm, ref_rv, True, 0.1, 1e-5
    )
    res_out, res_sm, res_si = flag_gems.native_batch_norm(
        x, weight, bias, running_mean, running_var, True, 0.1, 1e-5
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    utils.gems_assert_close(res_sm, ref_sm, torch.float32)
    utils.gems_assert_close(res_si, ref_si, torch.float32)
    utils.gems_assert_close(running_mean, ref_rm, torch.float32)
    utils.gems_assert_close(running_var, ref_rv, torch.float32)
