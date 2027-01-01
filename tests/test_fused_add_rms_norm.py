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

import re
import sys

import pytest
import torch
import triton

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


def _torch_fused_add_rms_norm(x, residual, normalized_shape, weight, eps):
    x = x + residual
    dims = tuple(range(x.ndim - len(normalized_shape), x.ndim))
    variance = x.pow(2).mean(dims, keepdim=True)
    hidden_states = x * torch.rsqrt(variance + eps)
    return weight * hidden_states, x


def _check_fused_add_rms_norm(shape, dtype):
    N = shape[1]
    layer_shape = [
        N,
    ]
    inp = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    residual = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    weight = torch.randn(layer_shape, dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_residual = utils.to_reference(residual, True)
    ref_weight = utils.to_reference(weight, True)

    ref_out, ref_new_residual = _torch_fused_add_rms_norm(
        ref_inp,
        ref_residual,
        layer_shape,
        weight=ref_weight,
        eps=eps,
    )

    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        inp, residual, list(layer_shape), weight=weight, eps=eps
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_new_residual, ref_new_residual, dtype)


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_add_rms_norm(shape, dtype):
    _check_fused_add_rms_norm(shape, dtype)


# A row of fewer than 128 columns does not fill a block of four warps of 32 threads.
SHORT_ROW_SHAPES = [(4096, 16), (4096, 32), (4096, 33), (4096, 64), (4096, 128)]


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("shape", SHORT_ROW_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_add_rms_norm_short_rows(shape, dtype):
    # A few rows per launch go wrong only when the warps of a block start unevenly, so one
    # launch can pass by luck.
    for _ in range(5):
        _check_fused_add_rms_norm(shape, dtype)


_BARRIER = re.compile(r"\b(?:bar\.sync|barrier\.(?:cta\.)?sync)\b")
_GLOBAL_ACCESS = re.compile(r"\b(ld|st)\.global(?:[.\w:]*)\b")


def _loads_stores_and_barriers(ptx):
    """The global loads, global stores and block barriers of a kernel, in program order."""
    events = []
    for line in ptx.splitlines():
        line = line.split("//", 1)[0]
        access = _GLOBAL_ACCESS.search(line)
        if access:
            events.append("load" if access.group(1) == "ld" else "store")
        elif _BARRIER.search(line):
            events.append("barrier")
    return events


@pytest.mark.fused_add_rms_norm
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA PTX")
@pytest.mark.parametrize("width", [16, 33, 64])
def test_fused_add_rms_norm_short_row_residual_access(width):
    """A block with more threads than columns holds the row in several copies, and every
    copy stores the residual. No copy may store before all copies have read it, so a block
    barrier has to stand between the loads of the row and the first store.

    Only widths below 128 are checked: a row of 128 columns fills the four warps, and a
    kernel that does not synchronize there is right as well.
    """
    module = sys.modules[flag_gems.fused_add_rms_norm.__module__]
    inp = torch.zeros((4, width), dtype=torch.float32, device=flag_gems.device)
    residual = torch.zeros_like(inp)
    weight = torch.zeros(width, dtype=torch.float32, device=flag_gems.device)
    kernel = module.fused_add_rms_norm_kernel.jit_function.warmup(
        inp,
        residual,
        weight,
        width,
        1,
        width,
        1,
        width,
        1e-5,
        triton.next_power_of_2(width),
        grid=(1,),
    )
    events = _loads_stores_and_barriers(kernel.asm["ptx"])
    first_store = events.index("store")
    loads = [
        index for index, event in enumerate(events[:first_store]) if event == "load"
    ]
    assert loads, f"width {width}: no global load before the first store: {events}"
    assert "barrier" in events[loads[-1] + 1 : first_store], f"width {width}: {events}"


@pytest.mark.fused_add_rms_norm
def test_gems_rms_forward_inplace_many_rows(dtype=torch.float32):
    """Fused add + RMS norm is in-place; more rows than AI cores must be correct.

    An Ascend launch with more programs than AI cores runs in several program
    waves, and the later waves used to overwrite the row the first wave was
    still writing (issue #5624).
    """
    from flag_gems.modules.normalization import gems_rms_forward

    rows, cols = 1024, 512
    inp = torch.randn((rows, cols), dtype=dtype, device=flag_gems.device)
    residual = torch.randn((rows, cols), dtype=dtype, device=flag_gems.device)
    weight = torch.randn((cols,), dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    out, new_residual = gems_rms_forward(inp.clone(), residual.clone(), weight, eps)

    ref_inp = utils.to_reference(inp, True)
    ref_residual_in = utils.to_reference(residual, True)
    ref_weight = utils.to_reference(weight, True)
    ref_residual = ref_inp + ref_residual_in
    ref_out = (
        ref_residual
        * torch.rsqrt(ref_residual.pow(2).mean(-1, keepdim=True) + eps)
        * ref_weight
    )

    utils.gems_assert_close(new_residual, ref_residual, dtype)
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("hidden_size", [8, 5120])
def test_fused_add_rms_norm_inplace_stepped_views(dtype, hidden_size):
    rows = 4
    x_base = torch.full(
        (rows, hidden_size * 2), -9.0, dtype=dtype, device=flag_gems.device
    )
    r_base = torch.full(
        (rows, hidden_size * 2), -7.0, dtype=dtype, device=flag_gems.device
    )
    x_base[:, ::2] = torch.randn(
        (rows, hidden_size), dtype=dtype, device=flag_gems.device
    )
    r_base[:, ::2] = torch.randn(
        (rows, hidden_size), dtype=dtype, device=flag_gems.device
    )
    x = x_base[:, ::2]
    residual = r_base[:, ::2]
    weight = torch.randn((hidden_size,), dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_out, ref_new_residual = _torch_fused_add_rms_norm(
        utils.to_reference(x, True),
        utils.to_reference(residual, True),
        [hidden_size],
        weight=utils.to_reference(weight, True),
        eps=eps,
    )

    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        x, residual, [hidden_size], weight=weight, eps=eps
    )

    assert res_out is x
    assert res_new_residual is residual
    assert res_out.data_ptr() == x_base.data_ptr()
    assert res_new_residual.data_ptr() == r_base.data_ptr()
    utils.gems_assert_close(x, ref_out, dtype)
    utils.gems_assert_close(residual, ref_new_residual, dtype)
    assert torch.equal(
        x_base[:, 1::2],
        torch.full((rows, hidden_size), -9.0, dtype=dtype, device=flag_gems.device),
    )
    assert torch.equal(
        r_base[:, 1::2],
        torch.full((rows, hidden_size), -7.0, dtype=dtype, device=flag_gems.device),
    )


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "layout",
    [
        "transposed_2d",
        "mixed_x_contig",
        "mixed_r_contig",
        "stepped_1d",
        "stepped_3d",
        "permuted_3d",
        "multidim_norm_stepped",
    ],
)
def test_fused_add_rms_norm_inplace_noncontiguous_layouts(dtype, layout):
    eps = 1e-5
    if layout == "transposed_2d":
        x = torch.randn((8, 4), dtype=dtype, device=flag_gems.device).t()
        residual = torch.randn((8, 4), dtype=dtype, device=flag_gems.device).t()
        norm_shape = [8]
    elif layout == "mixed_x_contig":
        x = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
        residual = torch.randn((4, 16), dtype=dtype, device=flag_gems.device)[:, ::2]
        norm_shape = [8]
    elif layout == "mixed_r_contig":
        x = torch.randn((4, 16), dtype=dtype, device=flag_gems.device)[:, ::2]
        residual = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
        norm_shape = [8]
    elif layout == "stepped_1d":
        x = torch.randn((16,), dtype=dtype, device=flag_gems.device)[::2]
        residual = torch.randn((16,), dtype=dtype, device=flag_gems.device)[::2]
        norm_shape = [8]
    elif layout == "stepped_3d":
        x = torch.randn((2, 3, 16), dtype=dtype, device=flag_gems.device)[:, :, ::2]
        residual = torch.randn((2, 3, 16), dtype=dtype, device=flag_gems.device)[
            :, :, ::2
        ]
        norm_shape = [8]
    elif layout == "permuted_3d":
        x = torch.randn((3, 2, 8), dtype=dtype, device=flag_gems.device).transpose(0, 1)
        residual = torch.randn(
            (3, 2, 8), dtype=dtype, device=flag_gems.device
        ).transpose(0, 1)
        norm_shape = [8]
    elif layout == "multidim_norm_stepped":
        x = torch.randn((3, 2, 8), dtype=dtype, device=flag_gems.device)[:, :, ::2]
        residual = torch.randn((3, 2, 8), dtype=dtype, device=flag_gems.device)[
            :, :, ::2
        ]
        norm_shape = [2, 4]

    weight = torch.randn(norm_shape, dtype=dtype, device=flag_gems.device)
    ref_out, ref_new_residual = _torch_fused_add_rms_norm(
        utils.to_reference(x, True),
        utils.to_reference(residual, True),
        norm_shape,
        weight=utils.to_reference(weight, True),
        eps=eps,
    )

    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        x, residual, norm_shape, weight=weight, eps=eps
    )

    assert res_out is x
    assert res_new_residual is residual
    utils.gems_assert_close(x, ref_out, dtype)
    utils.gems_assert_close(residual, ref_new_residual, dtype)


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_add_rms_norm_same_storage_views(dtype):
    eps = 1e-5
    weight = torch.randn((8,), dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)

    # Disjoint chunks sharing one storage
    buf = torch.randn((2, 4, 8), dtype=dtype, device=flag_gems.device)
    x = buf[0]
    residual = buf[1]
    ref_out, ref_res = _torch_fused_add_rms_norm(
        utils.to_reference(x, True),
        utils.to_reference(residual, True),
        [8],
        weight=ref_weight,
        eps=eps,
    )
    out, new_res = flag_gems.fused_add_rms_norm(
        x, residual, [8], weight=weight, eps=eps
    )
    assert out is x and new_res is residual
    utils.gems_assert_close(x, ref_out, dtype)
    utils.gems_assert_close(residual, ref_res, dtype)

    # Interleaved non-contiguous views sharing one storage
    interleaved = torch.randn((4, 16), dtype=dtype, device=flag_gems.device)
    x = interleaved[:, ::2]
    residual = interleaved[:, 1::2]
    ref_out, ref_res = _torch_fused_add_rms_norm(
        utils.to_reference(x, True),
        utils.to_reference(residual, True),
        [8],
        weight=ref_weight,
        eps=eps,
    )
    out, new_res = flag_gems.fused_add_rms_norm(
        x, residual, [8], weight=weight, eps=eps
    )
    assert out is x and new_res is residual
    utils.gems_assert_close(x, ref_out, dtype)
    utils.gems_assert_close(residual, ref_res, dtype)

    # Overlapping views sharing one storage: residual written then x written
    overlap = torch.randn((4, 12), dtype=dtype, device=flag_gems.device)
    x = overlap[:, :8]
    residual = overlap[:, 4:12]
    ref_out, ref_res = _torch_fused_add_rms_norm(
        utils.to_reference(x, True),
        utils.to_reference(residual, True),
        [8],
        weight=ref_weight,
        eps=eps,
    )
    expected_overlap = overlap.clone()
    expected_overlap[:, 4:12] = ref_res.to(dtype=dtype, device=flag_gems.device)
    expected_overlap[:, :8] = ref_out.to(dtype=dtype, device=flag_gems.device)
    out, new_res = flag_gems.fused_add_rms_norm(
        x, residual, [8], weight=weight, eps=eps
    )
    assert out is x and new_res is residual
    utils.gems_assert_close(overlap, utils.to_reference(expected_overlap, True), dtype)

    # Identical tensor passed as both x and residual
    same = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    ref_out, _ = _torch_fused_add_rms_norm(
        utils.to_reference(same, True),
        utils.to_reference(same, True),
        [8],
        weight=ref_weight,
        eps=eps,
    )
    out, new_res = flag_gems.fused_add_rms_norm(same, same, [8], weight=weight, eps=eps)
    assert out is same and new_res is same
    utils.gems_assert_close(same, ref_out, dtype)


@pytest.mark.fused_add_rms_norm
def test_fused_add_rms_norm_empty_and_zero_stride():
    empty_x = torch.empty((0, 8), dtype=torch.float32, device=flag_gems.device)
    empty_r = torch.empty((0, 8), dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)
    out, res = flag_gems.fused_add_rms_norm(empty_x, empty_r, [8], weight=weight)
    assert out is empty_x and res is empty_r

    x_expanded = torch.randn(
        (1, 8), dtype=torch.float32, device=flag_gems.device
    ).expand(4, 8)
    residual = torch.randn((4, 8), dtype=torch.float32, device=flag_gems.device)
    residual_orig = residual.clone()
    with pytest.raises(RuntimeError):
        flag_gems.fused_add_rms_norm(x_expanded, residual, [8], weight=weight)
    assert torch.equal(residual, residual_orig)
