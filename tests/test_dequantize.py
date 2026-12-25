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

# Dequantize operator tests
# Dequantize input is always a quantized tensor (torch.qint8);
# output is always torch.float32. No FLOAT_DTYPES parametrization needed.
# Typical shapes for quantized tensor dequantization testing. The first five
# keep the original 2D grid; the rest extend coverage to the 0/1/3/4/5-D
# model-like shapes from the coverage spec.
QUANT_SHAPES = [
    (4, 4),
    (16, 32),
    (32, 64),
    (64, 128),
    (1024, 1024),
    (),
    (1,),
    (256,),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("scale", [0.1, 0.01, 0.5])
@pytest.mark.parametrize("zero_point", [0, 10, -20])
@pytest.mark.parametrize("qdtype", [torch.qint8, torch.quint8])
def test_dequantize(shape, scale, zero_point, qdtype):
    # quint8 tensors use a zero_point offset of 128 internally, so the caller
    # passes a non-negative zero_point to keep the round-trip representable.
    if qdtype == torch.quint8:
        zero_point = abs(zero_point)

    # Create quantized tensor
    fp_tensor = torch.randn(shape, device="cpu")
    q_tensor = torch.quantize_per_tensor(
        fp_tensor, scale=scale, zero_point=zero_point, dtype=qdtype
    ).to(flag_gems.device)

    ref_q_tensor = utils.to_reference(q_tensor)

    # Reference dequantize
    ref_out = torch.dequantize(ref_q_tensor)

    # GEMS dequantize
    res_out = flag_gems.dequantize(q_tensor)

    # Output is always float32
    utils.gems_assert_close(res_out, ref_out, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Extended coverage: shape dims 0-5, quantized value ranges, scale/zp edges.
# ---------------------------------------------------------------------------

# The input is a quantized tensor (qint8/quint8), so the "dtype" axis of the
# coverage spec is fixed; the same coverage comes from sweeping the int_repr
# domain and the (scale, zero_point) parameter space instead.
QUANT_SHAPES_ALL_DIMS = [
    (),
    (1,),
    (256,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
] + QUANT_SHAPES


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("qdtype", [torch.qint8, torch.quint8])
@pytest.mark.parametrize("shape", QUANT_SHAPES_ALL_DIMS)
def test_dequantize_all_dims(shape, qdtype):
    # Zero tensor: isolates the zero_point offset from the value contribution.
    fp_tensor = torch.zeros(shape, device="cpu")
    q_tensor = torch.quantize_per_tensor(
        fp_tensor, scale=0.1, zero_point=0, dtype=qdtype
    ).to(flag_gems.device)

    ref_out = torch.dequantize(utils.to_reference(q_tensor))
    res_out = flag_gems.dequantize(q_tensor)

    assert res_out.dtype == torch.float32
    assert res_out.shape == torch.Size(shape)
    utils.gems_assert_close(res_out, ref_out, dtype=torch.float32)


# int_repr value grids: the five spec ranges mapped onto the qint8 domain.
QINT8_VALUE_RANGES = [
    ("[-1,1]", -1, 1),
    ("[0,1]", 0, 1),
    ("[-1,0]", -1, 0),
    ("[0,max]", 0, 127),
    ("[min,0]", -128, 0),
]


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("rng", QINT8_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("scale", [1e-8, 0.1, 100.0])
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15), (16, 128, 64, 60)])
def test_dequantize_int_repr_value_ranges(shape, scale, rng):
    # Build a qint8 tensor whose int_repr spans the given grid, then dequantize;
    # reference is the int_repr * scale identity (zero_point = 0).
    _, lo, hi = rng
    int_repr = torch.randint(lo, hi + 1, shape, dtype=torch.int8)
    q_tensor = torch._make_per_tensor_quantized_tensor(
        int_repr, scale=scale, zero_point=0
    ).to(flag_gems.device)

    ref_out = torch.dequantize(utils.to_reference(q_tensor))
    res_out = flag_gems.dequantize(q_tensor)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("zero_point", [0, 128, 255])
@pytest.mark.parametrize("shape", [(256,), (1024, 1024)])
def test_dequantize_quint8_full_range(shape, zero_point):
    # quint8 covers [0, 255]; the zero_point shift must not lose the offset.
    int_repr = torch.randint(0, 256, shape, dtype=torch.uint8)
    q_tensor = torch._make_per_tensor_quantized_tensor(
        int_repr, scale=0.05, zero_point=zero_point
    ).to(flag_gems.device)

    ref_out = torch.dequantize(utils.to_reference(q_tensor))
    res_out = flag_gems.dequantize(q_tensor)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("scale", [1e-8, 0.1, 100.0])
@pytest.mark.parametrize("qdtype", [torch.qint8, torch.quint8])
def test_dequantize_extreme_scale(scale, qdtype):
    # Very small/large scales multiply the full int8 range; the kernel must
    # match ATen's fp32 math across the whole representable magnitude span.
    zero_point = 0 if qdtype == torch.qint8 else 128
    fp_tensor = torch.randn(256, device="cpu")
    q_tensor = torch.quantize_per_tensor(
        fp_tensor, scale=scale, zero_point=zero_point, dtype=qdtype
    ).to(flag_gems.device)

    ref_out = torch.dequantize(utils.to_reference(q_tensor))
    res_out = flag_gems.dequantize(q_tensor)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.dequantize
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
def test_dequantize_int_repr_extremes():
    # int_repr at the int8 edges (±128 quantization of the full domain) and the
    # exact zero point must both survive the (x - zp) * scale arithmetic.
    for int_repr, scale, zp in [
        (torch.full((256,), -128, dtype=torch.int8), 0.1, 0),
        (torch.full((256,), 127, dtype=torch.int8), 0.1, 0),
        (torch.full((256,), 0, dtype=torch.int8), 0.1, 0),
        (torch.full((256,), 127, dtype=torch.int8), 0.5, -20),
    ]:
        q_tensor = torch._make_per_tensor_quantized_tensor(
            int_repr, scale=scale, zero_point=zp
        ).to(flag_gems.device)

        ref_out = torch.dequantize(utils.to_reference(q_tensor))
        res_out = flag_gems.dequantize(q_tensor)

        utils.gems_assert_close(res_out, ref_out, torch.float32)
