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

try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_OP = getattr(tex, "dswiglu", None)
except ImportError:
    TE_OP = None
except RuntimeError as te_import_error:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the whole
    # module uncollectable.  The TE reference op has no GCU implementation
    # (torch aten/TE not supported on this backend), so skip the module on
    # enflame with the real cause instead of failing collection for every
    # operator of the run.
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: transformer-engine metapackage has no framework "
            f"extension ({te_import_error}); the TE reference op is not "
            "supported on this backend (torch aten/TE not supported on GCU)",
            allow_module_level=True,
        )
    if flag_gems.vendor_name == "kunlunxin" and "cudnn shared object not found" in str(
        te_import_error
    ):
        # This P800 image ships TE without cuDNN. Use the existing KLX reference.
        TE_OP = None
    else:
        raise


def generate_input(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.randn(shape, dtype=dtype, device=device).contiguous()


def filter_valid_shapes(shapes: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    valid_shapes = []
    for shape in shapes:
        if not shape:
            continue
        if shape[-1] % 2 == 0:
            valid_shapes.append(shape)
    return valid_shapes


VALID_POINTWISE_SHAPES = filter_valid_shapes(utils.SWIGLU_SPECIAL_SHAPES)

# KLX row-plan regression shapes: last dim 2*N with 512 <= N <= 2048 and
# M*N > 65536 selects dswiglu_row_kernel.  Kept KLX-only so the other
# backends keep their original shape grid unchanged.
KLX_ROW_SHAPES = (
    [(256, 1024), (128, 2048), (64, 4096)]
    if flag_gems.vendor_name == "kunlunxin"
    else []
)
VALID_POINTWISE_SHAPES = VALID_POINTWISE_SHAPES + KLX_ROW_SHAPES


def _reference_dswiglu(
    grad_output: torch.Tensor, input_tensor: torch.Tensor, quantizer=None
) -> torch.Tensor:
    """High-precision (fp64) reference for dSwiGLU backward.

    ``dSwiGLU(a, b)`` with ``a = input[..., :N]``, ``b = input[..., N:]`` has
    ``grad_a = grad_output * b * d_silu(a)`` and ``grad_b = grad_output * silu(a)``
    with ``silu(x) = x * sigmoid(x)`` and
    ``d_silu(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))``.

    Takes the same arguments as TransformerEngine's entry point so it can stand
    in for it when TE is not installed.
    """
    n = input_tensor.shape[-1] // 2
    a = input_tensor[..., :n].to(torch.float64)
    b = input_tensor[..., n:].to(torch.float64)
    g = grad_output.to(torch.float64)

    sig = torch.sigmoid(a)
    silu = a * sig
    d_silu = sig + a * sig * (1.0 - sig)

    grad_a = g * b * d_silu
    grad_b = g * silu
    return torch.cat([grad_a, grad_b], dim=-1)


def _reference_dswiglu_te_chain(
    grad_output: torch.Tensor, input_tensor: torch.Tensor, quantizer=None
) -> torch.Tensor:
    """Input-dtype TE chain fallback for kunlunxin when TE is unavailable.

    The KLX kernel intentionally reproduces TransformerEngine's chained
    element-precision rounding (sigmoid, 1-s, x1*(1-s), 1+, multiply).  The
    fp64 reference rounds only once, which exceeds the fp16/bf16 tolerance at
    the cancellation points; evaluate the same independent chain on CPU in
    the input dtype instead.
    """
    device = input_tensor.device
    inp = input_tensor.cpu()
    grad_out = grad_output.cpu()
    x1, x2 = torch.chunk(inp, 2, dim=-1)
    sig = torch.sigmoid(x1)
    swish_grad = sig * (1 + x1 * (1 - sig))
    grad_a = (grad_out * x2) * swish_grad
    grad_b = grad_out * (x1 * sig)
    return torch.cat([grad_a, grad_b], dim=-1).to(device)


if TE_OP is None:
    # TransformerEngine is not installed: bind the KLX TE-chain reference for
    # kunlunxin and the fp64 torch reference for the other backends.
    TE_OP = (
        _reference_dswiglu_te_chain
        if flag_gems.vendor_name == "kunlunxin"
        else _reference_dswiglu
    )


@pytest.mark.dswiglu
@pytest.mark.parametrize("shape", VALID_POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_dswiglu(shape: tuple[int, ...], dtype: torch.dtype):
    torch.manual_seed(42)
    device = flag_gems.device

    input_tensor = generate_input(shape, dtype, device)

    grad_shape = list(shape)
    grad_shape[-1] = grad_shape[-1] // 2
    grad_output = generate_input(tuple(grad_shape), dtype, device)

    if flag_gems.vendor_name == "kunlunxin":
        te_grad_input = TE_OP(grad_output, input_tensor).to(device)
    else:
        te_grad_input = TE_OP(grad_output, input_tensor, quantizer=None).to(device)
    te_grad_input = utils.to_reference(te_grad_input)

    fg_grad_input = flag_gems.dswiglu(grad_output, input_tensor, quantizer=None)

    utils.gems_assert_close(fg_grad_input, te_grad_input, dtype)


@pytest.mark.dswiglu
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin large-magnitude bf16 regression",
)
def test_dswiglu_large_magnitude_bf16():
    torch.manual_seed(42)
    device = flag_gems.device

    n = 16
    # Finite bf16 magnitudes beyond the Veltkamp split range (FLT_MAX /
    # 65537 ~= 5.2e33), including large negative gates where sigmoid(a) == 0
    # and t1 == 1 so the unbounded operand reaches _rne directly.
    a = torch.tensor(
        [
            -3e38,
            -1e38,
            -1e36,
            -1e35,
            -1e34,
            -1e20,
            1e34,
            1e38,
            3e38,
            -20.0,
            -1.0,
            0.0,
            1.0,
            20.0,
            2.0,
            -2.0,
        ],
        dtype=torch.bfloat16,
    ).to(device)
    b = torch.randn((n,), dtype=torch.bfloat16, device=device)
    input_tensor = torch.cat([a, b]).unsqueeze(0)
    grad_output = torch.randn((1, n), dtype=torch.bfloat16, device=device)

    te_grad_input = TE_OP(grad_output, input_tensor).to(device)
    te_grad_input = utils.to_reference(te_grad_input)

    fg_grad_input = flag_gems.dswiglu(grad_output, input_tensor, quantizer=None)

    utils.gems_assert_close(fg_grad_input, te_grad_input, torch.bfloat16)


@pytest.mark.dswiglu
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin fp16 negative-gate regression",
)
def test_dswiglu_fp16_negative_gate():
    torch.manual_seed(42)
    device = flag_gems.device

    n = 16
    # fp16 sigmoid subnormals/underflow: sigmoid(-20) rounds to 0 and
    # sigmoid(-10) is subnormal in fp16; large linear inputs expose both.
    a = torch.tensor(
        [
            -20.0,
            -10.0,
            -9.0,
            -8.0,
            -30.0,
            -15.0,
            -3.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            3.0,
            -5.0,
            -12.0,
            -25.0,
            4.0,
        ],
        dtype=torch.float16,
    ).to(device)
    b = torch.full((n,), 65504.0, dtype=torch.float16, device=device)
    input_tensor = torch.cat([a, b]).unsqueeze(0)
    grad_output = torch.full((1, n), 0.5, dtype=torch.float16, device=device)

    te_grad_input = TE_OP(grad_output, input_tensor).to(device)
    te_grad_input = utils.to_reference(te_grad_input)

    fg_grad_input = flag_gems.dswiglu(grad_output, input_tensor, quantizer=None)

    utils.gems_assert_close(fg_grad_input, te_grad_input, torch.float16)
