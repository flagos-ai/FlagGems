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

    TE_OP = getattr(tex, "dgeglu", None)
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
    raise


def _reference_dgeglu(
    grad_output: torch.Tensor, input_tensor: torch.Tensor, quantizer=None
) -> torch.Tensor:
    """High-precision (fp64) reference for dGeGLU backward.

    ``dGeGLU(a, b)`` with ``a = input[..., :N]``, ``b = input[..., N:]`` has
    ``grad_a = grad_output * d_gelu(a) * b`` and ``grad_b = grad_output * gelu(a)``
    where ``gelu`` uses the tanh approximation
    ``gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * x * (1 + 0.044715 * x^2)))``.

    Takes the same arguments as TransformerEngine's entry point so it can stand
    in for it. Used where the native call cannot serve as a reference: when TE
    is not installed, and on kunlunxin, whose vendored TransformerEngine takes
    the output dtype as its third argument instead of a quantizer (TE's own
    fp16/bf16 output also rounds at low precision anyway).
    """
    n = input_tensor.shape[-1] // 2
    a = input_tensor[..., :n].to(torch.float64)
    b = input_tensor[..., n:].to(torch.float64)
    g = grad_output.to(torch.float64)

    sqrt_2_over_pi = 0.79788456
    tanh_inner = torch.tanh(sqrt_2_over_pi * a * (1.0 + 0.044715 * a**2))
    gelu_a = 0.5 * a * (1.0 + tanh_inner)

    sech2 = 1.0 - tanh_inner**2
    d_gelu_a = 0.5 * (1.0 + tanh_inner) + 0.5 * a * sech2 * sqrt_2_over_pi * (
        1.0 + 3.0 * 0.044715 * a**2
    )

    grad_a = g * b * d_gelu_a
    grad_b = g * gelu_a
    return torch.cat([grad_a, grad_b], dim=-1)


if TE_OP is None:
    # TransformerEngine is not installed: bind the fp64 torch reference in
    # place of the TE entry point so the accuracy test runs instead of skipping.
    TE_OP = _reference_dgeglu


@pytest.mark.dgeglu
@pytest.mark.parametrize("shape", utils.GLU_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_dgeglu(shape, dtype):
    input_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    grad_output_shape = list(shape)
    grad_output_shape[-1] //= 2
    grad_output = torch.randn(
        tuple(grad_output_shape), dtype=dtype, device=flag_gems.device
    )

    if flag_gems.vendor_name == "enflame":
        # GCU has no fp64: torch silently promotes Double to Float on the
        # device, so the fp64 reference must be built on CPU to stay exact.
        ref_out = _reference_dgeglu(grad_output.cpu(), input_tensor.cpu())
    elif flag_gems.vendor_name == "kunlunxin":
        ref_out = _reference_dgeglu(
            utils.to_reference(grad_output, True),
            utils.to_reference(input_tensor, True),
        )
    else:
        ref_out = utils.to_reference(TE_OP(grad_output, input_tensor, None))

    res_out = flag_gems.dgeglu(grad_output, input_tensor)
    utils.gems_assert_close(res_out, ref_out, dtype)
