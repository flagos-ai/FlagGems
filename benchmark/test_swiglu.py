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

from . import base, consts, utils

try:
    import torch_npu

    NPU_SWIGLU = getattr(torch_npu, "npu_swiglu", None)
except ImportError:
    torch_npu = None
    NPU_SWIGLU = None

# Note: Importing transformer_engine (especially in some versions like py 3.10) may automatically
# configure the Root Logger (adding handlers). This may cause subsequent `logging.basicConfig`
# calls (used by FlagGems benchmark) to be ignored/no-op, leading to missing result log files.
# See: https://github.com/NVIDIA/TransformerEngine/issues/1065
try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_OP = getattr(tex, "swiglu")
    TE_AVAILABLE = True
    GEMS_OP = getattr(flag_gems, "swiglu")
except ImportError:
    TE_AVAILABLE = False
    TE_OP = None
    GEMS_OP = None
except RuntimeError as te_import_error:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the module
    # uncollectable.  enflame has no TE extension, so it measures against the
    # eager torch composition instead (see `test_swiglu`); every other vendor
    # keeps failing loudly because it is expected to ship a TE baseline.
    if flag_gems.vendor_name != "enflame":
        raise
    TE_IMPORT_ERROR = te_import_error
    TE_AVAILABLE = False
    TE_OP = None
    GEMS_OP = None


try:
    from lightop.activation import silu_and_mul_opt as LIGHTOP_SILU_AND_MUL_OPT
except ImportError:
    LIGHTOP_SILU_AND_MUL_OPT = None


def _te_swiglu(inp, fp8_meta_tensor=None):
    """TE swiglu; kunlunxin TE requires an explicit otype (DType)."""
    if flag_gems.vendor_name == "kunlunxin":
        otype = {
            torch.float16: tex.DType.kFloat16,
            torch.bfloat16: tex.DType.kBFloat16,
            torch.float32: tex.DType.kFloat32,
        }[inp.dtype]
        return TE_OP(inp, None, otype=otype)
    return TE_OP(inp, None)


@pytest.mark.swiglu
def test_swiglu():
    if TE_AVAILABLE and TE_OP is not None and GEMS_OP is not None:
        bench = base.TexGluForwardBenchmark(
            op_name="swiglu",
            torch_op=_te_swiglu,
            gems_op=GEMS_OP,
            dtypes=consts.FLOAT_DTYPES,
        )
    elif flag_gems.vendor_name == "enflame":
        # enflame GCU: no TransformerEngine/torch_npu baseline exists, so the
        # reference is the eager torch composition of the same math.  This
        # branch only changes what the enflame benchmark measures and leaves the
        # TE/torch_npu paths of the other vendors untouched.
        bench = base.TexGluForwardBenchmark(
            op_name="swiglu",
            torch_op=enflame_swiglu_golden,
            gems_op=flag_gems.swiglu,
            dtypes=consts.FLOAT_DTYPES,
        )
    elif NPU_SWIGLU is not None:
        # Ascend: TransformerEngine is unavailable, so the golden is torch_npu.
        bench = SwigluBenchmark(
            op_name="swiglu",
            input_fn=utils.unary_input_fn,
            torch_op=npu_swiglu_golden,
            gems_op=flag_gems.swiglu,
            dtypes=consts.FLOAT_DTYPES,
        )
    elif flag_gems.vendor_name == "hygon":
        # Hygon: prefer vllm-plugin-das / lightop fused kernel when installed;
        # fall back gracefully to pure PyTorch on clean CI / kanban images.
        hygon_ref = (
            lightop_swiglu_golden
            if LIGHTOP_SILU_AND_MUL_OPT is not None
            else torch_swiglu_golden
        )
        bench = SwigluBenchmark(
            op_name="swiglu",
            input_fn=utils.unary_input_fn,
            torch_op=hygon_ref,
            gems_op=flag_gems.swiglu,
            dtypes=consts.FLOAT_DTYPES,
        )
    else:
        pytest.skip(
            "neither TransformerEngine 'swiglu' nor torch_npu.npu_swiglu is available"
        )
    bench.run()


# swiglu splits the last dim in half, so it must be even; shapes come from
# core_shapes.yaml like other ops.
def npu_swiglu_golden(input_tensor: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_swiglu(input_tensor, dim=-1)


def enflame_swiglu_golden(input_tensor: torch.Tensor, quantizer=None) -> torch.Tensor:
    """Eager torch SwiGLU: silu on the gate half times the shift half."""
    gate, shift = input_tensor.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * shift


def lightop_swiglu_golden(input_tensor: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (*input_tensor.shape[:-1], input_tensor.shape[-1] // 2),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    LIGHTOP_SILU_AND_MUL_OPT(out, input_tensor)
    return out


def torch_swiglu_golden(input_tensor: torch.Tensor) -> torch.Tensor:
    x1, x2 = input_tensor.float().chunk(2, dim=-1)
    out = torch.nn.functional.silu(x1) * x2
    return out if input_tensor.dtype == torch.float32 else out.to(input_tensor.dtype)


class SwigluBenchmark(base.GenericBenchmark):
    """Filters out shapes with an odd last dim, which swiglu cannot accept."""

    def set_more_shapes(self):
        return [s for s in super().set_more_shapes() if s[-1] % 2 == 0]
