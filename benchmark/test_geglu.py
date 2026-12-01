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

from . import base, consts

# Note: Importing transformer_engine (especially in some versions like py 3.10) may automatically
# configure the Root Logger (adding handlers). This may cause subsequent `logging.basicConfig`
# calls (used by FlagGems benchmark) to be ignored/no-op, leading to missing result log files.
# See: https://github.com/NVIDIA/TransformerEngine/issues/1065
try:
    from transformer_engine.pytorch import cpp_extensions as tex

    try:
        from transformer_engine.pytorch import DType as TEDType
    except ImportError:
        from transformer_engine.pytorch.cpp_extensions import DType as TEDType

    TE_OP = getattr(tex, "geglu", None)
    TE_AVAILABLE = True
    GEMS_OP = getattr(flag_gems, "geglu", None)
    TORCH_TO_TE_DTYPE = {
        torch.float32: TEDType.kFloat32,
        torch.float16: TEDType.kFloat16,
        torch.bfloat16: TEDType.kBFloat16,
    }
except ImportError:
    TE_AVAILABLE = False
    TE_OP = None
    GEMS_OP = None
    TORCH_TO_TE_DTYPE = {}
except RuntimeError:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the module
    # uncollectable.  enflame has no TE extension, so it measures against the
    # eager torch composition instead (see `test_geglu`); every other vendor
    # keeps failing loudly because it is expected to ship a TE baseline.
    if flag_gems.vendor_name != "enflame":
        raise
    TE_AVAILABLE = False
    TE_OP = None
    GEMS_OP = None
    TORCH_TO_TE_DTYPE = {}


def te_geglu(inp, quantizer=None):
    if base.vendor_name == "kunlunxin":
        return TE_OP(inp, None, None, TORCH_TO_TE_DTYPE[inp.dtype])
    return TE_OP(inp, None)


def enflame_geglu_golden(input_tensor: torch.Tensor, quantizer=None) -> torch.Tensor:
    """Eager torch GeGLU: tanh-GELU on the gate half times the shift half."""
    gate, shift = input_tensor.chunk(2, dim=-1)
    gate_f32 = gate.to(torch.float32)
    inner = 0.79788456 * gate_f32 * (1.0 + 0.044715 * gate_f32 * gate_f32)
    gelu_gate = 0.5 * gate_f32 * (1.0 + torch.tanh(inner))
    return (gelu_gate * shift.to(torch.float32)).to(input_tensor.dtype)


@pytest.mark.geglu
def test_geglu():
    if TE_AVAILABLE and TE_OP is not None and GEMS_OP is not None:
        bench = base.TexGluForwardBenchmark(
            op_name="geglu",
            torch_op=te_geglu,
            gems_op=GEMS_OP,
            dtypes=consts.FLOAT_DTYPES,
        )
    elif flag_gems.vendor_name == "enflame":
        # enflame GCU: no TransformerEngine baseline exists, so the reference
        # is the eager torch composition of the same math.  This branch only
        # changes what the enflame benchmark measures and leaves the TE paths
        # of the other vendors untouched.
        bench = base.TexGluForwardBenchmark(
            op_name="geglu",
            torch_op=enflame_geglu_golden,
            gems_op=flag_gems.geglu,
            dtypes=consts.FLOAT_DTYPES,
        )
    else:
        pytest.skip(
            "neither TransformerEngine 'geglu' nor a vendor baseline is available"
        )
    bench.run()
