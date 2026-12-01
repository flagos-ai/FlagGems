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
    from transformer_engine.pytorch.constants import TE_DType

    TE_OP = getattr(tex, "dgeglu", None)
    TE_AVAILABLE = True
except ImportError:
    TE_AVAILABLE = False
    TE_OP = None
    TE_DType = None
except RuntimeError:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the module
    # uncollectable.  enflame has no TE extension, so it measures against the
    # eager torch composition instead (see `test_dgeglu`); every other vendor
    # keeps failing loudly because it is expected to ship a TE baseline.
    if flag_gems.vendor_name != "enflame":
        raise
    TE_AVAILABLE = False
    TE_OP = None
    TE_DType = None


def _te_dgeglu(grad_output, inp, quantizer=None):
    # TransformerEngine's dgeglu takes an extra argument that the benchmark
    # carries for signature compatibility.  Upstream TE takes a quantizer there
    # and accepts ``None`` (which is what the benchmark passes); the version
    # vendored for kunlunxin takes the output dtype instead.
    if flag_gems.vendor_name == "kunlunxin":
        return TE_OP(grad_output, inp, TE_DType[inp.dtype])
    return TE_OP(grad_output, inp, quantizer)


def enflame_dgeglu_golden(grad_output, inp, quantizer=None):
    """Eager torch dGeGLU: gradients of the tanh-GELU gate half times shift half."""
    gate, shift = inp.chunk(2, dim=-1)
    a = gate.to(torch.float32)
    g = grad_output.to(torch.float32)
    b = shift.to(torch.float32)
    inner = 0.79788456 * a * (1.0 + 0.044715 * a * a)
    t = torch.tanh(inner)
    gelu_a = 0.5 * a * (1.0 + t)
    sech2 = 1.0 - t * t
    d_gelu = 0.5 * (1.0 + t) + 0.5 * a * sech2 * 0.79788456 * (
        1.0 + 3.0 * 0.044715 * a * a
    )
    grad_a = g * b * d_gelu
    grad_b = g * gelu_a
    return torch.cat([grad_a, grad_b], dim=-1).to(inp.dtype)


@pytest.mark.dgeglu
def test_dgeglu():
    if TE_AVAILABLE and TE_OP is not None:
        bench = base.TexGluBackwardBenchmark(
            op_name="dgeglu",
            torch_op=_te_dgeglu,
            gems_op=flag_gems.dgeglu,
            dtypes=consts.FLOAT_DTYPES,
            # TODO(Qiming): Is this flag correct?
            is_backward=False,
        )
    elif flag_gems.vendor_name == "enflame":
        # enflame GCU: no TransformerEngine baseline exists, so the reference
        # is the eager torch composition of the same math.  This branch only
        # changes what the enflame benchmark measures and leaves the TE paths
        # of the other vendors untouched.
        bench = base.TexGluBackwardBenchmark(
            op_name="dgeglu",
            torch_op=enflame_dgeglu_golden,
            gems_op=flag_gems.dgeglu,
            dtypes=consts.FLOAT_DTYPES,
            is_backward=False,
        )
    else:
        pytest.skip(
            "neither TransformerEngine 'dgeglu' nor a vendor baseline is available"
        )
    bench.run()
