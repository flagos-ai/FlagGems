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
from _pytest.mark.structures import Mark, MarkDecorator

import flag_gems

from . import base, consts

# ``_batch_norm_with_update_functional`` starts with an underscore, and ``pytest.mark``
# refuses to generate a marker via attribute access for such names. Register it
# directly on the MarkGenerator so ``@pytest.mark._batch_norm_with_update_functional`` and
# ``-m _batch_norm_with_update_functional`` both work.
# The private ``_ispytest=True`` keyword is rejected by the pytest shipped in
# this environment, which makes the whole module uncollectable and turns the
# run's exit code into 1. Skip the module on the enflame backend with the real
# cause instead of failing collection for every operator of the run.
try:
    setattr(
        pytest.mark,
        "_batch_norm_with_update_functional",
        MarkDecorator(
            Mark("_batch_norm_with_update_functional", (), {}, _ispytest=True),
            _ispytest=True,
        ),
    )
except TypeError as mark_api_error:
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: pytest rejects Mark(..., _ispytest=True) in this "
            f"environment ({mark_api_error}); collection-only pytest API "
            "mismatch, not a GCU operator limitation",
            allow_module_level=True,
        )
    raise


class NormBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return [
            # 3D shapes represented as [batch_size, channels, hidden_size]
            (16, 16, 64),
            (16, 16, 1024),
            (16, 16, 4098),
            # 4D shapes represented as [batch_size, channels, H, W]
            (1, 8, 4, 4),
            (16, 8, 128, 128),
        ]


def batch_norm_with_update_functional_input_fn(shape, dtype, device):
    C = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn((C,), dtype=dtype, device=device)
    bias = torch.randn((C,), dtype=dtype, device=device)
    running_mean = torch.randn((C,), dtype=dtype, device=device)
    running_var = torch.abs(torch.randn((C,), dtype=dtype, device=device)) + 0.1
    momentum = 0.1
    eps = 1e-5
    yield inp, weight, bias, running_mean, running_var, momentum, eps


@pytest.mark.batch_norm_with_update_functional
def test__batch_norm_with_update_functional():
    def batch_norm_with_update_functional_input_fn_wrapper(shape, dtype, device):
        C = shape[1]
        inp = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn((C,), dtype=dtype, device=device)
        bias = torch.randn((C,), dtype=dtype, device=device)
        running_mean = torch.randn((C,), dtype=dtype, device=device)
        running_var = torch.abs(torch.randn((C,), dtype=dtype, device=device)) + 0.1
        momentum = 0.1
        eps = 1e-5
        yield inp, weight, bias, running_mean, running_var, momentum, eps

    bench = NormBenchmark(
        input_fn=batch_norm_with_update_functional_input_fn_wrapper,
        op_name="_batch_norm_with_update_functional",
        torch_op=torch.ops.aten._batch_norm_with_update_functional,
        dtypes=consts.FLOAT_DTYPES,
    )
    if flag_gems.vendor_name == "kunlunxin":
        # Registered entry point: the ``flag_gems.ops`` submodule holds the
        # vendor-agnostic kernel, which does not lower on XPU; ``flag_gems.<op>``
        # resolves to the Kunlunxin override, i.e. the path the accuracy test
        # uses.  Other backends keep the submodule binding they benchmarked so
        # far.
        gems_bn = flag_gems._batch_norm_with_update_functional
    else:
        from flag_gems.ops._batch_norm_with_update_functional import (
            _batch_norm_with_update_functional as gems_bn,
        )

    bench.set_gems(gems_bn)
    bench.run()
