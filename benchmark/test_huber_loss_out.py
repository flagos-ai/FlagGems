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


def huber_loss_out_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    target = utils.generate_tensor_input(shape, dtype, device)
    out = torch.empty((), dtype=dtype, device=device)
    yield inp, target, {"out": out}

    if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
        for reduction in ("mean", "sum", "none"):
            out_shape = shape if reduction == "none" else ()
            out = torch.empty(out_shape, dtype=dtype, device=device)
            yield inp, target, {"reduction": reduction, "out": out}


@pytest.mark.huber_loss_out
def test_huber_loss_out():
    bench = base.GenericBenchmark2DOnly(
        op_name="huber_loss_out",
        input_fn=huber_loss_out_input_fn,
        torch_op=torch.ops.aten.huber_loss.out,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.huber_loss_out)
    bench.run()
