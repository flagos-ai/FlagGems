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

# (rows, candidates, k). Sparse attention rows are query tokens in a prefill
# chunk or batch times query tokens per request in decode. Candidates are KV
# positions. Router rows are tokens and candidates are experts.
_SERVING_TOPK_SHAPES = {
    "sparse-indexer-prefill": [
        (32, 4096, 2048),
        (128, 16384, 2048),
        (256, 65536, 2048),
    ],
    "sparse-indexer-decode": [
        (1, 8192, 2048),
        (8, 32769, 2048),
        (32, 131072, 2048),
        (64, 65536, 2048),
    ],
    "moe-router-prefill": [
        (256, 8, 2),
        (512, 32, 4),
        (1024, 128, 4),
        (4096, 256, 8),
    ],
    "moe-router-decode": [
        (1, 8, 2),
        (8, 32, 4),
        (32, 128, 4),
        (128, 256, 8),
    ],
}


class TopKServingBenchmark(base.GenericBenchmark2DOnly):
    aggregate_results_by_dtype = True

    def __init__(self, workload, **kwargs):
        super().__init__(**kwargs)
        self.workload = workload

    def set_shapes(self, shape_file_path=None):
        self.shapes = _SERVING_TOPK_SHAPES[self.workload]


class TopKBenchmark(base.GenericBenchmark2DOnly):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (64, 64),
            (4096, 4096),
            (10000, 256),
            (10000, 65536),
            (4, 128),
            (8, 256),
            (64, 128, 8),
            (64, 1024, 32),
            (64, 8192, 128),
            (8, 2047, 8),
            (128, 4096, 128),
            (64, 16385, 2048),
            (1, 1000000, 2048),
            (128, 32768, 256),
            ((4, 128, 64), 5),
            ((4, 128, 64), 64),
            ((8, 512, 32), 32),
            ((16, 1024, 256), 256),
        ]
        if flag_gems.vendor_name == "kunlunxin":
            self.shapes.extend([(64, 256, 1), (1024, 1024, 1)])


class TopKAscendBenchmark(base.GenericBenchmark2DOnly):
    # Spec (from FlagTree measurements): fp32, sorted=True, seg_len=4096,
    # do_bench_npu warmup=2, active=5. S = num segments per row follows from
    # N / 4096.
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            ((1, 8192), 2048),
            ((1, 16384), 2048),
            ((1, 65536), 4096),
            ((2, 8192), 64),
            ((2, 131072), 64),
            ((2, 262144), 32),
            ((4, 8192), 128),
            ((4, 8192), 512),
            ((4, 8192), 1024),
            ((4, 131072), 128),
            ((4, 131072), 4096),
            ((8, 65536), 4096),
            ((8, 524288), 1024),
            ((16, 8192), 64),
            ((16, 8192), 128),
            ((16, 16384), 256),
            ((16, 16384), 8192),
            ((16, 65536), 256),
            ((16, 65536), 4096),
            ((16, 131072), 1024),
            ((16, 131072), 4096),
            ((16, 524288), 128),
            ((32, 8192), 512),
            ((32, 32768), 128),
            ((32, 65536), 4096),
            ((32, 262144), 64),
            ((32, 524288), 1024),
            ((48, 16384), 128),
            ((48, 16384), 256),
            ((48, 131072), 8192),
            ((48, 262144), 8192),
            ((48, 524288), 8192),
        ]


def _input_fn(shape, dtype, device):
    if len(shape) == 2 and isinstance(shape[0], (tuple, list)):
        x_shape, k = shape
    elif len(shape) == 3:
        m, n, k = shape
        x_shape = (m, n)
    else:
        x_shape, k = shape, min(5, shape[-1])
    x = torch.randn(x_shape, device=device, dtype=dtype)
    if flag_gems.vendor_name == "kunlunxin":
        yield x, k, -1
    else:
        yield {"x": x, "k": k, "dim": -1},
    # TODO:  Currently only support sorted == True and only support topk in last dimension
    # if Config.bench_level == BenchLevel.COMPREHENSIVE:
    #     k = 5 if shape[0] > 5 else shape[0]
    #     yield {"x": x, "k": k, "dim": 0},
    #     yield {"x": x, "k": k, "dim": -1, "sorted": False},


def _ascend_input_fn(shape, dtype, device):
    if isinstance(shape[0], (tuple, list)):
        x_shape, k = shape
    else:
        x_shape, k = shape, (5 if shape[-1] > 5 else shape[-1])
    x = torch.randn(x_shape, device=device, dtype=dtype)
    yield {"x": x, "k": k},


@pytest.mark.topk
def test_topk():
    if flag_gems.vendor_name == "ascend":
        from packaging.version import Version
        from torch_npu.npu.utils import get_cann_version

        if Version(get_cann_version()) < Version("9.1.0"):
            pytest.skip("Ascend DSA topk benchmark requires CANN >= 9.1.0")

        # DSA topk has no dim/largest args and is called directly (base.py
        # skips use_gems when gems_op is given); torch.topk(x, k) defaults to
        # last-dim largest=True on both sides.
        bench = TopKAscendBenchmark(
            op_name="topk",
            input_fn=_ascend_input_fn,
            torch_op=torch.topk,
            gems_op=flag_gems.topk,
            dtypes=[torch.float32],
        )
    else:
        bench = TopKBenchmark(
            op_name="topk",
            input_fn=_input_fn,
            torch_op=torch.topk,
            # Kunlunxin excludes topk from the default use_gems dispatch.
            gems_op=flag_gems.topk if flag_gems.vendor_name == "kunlunxin" else None,
            dtypes=consts.FLOAT_DTYPES,
        )

    bench.run()


@pytest.mark.topk
@pytest.mark.parametrize("workload", _SERVING_TOPK_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend DSA TopK uses the dedicated benchmark above",
)
def test_topk_serving(workload):
    bench = TopKServingBenchmark(
        workload=workload,
        op_name="topk",
        input_fn=_input_fn,
        torch_op=torch.topk,
        dtypes=[torch.float32, torch.bfloat16],
    )
    bench.run()
