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
from flag_gems import hc_head_fused_kernel, hc_head_fused_kernel_ref

try:
    from vllm.model_executor.layers.mhc import (
        _hc_head_fused_kernel as _vllm_hc_head_fused,
    )

    HAS_VLLM = True
except (ImportError, AttributeError):
    # the vLLM mhc module raises AttributeError at import time on a backend without tilelang
    # (e.g. GCU); kept consistent with tests/test_mhc_ops.py so that the whole benchmark
    # collection does not fail (a collection error turns the pytest exit code into 1).
    HAS_VLLM = False
# ``hc_split_sinkhorn`` is not exported by this source tree's ``flag_gems``,
# which makes the whole module uncollectable and turns the run's exit code into
# 1. Skip the module on the enflame backend with the real cause instead of
# failing collection for every operator of the run.
try:
    from flag_gems import (
        hc_split_sinkhorn,
        mhc_bwd,
        mhc_bwd_ref,
        mhc_post,
        mhc_pre,
        sinkhorn_forward,
    )
except ImportError as missing_op_error:
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: flag_gems does not export the mHC entry points this "
            f"module imports ({missing_op_error}); test and public ops are out "
            "of sync, not a GCU operator limitation",
            allow_module_level=True,
        )
    raise
from flag_gems.deprecated.mhc.hc_split_sinkhorn import mhc_split_sinkhorn_torch_ref
from flag_gems.deprecated.mhc.mhc_post import mhc_post_ref
from flag_gems.deprecated.mhc.mhc_pre import mhc_pre_ref

from . import base


class MHCPostBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, H"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (4096, 1280),
            (4096, 2560),
            (4096, 7168),
        ]

    def get_input_iter(self, dtype):
        for n, h in self.shapes:
            hc_mult = 4
            x = torch.randn((n, h), dtype=torch.bfloat16, device=self.device)
            residual = torch.randn(
                (n, hc_mult, h), dtype=torch.bfloat16, device=self.device
            )
            post_layer_mix = torch.randn(
                (n, hc_mult, 1), dtype=torch.float32, device=self.device
            )
            comb_res_mix = torch.randn(
                (n, hc_mult, hc_mult), dtype=torch.float32, device=self.device
            )
            yield x, residual, post_layer_mix, comb_res_mix


@pytest.mark.mhc_post
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mhc_post():
    bench = MHCPostBenchmark(
        op_name="mhc_post",
        torch_op=base.torch_reference(mhc_post_ref),
        gems_op=mhc_post,
        dtypes=[torch.bfloat16],
    )
    bench.run()


class MHCPreBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, hidden_size"

    def __init__(self, *args, hc_mult=4, sinkhorn_repeat=10, **kwargs):
        self.hc_mult = hc_mult
        self.sinkhorn_repeat = sinkhorn_repeat
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (512, 1280),
            (512, 2560),
            (512, 4096),
            (1024, 1280),
            (1024, 2560),
            (1024, 4096),
            (2048, 1280),
            (2048, 2560),
            (2048, 4096),
            (8192, 1280),
            (8192, 2560),
            (8192, 4096),
        ]

    def get_input_iter(self, dtype):
        for n, hidden_size in self.shapes:
            hc_mult = self.hc_mult
            hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
            device = self.device

            torch.manual_seed(42)
            residual = (
                torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device)
                .mul(1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
                .bfloat16()
            )
            fn = (
                torch.randn(
                    (hc_mult3, hc_mult, hidden_size), dtype=torch.float, device=device
                )
                * 1e-4
                * (1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
            ).flatten(1, 2)
            hc_scale = torch.randn((3,), dtype=torch.float, device=device) * 0.1
            hc_base = torch.randn((hc_mult3,), dtype=torch.float, device=device) * 0.1

            yield (
                residual,
                fn,
                hc_scale,
                hc_base,
                1e-6,  # rms_eps
                1e-6,  # hc_pre_eps
                1e-6,  # hc_sinkhorn_eps
                1.0,  # hc_post_mult_value
                self.sinkhorn_repeat,
            )


@pytest.mark.mhc_pre
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mhc_pre():
    bench = MHCPreBenchmark(
        op_name="mhc_pre",
        torch_op=base.torch_reference(mhc_pre_ref),
        gems_op=mhc_pre,
        dtypes=[torch.bfloat16],
    )
    bench.run()


class MHCSplitSinkhornBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, seqlen"

    def __init__(self, *args, hc_mult=4, sinkhorn_iters=20, eps=1e-6, **kwargs):
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (8, 16, 4),
            (32, 64, 4),
            (128, 128, 4),
            (256, 256, 4),
            (8, 16, 2),
            (32, 64, 2),
            (128, 128, 2),
            (256, 256, 2),
        ]

    def get_input_iter(self, dtype):
        for batch, seqlen, hc_mult in self.shapes:
            mix_hc = (2 + hc_mult) * hc_mult
            device = self.device

            torch.manual_seed(42)
            mixes = torch.randn(
                (batch, seqlen, mix_hc), dtype=torch.float32, device=device
            )
            hc_scale = torch.randn((3,), dtype=torch.float32, device=device) * 0.1
            hc_base = torch.randn((mix_hc,), dtype=torch.float32, device=device) * 0.1

            yield mixes, hc_scale, hc_base, hc_mult, self.sinkhorn_iters, self.eps


@pytest.mark.hc_split_sinkhorn_forward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_hc_split_sinkhorn_forward():
    bench = MHCSplitSinkhornBenchmark(
        op_name="hc_split_sinkhorn_forward",
        torch_op=base.torch_reference(mhc_split_sinkhorn_torch_ref),
        dtypes=[torch.float32],
    )
    bench.set_gems(hc_split_sinkhorn)
    bench.run()


class MHCBwdBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "seqlen, n_stream"

    def __init__(self, *args, n_stream=4, sinkhorn_iters=20, **kwargs):
        self.n_stream = n_stream
        self.sinkhorn_iters = sinkhorn_iters
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (256, 4),
            (1024, 4),
            (4096, 4),
            (8192, 4),
            (16384, 4),
            (65536, 4),
        ]

    def get_input_iter(self, dtype):
        for seqlen, n_stream in self.shapes:
            device = self.device
            torch.manual_seed(42)

            dist = torch.distributions.uniform.Uniform(0.0, 4.0)
            M = dist.sample((seqlen, n_stream, n_stream)).to(device)
            R, _P = sinkhorn_forward(M, iters=self.sinkhorn_iters)
            dR = torch.randn_like(R)

            yield R.detach(), dR


@pytest.mark.mhc_bwd
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mhc_bwd():
    bench = MHCBwdBenchmark(
        op_name="mhc_bwd",
        torch_op=base.torch_reference(mhc_bwd_ref),
        gems_op=mhc_bwd,
        dtypes=[torch.float32],
    )
    bench.run()


class HCHeadFusedBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, hidden_size"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 1280, 4),
            (4, 2560, 4),
            (16, 4096, 4),
            (64, 7168, 4),
            (256, 1280, 2),
            (256, 1280, 4),
            (512, 1280, 2),
            (512, 1280, 4),
            (512, 2560, 2),
            (512, 2560, 4),
            (1024, 2560, 2),
            (1024, 2560, 4),
            (2048, 4096, 2),
            (2048, 4096, 4),
            (4096, 4096, 2),
            (4096, 4096, 4),
        ]

    def get_input_iter(self, dtype):
        for n, hidden_size, hc_mult in self.shapes:
            device = self.device
            torch.manual_seed(42)
            hs_flat = torch.randn((n, hc_mult, hidden_size), dtype=dtype, device=device)
            fn = torch.randn(
                (hc_mult, hc_mult * hidden_size), dtype=torch.float32, device=device
            )
            hc_scale = torch.randn((1,), dtype=torch.float32, device=device) * 0.1
            hc_base = torch.randn((hc_mult,), dtype=torch.float32, device=device) * 0.1
            out = torch.empty((n, hidden_size), dtype=dtype, device=device)

            yield hs_flat, fn, hc_scale, hc_base, out, hidden_size, 1e-6, 1e-6, hc_mult


def _hc_head_fused_kernel_ref(
    hs_flat, fn, hc_scale, hc_base, out, hidden_size, rms_eps, hc_eps, hc_mult
):
    _vllm_hc_head_fused(
        hs_flat, fn, hc_scale, hc_base, out, hidden_size, rms_eps, hc_eps, hc_mult
    )
    return out


@pytest.mark.hc_head_fused_kernel
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.skipif(
    not HAS_VLLM and flag_gems.vendor_name != "kunlunxin",
    reason="vLLM not available",
)
def test_hc_head_fused_kernel():
    if flag_gems.vendor_name == "kunlunxin":
        torch_op = base.torch_reference(hc_head_fused_kernel_ref)
    else:
        torch_op = _hc_head_fused_kernel_ref
    bench = HCHeadFusedBenchmark(
        op_name="hc_head_fused_kernel",
        torch_op=torch_op,
        gems_op=hc_head_fused_kernel,
        dtypes=[torch.bfloat16],
    )
    bench.run()
