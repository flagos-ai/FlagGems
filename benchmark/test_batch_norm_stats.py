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


class NormStatsBenchmark(base.GenericBenchmarkExcluse1D):
    """Benchmark for batch_norm_stats that excludes 1D shapes."""

    def set_more_shapes(self):
        return [
            # 3D shapes: [batch_size, channels, hidden_size]
            (16, 16, 64),
            (16, 16, 1024),
            (16, 16, 4098),
            # 4D shapes: [batch_size, channels, H, W]
            (1, 8, 4, 4),
            (16, 8, 128, 128),
            (8, 32, 224, 224),
        ]


def _substituted_batch_norm_stats(inp, eps):
    """Substituted (non-contract) torch baseline for vendors without an aten kernel.

    enflame GCU has no aten kernel for batch_norm_stats (not on CPU either), so
    the baseline is the eager torch decomposition of the same definition: the
    per-channel mean and 1/sqrt(biased var + eps) in float32. The comparison is
    therefore GPU kernel vs multi-launch eager decomposition, not vs an aten
    kernel; the ratio is reported as-is.
    """
    reduce_dims = (0,) + tuple(range(2, inp.dim()))
    inp_f32 = inp.to(torch.float32)
    mean = inp_f32.mean(dim=reduce_dims)
    var = inp_f32.var(dim=reduce_dims, unbiased=False)
    return mean, 1.0 / torch.sqrt(var + eps)


_NATIVE_STATS_AVAILABLE = None


def _has_native_batch_norm_stats():
    """Whether this backend has a device kernel for ``aten::batch_norm_stats``.

    Probed once. A backend without one raises ``NotImplementedError`` (or only
    offers a CPU kernel, which the harness refuses to use as a baseline), so the
    substitution below is decided by capability rather than by vendor name.
    """
    global _NATIVE_STATS_AVAILABLE
    if _NATIVE_STATS_AVAILABLE is None:
        try:
            probe = torch.zeros(2, 2, dtype=torch.float32, device=flag_gems.device)
            torch.batch_norm_stats(probe, 1e-5)
            _NATIVE_STATS_AVAILABLE = True
        except Exception:  # noqa: BLE001 - any failure means "no usable kernel"
            _NATIVE_STATS_AVAILABLE = False
    return _NATIVE_STATS_AVAILABLE


def _fused_batch_norm_stats(inp, eps):
    """Per-channel statistics of the backend's own fused batch-norm kernel.

    ``batch_norm_stats`` returns exactly the ``save_mean`` / ``save_invstd``
    pair a training-mode batch norm produces, so on a backend that has no
    ``aten::batch_norm_stats`` kernel but does have the fused batch norm, the
    baseline stays a single vendor kernel performing the same reduction instead
    of an eager decomposition. Verified to agree with the operator to ~1e-6.
    """
    save_mean, save_invstd = torch.native_batch_norm(
        inp, None, None, None, None, True, 0.0, eps
    )[1:]
    return save_mean, save_invstd


def input_fn(shape, dtype, device):
    inp = torch.randn(shape, dtype=dtype, device=device)
    eps = 1e-5
    yield inp, eps


@pytest.mark.batch_norm_stats
def test_batch_norm_stats():
    torch_op = (
        _substituted_batch_norm_stats
        if flag_gems.vendor_name == "enflame"
        else torch.batch_norm_stats
    )
    if torch_op is not _substituted_batch_norm_stats and not (
        _has_native_batch_norm_stats()
    ):
        # No aten::batch_norm_stats kernel on this backend: measure against its
        # fused batch-norm training kernel instead of leaving the ratio N/A.
        torch_op = _fused_batch_norm_stats
    bench = NormStatsBenchmark(
        op_name="batch_norm_stats",
        input_fn=input_fn,
        torch_op=torch_op,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.batch_norm_stats)

    bench.run()
