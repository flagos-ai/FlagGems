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

from . import base


def _gems_qr_out(A, out=None, mode="reduced"):
    # adapt torch.linalg.qr's `out=(Q, R)` convention to the gems op signature
    Q, R = out
    return flag_gems.linalg_qr_out(A, mode, Q=Q, R=R)


# All three torch.linalg.qr modes are benchmarked (the accuracy tests cover
# the same set): reduced (default), complete, r (R only).  For wide inputs
# (m < n) complete coincides with reduced (k = m), so every mode is valid
# for every shape.
# Shapes come from the linalg_qr / linalg_qr_out entries in core_shapes.yaml.
QR_MODES = ["reduced", "complete", "r"]

# fp64 is only benchmarked on backends that support it.
QR_DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    QR_DTYPES.append(torch.float64)


def _qr_out_shapes(shape, mode):
    """Output (Q, R) shapes of torch.linalg.qr's out= variant per mode."""
    *batch, m, n = shape
    k = min(m, n)
    if mode == "complete":
        return (*batch, m, m), (*batch, m, n)
    if mode == "r":
        return (0,), (*batch, k, n)
    return (*batch, m, k), (*batch, k, n)


def _make_qr_input_fn(mode):
    def input_fn(shape, dtype, device):
        shape = tuple(shape)
        yield torch.randn(shape, dtype=dtype, device=device), {"mode": mode}

    return input_fn


def _make_qr_out_input_fn(mode):
    def input_fn(shape, dtype, device):
        shape = tuple(shape)
        A = torch.randn(shape, dtype=dtype, device=device)
        Qshape, Rshape = _qr_out_shapes(shape, mode)
        Q = torch.empty(Qshape, dtype=dtype, device=device)
        R = torch.empty(Rshape, dtype=dtype, device=device)
        yield A, {"out": (Q, R), "mode": mode}

    return input_fn


class QRGenericBenchmark(base.GenericBenchmark):
    """GenericBenchmark for linalg_qr with shapes from core_shapes.yaml only.

    The base class merges generic 1D/2D/3D extra shapes (e.g. (2**28,)) that
    are not valid QR inputs (A must have at least 2 dimensions), so the
    generic extras are disabled here.
    """

    def set_more_shapes(self):
        return []

    def record_shapes(self, *args, **kwargs):
        """Expose the collected baseline key (``<shape>_<mode>``) to the lookup.

        On kunlunxin the three QR modes share the same input tensor, so the
        generic tensor-shape signature cannot tell them apart, and the
        collected baseline records store the mode under
        ``config.inputs.kwargs`` (which the signature/scalar fallback does not
        read).  Supplying the explicit key the collector used makes the
        --base-data lookup match.  Other backends keep the original
        ``benchmark.base.Benchmark.record_shapes`` result unchanged.
        """
        detail = super().record_shapes(*args, **kwargs)
        if flag_gems.vendor_name != "kunlunxin":
            return detail
        try:
            shape = tuple(int(d) for d in args[0].shape)
            mode = kwargs.get("mode", "reduced")
            key = "x".join(str(d) for d in shape) + "_" + str(mode)
            return {"baseline_key": key, "tensors": detail}
        except Exception:
            return detail


@pytest.mark.skip_native(
    vendors=["enflame", "kunlunxin"],
    reason=(
        "no usable native baseline: torch_gcu (enflame) has no PrivateUse1 kernel for "
        "aten::linalg_qr, and on P800 (kunlunxin) the native linalg_qr is pathologically "
        "slow (256x256 ~2 ms but 512x512 >180 s and 4096x4 complete >65 s, both killed), "
        "so the cross-chip H800 baseline is used"
    ),
)
@pytest.mark.linalg_qr
@pytest.mark.parametrize("mode", QR_MODES)
def test_linalg_qr(mode):
    bench = QRGenericBenchmark(
        op_name="linalg_qr",
        input_fn=_make_qr_input_fn(mode),
        torch_op=torch.ops.aten.linalg_qr,
        gems_op=flag_gems.linalg_qr,
        dtypes=QR_DTYPES,
    )
    bench.run()


@pytest.mark.skip_native(
    vendors=["enflame", "kunlunxin"],
    reason=(
        "no usable native baseline: torch_gcu (enflame) has no PrivateUse1 kernel for "
        "aten::linalg_qr, and on P800 (kunlunxin) the native linalg_qr is pathologically "
        "slow (256x256 ~2 ms but 512x512 >180 s and 4096x4 complete >65 s, both killed), "
        "so the cross-chip H800 baseline is used"
    ),
)
@pytest.mark.linalg_qr_out
@pytest.mark.parametrize("mode", QR_MODES)
def test_linalg_qr_out(mode):
    bench = QRGenericBenchmark(
        op_name="linalg_qr_out",
        input_fn=_make_qr_out_input_fn(mode),
        torch_op=torch.linalg.qr,
        gems_op=_gems_qr_out,
        dtypes=QR_DTYPES,
    )
    bench.run()
