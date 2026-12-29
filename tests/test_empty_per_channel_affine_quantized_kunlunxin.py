# Copyright 2026, The FlagOS Contributors.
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
"""Kunlunxin accuracy tests for ``aten::_empty_per_channel_affine_quantized``.

The shared suite in ``tests/test_empty_per_channel_affine_quantized.py`` calls
the exported ``flag_gems._empty_per_channel_affine_quantized`` directly.  These
Kunlunxin-specific cases instead exercise the full ATen redispatch path through
``torch._empty_per_channel_affine_quantized`` with a scoped ``only_enable``
registration covering both the factory and ``to_copy``, so the nested
``aten::_to_copy`` on the quantizer ``scales`` runs the FlagGems Kunlunxin
short-vector copy kernel.

The ``small_scale`` regression reproduces the slow path where copying a small
``float32``/``float64`` scale tensor fell back to a tiny tile.  The file is
module-level skipped on non-Kunlunxin backends so collecting it elsewhere does
not trigger unrelated vendor failures.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

pytestmark = [
    pytest.mark.empty_per_channel_affine_quantized,
    pytest.mark.skipif(
        not IS_KUNLUNXIN,
        reason="kunlunxin-only quantized empty redispatch regression tests",
    ),
]

_QUANTIZED_DTYPES = [torch.quint8, torch.qint8, torch.qint32]

# Shapes cover the ordinary 2-D/4-D cases plus a zero-extent output.
_SHAPES = [(2, 4), (3, 8), (2, 3, 4, 5), (0, 4)]


def _ref(size, **kwargs):
    return torch.ops.aten._empty_per_channel_affine_quantized.default(size, **kwargs)


# Tests must not call ``flag_gems.use_gems()`` (banned by
# tools/ci_checks/check_kernelgen_tests.py), so scope the same registrar to a
# private Library instead.  Registering ``to_copy`` as well lets the native
# factory's nested ``aten::_to_copy`` on ``scales`` dispatch to FlagGems.
_GEMS_SCOPE_OPS = ["_empty_per_channel_affine_quantized", "to_copy"]


def _gems(size, **kwargs):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=_GEMS_SCOPE_OPS)
        return torch._empty_per_channel_affine_quantized(size, **kwargs)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


def _scales(n, device, dtype=torch.float64):
    return (torch.arange(1, n + 1, dtype=dtype, device=device) * 0.25).contiguous()


def _zero_points(n, device, dtype=torch.int64):
    return torch.zeros(n, dtype=dtype, device=device)


def _assert_matches_reference(res, ref, *, size, dtype, axis, scales, zero_points):
    """Check the metadata contract shared by the result and the reference."""
    assert tuple(res.shape) == tuple(size)
    assert res.dtype == dtype
    assert res.device == ref.device
    assert res.layout == ref.layout
    assert res.is_quantized

    assert res.qscheme() == ref.qscheme()
    assert res.q_per_channel_axis() == ref.q_per_channel_axis() == axis

    # Read the qparams back through the aten accessors the op is expected to
    # feed, not only through the Tensor methods.
    res_scales = torch.ops.aten.q_per_channel_scales(res)
    res_zps = torch.ops.aten.q_per_channel_zero_points(res)
    ref_scales = torch.ops.aten.q_per_channel_scales(ref)
    ref_zps = torch.ops.aten.q_per_channel_zero_points(ref)

    utils.gems_assert_equal(res_scales.to(torch.float64), ref_scales.to(torch.float64))
    utils.gems_assert_equal(res_zps.to(torch.float64), ref_zps.to(torch.float64))
    utils.gems_assert_equal(res_scales.to(torch.float64), scales.to(torch.float64))
    utils.gems_assert_equal(res_zps.to(torch.float64), zero_points.to(torch.float64))

    # The int representation exists and has the requested shape; its contents
    # are uninitialized and intentionally not compared.
    int_repr = res.int_repr()
    assert tuple(int_repr.shape) == tuple(size)
    assert int_repr.device == res.device


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: fp64 cases are skipped; quantized scales/zero_points need fp64 device tensors",
)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", _QUANTIZED_DTYPES)
def test_empty_per_channel_affine_quantized(shape, dtype):
    if utils.TO_CPU:
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    axis = 1
    scales = _scales(shape[axis], flag_gems.device)
    zero_points = _zero_points(shape[axis], flag_gems.device)

    ref_out = _ref(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        device=flag_gems.device,
    )
    res_out = _gems(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        device=flag_gems.device,
    )

    _assert_matches_reference(
        res_out,
        ref_out,
        size=shape,
        dtype=dtype,
        axis=axis,
        scales=scales,
        zero_points=zero_points,
    )
    assert res_out.qscheme() == torch.per_channel_affine


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: fp64 cases are skipped; quantized scales/zero_points need fp64 device tensors",
)
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_empty_per_channel_affine_quantized_axis(axis):
    if utils.TO_CPU:
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    shape = (4, 6)
    channel = shape[axis]
    scales = _scales(channel, flag_gems.device)
    zero_points = _zero_points(channel, flag_gems.device)

    res_out = _gems(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=torch.quint8,
        device=flag_gems.device,
    )

    assert res_out.q_per_channel_axis() == axis
    assert res_out.qscheme() == torch.per_channel_affine
    utils.gems_assert_equal(
        torch.ops.aten.q_per_channel_scales(res_out).to(torch.float64),
        scales.to(torch.float64),
    )
    utils.gems_assert_equal(
        torch.ops.aten.q_per_channel_zero_points(res_out).to(torch.float64),
        zero_points.to(torch.float64),
    )


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: fp64 cases are skipped; quantized scales/zero_points need fp64 device tensors",
)
def test_empty_per_channel_affine_quantized_float_zero_points():
    if utils.TO_CPU:
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    shape = (2, 4)
    scales = _scales(shape[1], flag_gems.device)
    zero_points = torch.full(
        (shape[1],), 0.5, dtype=torch.float32, device=flag_gems.device
    )

    ref_out = _ref(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.qint8,
        device=flag_gems.device,
    )
    res_out = _gems(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.qint8,
        device=flag_gems.device,
    )

    assert res_out.qscheme() == torch.per_channel_affine_float_qparams
    assert res_out.qscheme() == ref_out.qscheme()
    utils.gems_assert_equal(
        torch.ops.aten.q_per_channel_zero_points(res_out).to(torch.float32),
        zero_points,
    )


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: fp64 cases are skipped; quantized scales/zero_points need fp64 device tensors",
)
def test_empty_per_channel_affine_quantized_memory_format():
    if utils.TO_CPU:
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    shape = (2, 3, 4, 5)
    scales = _scales(shape[1], flag_gems.device)
    zero_points = _zero_points(shape[1], flag_gems.device)

    ref_out = _ref(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.quint8,
        device=flag_gems.device,
        memory_format=torch.channels_last,
    )
    res_out = _gems(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.quint8,
        device=flag_gems.device,
        memory_format=torch.channels_last,
    )

    assert res_out.stride() == ref_out.stride()
    assert res_out.is_contiguous(memory_format=torch.channels_last)


def test_empty_per_channel_affine_quantized_rejects_string_memory_format():
    shape = (2, 4)
    scales = torch.ones(shape[1], dtype=torch.float64)
    zero_points = torch.zeros(shape[1], dtype=torch.int64)

    # ``memory_format`` must be a ``torch.memory_format``.  The ATen packet
    # rejects a string during argument casting; the Python binding used by
    # ``_gems`` rejects it one step earlier with TypeError.
    with pytest.raises(RuntimeError):
        _ref(
            list(shape),
            scales=scales,
            zero_points=zero_points,
            axis=1,
            dtype=torch.quint8,
            memory_format="contiguous_format",
        )
    with pytest.raises((RuntimeError, TypeError)):
        _gems(
            list(shape),
            scales=scales,
            zero_points=zero_points,
            axis=1,
            dtype=torch.quint8,
            memory_format="contiguous_format",
        )


@pytest.mark.parametrize("n_channels", [64, 128])
@pytest.mark.parametrize("scales_dtype", [torch.float64, torch.float32])
def test_empty_per_channel_affine_quantized_small_scale(n_channels, scales_dtype):
    if utils.TO_CPU:
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    shape = (4, n_channels)
    scales = _scales(n_channels, flag_gems.device, dtype=scales_dtype)
    zero_points = _zero_points(n_channels, flag_gems.device)

    ref_out = _ref(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.quint8,
        device=flag_gems.device,
    )
    res_out = _gems(
        list(shape),
        scales=scales,
        zero_points=zero_points,
        axis=1,
        dtype=torch.quint8,
        device=flag_gems.device,
    )

    _assert_matches_reference(
        res_out,
        ref_out,
        size=shape,
        dtype=torch.quint8,
        axis=1,
        scales=scales,
        zero_points=zero_points,
    )
    assert res_out.qscheme() == torch.per_channel_affine
