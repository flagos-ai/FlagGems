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

from flag_gems.runtime import device
from flag_gems.utils import shape_utils


def test_c_contiguous_stride_normal():
    shape = (2, 3, 4)
    assert shape_utils.c_contiguous_stride(shape) == (12, 4, 1)


def test_c_contiguous_stride_with_zero_size():
    shape = (2, 0, 4)
    assert shape_utils.c_contiguous_stride(shape) == (4, 4, 1)


def test_f_contiguous_stride_normal():
    shape = (2, 3, 4)
    assert shape_utils.f_contiguous_stride(shape) == (1, 2, 6)


def test_f_contiguous_stride_with_zero_size():
    shape = (2, 0, 4)
    assert shape_utils.f_contiguous_stride(shape) == (1, 2, 2)


def test_ordered_stride_normal():
    shape = (2, 3, 4)
    stride_order = (0, 2, 1)
    ref_stride = (1, 8, 2)
    assert shape_utils.ordered_stride(shape, stride_order) == ref_stride


def test_ordered_stride_with_zero_size():
    shape = (2, 3, 0)
    stride_order = (0, 2, 1)
    ref_stride = (1, 2, 2)
    assert shape_utils.ordered_stride(shape, stride_order) == ref_stride


def test_stride_order():
    strides = (8, 16, 1)
    assert shape_utils.stride_order(strides) == [2, 0, 1]


def test_all_the_same_shape_empty():
    assert shape_utils.all_the_same_shape([])


def test_all_the_same_shape1():
    xs = [torch.randn(2, 3) for _ in range(3)]
    assert shape_utils.all_the_same_shape(xs)


def test_all_the_same_shape2():
    xs = [torch.randn(2, 3) for _ in range(3)] + [
        torch.randn(
            10,
        )
    ]
    assert shape_utils.all_the_same_shape(xs) is False


def test_all_the_same_stride_empty():
    assert shape_utils.all_the_same_stride([])


def test_all_the_same_stride1():
    xs = [torch.randn(2, 3) for _ in range(3)]
    assert shape_utils.all_the_same_stride(xs)


def test_all_the_same_stride2():
    xs = [torch.randn(2, 3) for _ in range(3)] + [
        torch.randn(
            10,
        )
    ]
    assert shape_utils.all_the_same_stride(xs) is False


def test_all_c_contiguous_empty():
    assert shape_utils.all_c_contiguous([])


def test_all_c_contiguous1():
    xs = [torch.randn(3, 4), torch.randn(2, 3)]
    assert shape_utils.all_c_contiguous(xs)


def test_heuristics_for_tile_size():
    shape = (10000, 10000, 10)
    tile_sizes = (1, 256, 16)
    assert shape_utils.heuristics_for_tile_size(4096, *shape) == tile_sizes


def test_heuristics_for_num_warps():
    if device.vendor_name == "cambricon":
        assert shape_utils.heuristics_for_num_warps(1024) == 1
        assert shape_utils.heuristics_for_num_warps(2048) == 1
        assert shape_utils.heuristics_for_num_warps(4096) == 1
    elif device.vendor_name == "metax":
        assert shape_utils.heuristics_for_num_warps(1024) == 4
        assert shape_utils.heuristics_for_num_warps(1025) == 8
        assert shape_utils.heuristics_for_num_warps(2048) == 8
        assert shape_utils.heuristics_for_num_warps(4096) == 8
    elif device.vendor_name in ("enflame", "mthreads"):
        assert shape_utils.heuristics_for_num_warps(1024) == 4
        assert shape_utils.heuristics_for_num_warps(2048) == 4
        assert shape_utils.heuristics_for_num_warps(4096) == 4
        if device.vendor_name == "mthreads":
            assert shape_utils.heuristics_for_num_warps(255) == 1
            assert shape_utils.heuristics_for_num_warps(256) == 4
    elif device.vendor_name == "sunrise":
        assert shape_utils.heuristics_for_num_warps(1024) == 8
        assert shape_utils.heuristics_for_num_warps(2048) == 16
        assert shape_utils.heuristics_for_num_warps(4096) == 32
    else:
        assert shape_utils.heuristics_for_num_warps(1024) == 4
        assert shape_utils.heuristics_for_num_warps(2048) == 8
        assert shape_utils.heuristics_for_num_warps(4096) == 16


def test_nvidia_pointwise_warps(monkeypatch):
    from types import SimpleNamespace

    from flag_gems.utils import codegen_config_utils as config

    nvidia = SimpleNamespace(vendor=config.vendors.NVIDIA)
    monkeypatch.setattr(config, "device", nvidia)
    policy = config.get_heuristics_for_num_warps_fn()
    for tile, expected in [(1, 1), (32, 1), (64, 2), (128, 4), (2048, 8), (4096, 16)]:
        assert policy(tile) == expected
        assert shape_utils.heuristics_for_num_warps(tile) == expected

    # A backend without a dedicated policy keeps the previous default.
    monkeypatch.setattr(config, "device", SimpleNamespace(vendor=object()))
    assert shape_utils.heuristics_for_num_warps(64) == 4


def test_compute_stride_contiguous():
    # A contiguous operand views into any compatible split.
    assert shape_utils.computeStride((2, 3, 4), (12, 4, 1), (6, 4)) == (4, 1)
    assert shape_utils.computeStride((2, 3, 4), (12, 4, 1), (24,)) == (1,)


def test_compute_stride_transposed_is_not_viewable():
    # (16, 4096) over strides (1, 16) spans two chunks: flatten cannot view it.
    assert shape_utils.computeStride((16, 4096), (1, 16), (65536,)) is None


def test_compute_stride_keeps_transposed_layout():
    assert shape_utils.computeStride((16, 4096), (1, 16), (16, 64, 64)) == (1, 1024, 16)


def test_compute_stride_unit_dims_any_stride():
    # Size-1 new dims are valid regardless of the surrounding stride.
    assert shape_utils.computeStride((4, 6), (6, 1), (1, 24)) == (24, 1)
    assert shape_utils.computeStride((4, 1, 6), (6, 6, 1), (24,)) == (1,)


def test_compute_stride_scalar_and_empty():
    assert shape_utils.computeStride((), (), (1, 1)) == (1, 1)
    assert shape_utils.computeStride((0, 4), (4, 1), (0, 4)) == (4, 1)
    assert shape_utils.computeStride((0, 4), (4, 1), (0, 2, 2)) == (4, 2, 1)


def test_compute_stride_matches_torch_view():
    # The port must agree with aten::view on both the decision and the strides.
    cases = [
        ((2, 3, 4), (12, 4, 1)),
        ((4, 6), (6, 1)),
        ((6, 4), (1, 6)),
        ((4, 1, 6), (6, 6, 1)),
        ((8, 3, 2), (12, 2, 1)),
    ]
    for oldshape, oldstride in cases:
        for newshape in [(24,), (6, 4), (2, 12), (4, 6), (1, 24), (24, 1)]:
            stride = shape_utils.computeStride(oldshape, oldstride, newshape)
            probe = torch.empty_strided(oldshape, oldstride)
            try:
                viewed = probe.view(newshape)
                # Some runtimes retry view() on a contiguous copy. Only an
                # alias of the original nonempty tensor is a valid view here.
                expected = (
                    viewed.stride() if viewed.data_ptr() == probe.data_ptr() else None
                )
            except RuntimeError:
                expected = None
            assert (stride is None) == (expected is None), (oldshape, newshape)
            if stride is not None:
                assert stride == expected


@pytest.mark.parametrize(
    "s1,s2",
    [
        ((3,), (4,)),
        ((2, 3), (4, 3)),
        ((2, 1, 5), (3, 4, 5)),
    ],
)
def test_broadcast_unbroadcastable_raises_runtime_and_value_error(s1, s2):
    with pytest.raises(RuntimeError) as exc_info:
        shape_utils.broadcast(s1, s2)
    assert isinstance(exc_info.value, ValueError)
    with pytest.raises(RuntimeError):
        shape_utils.broadcast_shapes([s1, s2])
