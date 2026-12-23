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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Sparse COO shapes for the indices copy: (n_sparse_dims, nnz, size). The op
# copies the (sparse_dim, nnz) index buffer, so nnz drives the workload.
SPARSE_INDICES_SHAPES = (
    [
        (1, 8, (16,)),
        (2, 4, (2, 2)),
        (2, 8, (4, 4)),
        (2, 16, (8, 8)),
        (3, 32, (5, 7, 9)),
    ]
    if utils.QUICK_MODE
    else [
        (1, 8, (16,)),
        (1, 64, (64,)),
        (2, 4, (2, 2)),
        (2, 8, (4, 4)),
        (2, 64, (16, 16)),
        (2, 1024, (32, 32)),
        (3, 32, (5, 7, 9)),
        (3, 128, (16, 16, 16)),
        (4, 64, (8, 8, 8, 8)),
    ]
)

# Kunlunxin-only value-path shapes that exercise the tuned 4096 and 16384
# flat-tile tiers (nnd * nnz = 16384 and 65536 respectively). Other vendors
# keep the existing SPARSE_INDICES_SHAPES coverage unchanged.
KLX_INDICES_COPY_SHAPES = (
    [
        (2, 8192, (128, 128)),
        (2, 32768, (256, 256)),
    ]
    if flag_gems.vendor_name == "kunlunxin"
    else []
)


def _make_coo(nnd, nnz, size, device, seed=0):
    """Build a sparse COO tensor with distinct, sorted coordinates."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    numel = 1
    for s in size[:nnd]:
        numel *= s
    flat = torch.randperm(numel, generator=gen)[:nnz]
    indices = torch.empty((nnd, nnz), dtype=torch.int64)
    work = flat.clone()
    for d in reversed(range(nnd)):
        indices[d] = work % size[d]
        work = work // size[d]
    perm = torch.arange(nnz)
    for d in reversed(range(nnd)):
        perm = perm[torch.argsort(indices[d][perm], stable=True)]
    indices = indices[:, perm].contiguous()
    values = torch.randn(nnz, generator=gen)
    return torch.sparse_coo_tensor(indices.to(device), values.to(device), size)


def _ref_device():
    """Device that must hold the reference tensor.

    Only reached on the enflame/kunlunxin backend under ``--ref cpu`` (every
    other vendor keeps the upstream skip); there the reference lives on the
    CPU. Otherwise it stays on ``flag_gems.device`` so the default lane keeps
    its device-side comparison.
    """
    return "cpu" if utils.TO_CPU else flag_gems.device


@pytest.mark.indices_copy
@pytest.mark.parametrize(
    "nnd, nnz, size", SPARSE_INDICES_SHAPES + KLX_INDICES_COPY_SHAPES
)
def test_indices_copy(nnd, nnz, size):
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; kunlunxin runs this lane too, comparing after the
    # result is moved to the CPU reference's device.
    if utils.TO_CPU and flag_gems.vendor_name not in ("enflame", "kunlunxin"):
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    # The native CUDA op has no sparse-COO kernel, so the reference is the
    # plain indices accessor copied on device.
    res_inp = _make_coo(nnd, nnz, size, flag_gems.device, seed=3)
    ref_inp = _make_coo(nnd, nnz, size, _ref_device(), seed=3)
    ref_out = ref_inp._indices().clone()

    res_out = flag_gems.indices_copy(res_inp)

    assert res_out.dtype == torch.int64
    assert res_out.shape == (nnd, nnz)
    # The copy must not alias the input storage.
    assert res_out.data_ptr() != res_inp._indices().data_ptr()
    utils.gems_assert_equal(res_out, ref_inp._indices())
    utils.gems_assert_equal(res_out, ref_out)


def _make_noncontiguous_indices_coo(nnd, nnz, size, device, seed=0):
    base = _make_coo(nnd, nnz, size, device, seed=seed)
    idx = base._indices()
    padded = torch.empty((nnd, nnz * 2), dtype=idx.dtype, device=device)
    padded[:, ::2] = idx
    noncontiguous = padded[:, ::2]
    return torch.sparse_coo_tensor(noncontiguous, base._values(), size)


@pytest.mark.indices_copy
def test_indices_copy_noncontiguous_indices():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("kunlunxin 2-D strided fallback coverage")
    res_inp = _make_noncontiguous_indices_coo(2, 16, (8, 8), flag_gems.device, seed=5)
    assert not res_inp._indices().is_contiguous()
    ref_inp = _make_coo(2, 16, (8, 8), _ref_device(), seed=5)

    res_out = flag_gems.indices_copy(res_inp)

    assert res_out.dtype == torch.int64
    assert res_out.shape == (2, 16)
    assert res_out.data_ptr() != res_inp._indices().data_ptr()
    utils.gems_assert_equal(res_out, ref_inp._indices())


@pytest.mark.indices_copy
def test_indices_copy_empty():
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; kunlunxin runs this lane too, comparing after the
    # result is moved to the CPU reference's device.
    if utils.TO_CPU and flag_gems.vendor_name not in ("enflame", "kunlunxin"):
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    res_inp = torch.sparse_coo_tensor(
        torch.zeros((2, 0), dtype=torch.int64, device=flag_gems.device),
        torch.zeros((0,), device=flag_gems.device),
        (4, 4),
    )
    res_out = flag_gems.indices_copy(res_inp)

    assert res_out.shape == (2, 0)


@pytest.mark.indices_copy_out
def test_indices_copy_out():
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; kunlunxin runs this lane too, comparing after the
    # result is moved to the CPU reference's device.
    if utils.TO_CPU and flag_gems.vendor_name not in ("enflame", "kunlunxin"):
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    res_inp = _make_coo(2, 16, (8, 8), flag_gems.device, seed=5)
    ref_inp = _make_coo(2, 16, (8, 8), _ref_device(), seed=5)
    res_out = torch.empty((2, 16), dtype=torch.int64, device=flag_gems.device)

    res_ret = flag_gems.indices_copy_out(res_inp, out=res_out)

    assert res_ret is res_out
    utils.gems_assert_equal(res_out, ref_inp._indices())


@pytest.mark.underscore_indices_copy
@pytest.mark.parametrize("nnd, nnz, size", SPARSE_INDICES_SHAPES)
def test__indices_copy(nnd, nnz, size):
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; this suite is validated on the device path.
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    # The native CUDA op has no sparse-COO kernel, so the reference is the
    # plain indices accessor copied on device.
    res_inp = _make_coo(nnd, nnz, size, flag_gems.device, seed=3)
    ref_inp = _make_coo(nnd, nnz, size, _ref_device(), seed=3)
    ref_out = ref_inp._indices().clone()

    res_out = flag_gems._indices_copy(res_inp)

    assert res_out.dtype == torch.int64
    assert res_out.shape == (nnd, nnz)
    # The copy must not alias the input storage.
    assert res_out.data_ptr() != res_inp._indices().data_ptr()
    utils.gems_assert_equal(res_out, ref_inp._indices())
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.underscore_indices_copy
def test__indices_copy_empty():
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; this suite is validated on the device path.
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    res_inp = torch.sparse_coo_tensor(
        torch.zeros((2, 0), dtype=torch.int64, device=flag_gems.device),
        torch.zeros((0,), device=flag_gems.device),
        (4, 4),
    )
    res_out = flag_gems._indices_copy(res_inp)

    assert res_out.shape == (2, 0)


@pytest.mark.underscore_indices_copy_out
def test__indices_copy_out():
    # The op output is device-independent, but --ref=cpu moves the native
    # reference to CPU; this suite is validated on the device path.
    if utils.TO_CPU and flag_gems.vendor_name != "enflame":
        pytest.skip("reference-device suite; skipped under --ref=cpu")
    res_inp = _make_coo(2, 16, (8, 8), flag_gems.device, seed=5)
    ref_inp = _make_coo(2, 16, (8, 8), _ref_device(), seed=5)
    res_out = torch.empty((2, 16), dtype=torch.int64, device=flag_gems.device)

    res_ret = flag_gems._indices_copy_out(res_inp, out=res_out)

    assert res_ret is res_out
    utils.gems_assert_equal(res_out, ref_inp._indices())


@pytest.mark.underscore_indices_copy_out
def test__indices_copy_out_noncontiguous_out():
    res_inp = _make_coo(2, 16, (8, 8), flag_gems.device, seed=5)
    out_base = torch.full((2, 32), -1, dtype=torch.int64, device=flag_gems.device)
    out = out_base[:, ::2]
    assert not out.is_contiguous()
    expected = torch.full_like(out_base, -1)
    expected[:, ::2] = res_inp._indices()
    if utils.TO_CPU:
        expected = expected.cpu()

    res_ret = flag_gems._indices_copy_out(res_inp, out=out)

    assert res_ret is out
    utils.gems_assert_equal(out_base, expected)


@pytest.mark.underscore_indices_copy
def test__indices_copy_noncoo_layout_raises_not_implemented():
    inp = torch.randn(4, 4, device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        torch.ops.aten._indices_copy(utils.to_reference(inp))
    with pytest.raises(NotImplementedError):
        flag_gems._indices_copy(inp)
    out = torch.empty((2, 0), dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        flag_gems._indices_copy_out(inp, out=out)
