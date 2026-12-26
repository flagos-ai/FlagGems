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

import importlib
from typing import NamedTuple

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import kernelgen_test_utils as tu

# Only SparseCPU / SparseCUDA kernels are registered and the CUDA kernel
# dispatches on AT_DISPATCH_FLOATING_TYPES, so the supported set is the static
# device capability: float32 plus float64 when the device reports fp64 support.
_FP64_SUPPORTED = flag_gems.runtime.device.support_fp64
SUPPORTED_DTYPES = [torch.float32] + ([torch.float64] if _FP64_SUPPORTED else [])

# Measured on the active NVIDIA CUDA sparse backend and therefore vendor-scoped:
# the float/integer/bool types stop in the softmax_backward dispatch, while the
# two fp8 types stop one step earlier in the sparse-coalesce metadata step. Both
# surface as RuntimeError. Other vendors have no matching measurement, so they
# assert no dtype rejection: the parameter set is then empty and pytest collects
# its single empty-parameter-set placeholder for that vendor. This static
# selection does not execute the operator.
UNSUPPORTED_DTYPES = (
    [
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
        torch.int8,
        torch.uint8,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.bool,
    ]
    if flag_gems.vendor_name == "nvidia"
    else []
)


class Row(NamedTuple):
    # One sparse workload: an explicit coords pair fixes the stored supports,
    # otherwise distinct random coordinates are drawn.
    shape: tuple
    dim: int
    sparse_dim: int
    value_range: list
    grad_coords: list = None
    output_coords: list = None
    nnz: int = 6


def _wrapped_dims(shape):
    # Every dim the native maybe_wrap_dim accepts for this shape; the 0-dim
    # sparse operand has the single valid dim -1.
    return (-1,) if not shape else tuple(range(-len(shape), len(shape)))


def _indices(shape, sparse_dim, nnz, coords):
    # COO index tensor of shape (sparse_dim, nnz). sparse_dim == 0 is a
    # native-valid boundary whose index tensor has no rows.
    if coords is not None:
        return torch.tensor(coords, dtype=torch.long, device=flag_gems.device)
    if sparse_dim == 0:
        return torch.empty(0, nnz, dtype=torch.long, device=flag_gems.device)
    extents = shape[:sparse_dim]
    numel = 1
    for extent in extents:
        numel *= extent
    flat = torch.unique(
        torch.randint(0, numel, (4 * min(nnz, numel),), device=flag_gems.device)
    )[: min(nnz, numel)]
    rows = []
    for extent in reversed(extents):
        rows.append(flat % extent)
        flat = flat // extent
    return torch.stack(list(reversed(rows)))


def _make_inputs(row, dtype):
    # grad_output and output are independent tensors and may carry different
    # supports; the native preprocessing compares only their size and sparse_dim.
    grad_indices = _indices(row.shape, row.sparse_dim, row.nnz, row.grad_coords)
    output_indices = _indices(row.shape, row.sparse_dim, row.nnz, row.output_coords)
    value_tail = tuple(row.shape[row.sparse_dim :])
    grad = torch.sparse_coo_tensor(
        grad_indices,
        tu.make_input(dtype, (grad_indices.shape[1],) + value_tail, row.value_range),
        row.shape,
        device=flag_gems.device,
    )
    output = torch.sparse_coo_tensor(
        output_indices,
        tu.make_input(dtype, (output_indices.shape[1],) + value_tail, row.value_range),
        row.shape,
        device=flag_gems.device,
    )
    self_tensor = tu.make_input(dtype, (1,), row.value_range)
    return grad, output, self_tensor


def _zeroed_buffer(tensor):
    # Caller-owned sparse COO buffer for the out overload. The indices are cloned
    # because torch.sparse_coo_tensor keeps the passed index storage, and the
    # native out variant writes the coalesced result into the buffer in place.
    return torch.sparse_coo_tensor(
        tensor._indices().clone(),
        torch.zeros_like(tensor._values()),
        tensor.shape,
        device=flag_gems.device,
    )


# Each row is one Workload: all valid wrapped dims of every spec shape at every
# spec value range. Quick keeps a single representative dim per shape.
GRID_ROWS = [
    Row(shape, dim, len(shape), value_range)
    for shape in tu.selected_shapes()
    for dim in tu.selected_cases(_wrapped_dims(shape), quick=_wrapped_dims(shape)[-1:])
    for value_range in tu.selected_ranges()
]

# Default-only rows the plain shape grid cannot express. Hybrid inputs
# (sparse_dim < rank) are the only form with dense value blocks: dim >= sparse_dim
# sends the value blocks to a dense softmax backward, while dim < sparse_dim still
# reduces the sparse coordinates, so both kernel paths appear with hybrid inputs
# of both kinds.
EXTRA_ROWS = [
    Row((8, 5), 0, 1, ["-1", "1"]),
    Row((8, 5), 1, 1, ["-1", "1"]),
    Row((4, 3, 5), 1, 2, ["-1", "1"]),
    Row((4, 3, 5), 2, 2, ["-1", "1"]),
    # Overlapping, disjoint and deterministically duplicated supports, plus
    # entries grouped along the reduced dim.
    Row(
        (4, 6),
        -1,
        2,
        ["-1", "1"],
        grad_coords=[[0, 0, 1, 1, 2], [0, 1, 0, 1, 3]],
        output_coords=[[1, 1, 2, 2, 3], [0, 1, 0, 1, 3]],
    ),
    Row(
        (4, 6),
        -1,
        2,
        ["-1", "1"],
        grad_coords=[[0, 0], [0, 1]],
        output_coords=[[3, 3], [4, 5]],
    ),
    Row(
        (4, 6),
        -1,
        2,
        ["-1", "1"],
        grad_coords=[[0, 0, 1, 1], [0, 0, 2, 2]],
        output_coords=[[0, 0, 1, 1], [0, 0, 2, 2]],
    ),
    Row(
        (5, 7), -1, 2, ["-1", "1"], grad_coords=[[0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]]
    ),
    Row(
        (5, 7), 0, 2, ["-1", "1"], grad_coords=[[0, 1, 2, 3, 4, 0], [0, 0, 1, 1, 2, 2]]
    ),
    # No stored entries: empty support and a zero-sized dense dimension, which
    # are different structural cases.
    Row((4, 6), -1, 2, ["-1", "1"], grad_coords=[[], []]),
    Row((4, 0), -1, 1, ["-1", "1"], grad_coords=[[0, 1, 2]]),
    # sparse_dim == 0 boundary: every dimension is dense.
    Row((5,), 0, 0, ["-1", "1"], nnz=3),
]

CASE_ROWS = [
    pytest.param(row, id="{}d{}".format(list(row.shape), row.dim))
    for row in GRID_ROWS + tu.selected_cases(EXTRA_ROWS, quick=[])
]

# Deterministic grouped supports shared by grad_output and output: 6 entries in
# lexicographic order, three per (i1, i2) group along the reduced dim 0, so every
# one of the 5 special values written below lands in a reduced group.
SPECIAL_ROW = Row(
    (20, 320, 15),
    0,
    3,
    ["-1", "1"],
    grad_coords=[[0, 0, 1, 1, 2, 2], [3, 4, 3, 4, 3, 4], [5, 6, 5, 6, 5, 6]],
    output_coords=[[0, 0, 1, 1, 2, 2], [3, 4, 3, 4, 3, 4], [5, 6, 5, 6, 5, 6]],
)


pytestmark = [
    pytest.mark.skipif(
        flag_gems.vendor_name == "ascend",
        reason="Ascend Triton compiler does not support tl.sort on int64 in _sparse_softmax_backward_data",
    ),
    pytest.mark.skipif(
        flag_gems.vendor_name == "enflame",
        reason="torch_gcu does not implement aten::_sparse_coo_tensor_with_dims_and_tensors for Sparsegcu",
    ),
]


def _sparse_ref(t):
    r = utils.to_reference(t)
    if flag_gems.vendor_name in ("ascend", "kunlunxin"):
        return r.cpu()
    return r


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("case", CASE_ROWS)
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test__sparse_softmax_backward_data(case, dtype):
    grad, output, self_tensor = _make_inputs(case, dtype)

    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad),
        _sparse_ref(output),
        case.dim,
        _sparse_ref(self_tensor),
    )
    res = flag_gems._sparse_softmax_backward_data(grad, output, case.dim, self_tensor)

    # The value comparison does not cover the coalesced flag the kernel must set.
    assert res.is_coalesced()
    tu.assert_result_close(res, ref)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test__sparse_softmax_backward_data_wide_support(dtype):
    """A grad support whose ``nnz * dense_block`` exceeds the binary-search
    step budget of a fixed 10-step search: the join must still converge."""
    shape, dim = (64, 64, 8), 1
    nnz = 256  # nnz * D = 2048 > 1024
    flat = torch.arange(nnz, dtype=torch.long, device=flag_gems.device)
    d0, d1 = flat // 64, flat % 64
    indices = torch.stack([d0, d1])
    tail = (8,)
    grad = torch.sparse_coo_tensor(
        indices.clone(),
        tu.make_input(dtype, (nnz,) + tail, ["-1", "1"]),
        shape,
        device=flag_gems.device,
    ).coalesce()
    output = torch.sparse_coo_tensor(
        indices,
        tu.make_input(dtype, (nnz,) + tail, ["-1", "1"]),
        shape,
        device=flag_gems.device,
    ).coalesce()
    self_tensor = tu.make_input(dtype, (1,), ["-1", "1"])

    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad),
        _sparse_ref(output),
        dim,
        _sparse_ref(self_tensor),
    )
    res = flag_gems._sparse_softmax_backward_data(grad, output, dim, self_tensor)

    assert res.is_coalesced()
    tu.assert_result_close(res, ref)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("shape", tu.selected_cases([(5, 7)], quick=[]))
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test__sparse_softmax_backward_data_out(shape, dtype):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "torch_gcu defect (aten out=): aten::_sparse_softmax_backward_data.out only updates the "
            "stored count, not indices/values, so the reference buffer is untrustworthy; "
            "1 case of this function fails because of it"
        )
    grad, output, self_tensor = _make_inputs(Row(shape, -1, 2, ["-1", "1"]), dtype)

    # The sparse out overload is callable on the active backend and is invoked
    # directly on both sides. The reference buffer follows the configured
    # reference device; the two buffers own their storage.
    res_buffer = _zeroed_buffer(grad)
    ref_buffer = _sparse_ref(_zeroed_buffer(grad))

    ref = torch.ops.aten._sparse_softmax_backward_data.out(
        _sparse_ref(grad),
        _sparse_ref(output),
        -1,
        _sparse_ref(self_tensor),
        out=ref_buffer,
    )
    res = flag_gems._sparse_softmax_backward_data(
        grad, output, -1, self_tensor, out=res_buffer
    )

    # The native out variant writes into the caller buffer and returns that same
    # tensor, so identity with the buffer and the mutated buffer are checked.
    assert res is res_buffer
    assert res_buffer.is_coalesced()
    tu.assert_result_close(res, ref)


def _make_special_inputs(dtype, scenario):
    grad, output, self_tensor = _make_inputs(SPECIAL_ROW, dtype)
    payload = tu.make_special_input(dtype, scenario)
    grad._values()[: payload.numel()].copy_(payload)
    output._values()[: payload.numel()].copy_(payload)
    return grad, output, self_tensor


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize(
    "dtype,scenario",
    tu.selected_cases(tu.special_value_cases(SUPPORTED_DTYPES), quick=[]),
)
def test__sparse_softmax_backward_data_special_values(dtype, scenario):
    grad, output, self_tensor = _make_special_inputs(dtype, scenario)

    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad),
        _sparse_ref(output),
        SPECIAL_ROW.dim,
        _sparse_ref(self_tensor),
    )
    res = flag_gems._sparse_softmax_backward_data(
        grad, output, SPECIAL_ROW.dim, self_tensor
    )

    # Stored NaN / Inf entries flow through unchanged, so matching NaNs are part
    # of the expected result.
    assert res.is_coalesced()
    tu.assert_result_close(res, ref)


# dim is the only non-tensor parameter and ATen accepts it only as a Python int,
# so the tensor-operand and scalar-operand form of this signature coincide and
# there is no separate scalar workload.
#
# There is no broadcast workload: the native preprocessing rejects operands of
# different sizes with checkSameSize instead of broadcasting them.
#
# There is no backward workload: this operator is itself an autograd primitive
# and autograd.grad through it reports "derivative for
# aten::_sparse_softmax_backward_data is not implemented".


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", UNSUPPORTED_DTYPES)
def test__sparse_softmax_backward_data_unsupported_dtype(dtype):
    grad, output, self_tensor = _make_inputs(Row((5, 7), -1, 2, ["-1", "1"]), dtype)

    with pytest.raises(RuntimeError):
        flag_gems._sparse_softmax_backward_data(grad, output, -1, self_tensor)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize(
    "shape,dim,sparse_dim",
    [
        ((5, 7), 2, 2),
        ((5, 7), -3, 2),
        ((256,), 1, 1),
        ((256,), -2, 1),
        # The 0-dim operand is accepted with dim -1 and rejects dim 0 with
        # IndexError; dim 1 and -2 are likewise rejected.
        ((), 0, 0),
    ],
)
def test__sparse_softmax_backward_data_invalid_dim(shape, dim, sparse_dim):
    grad, output, self_tensor = _make_inputs(
        Row(shape, dim, sparse_dim, ["-1", "1"]), torch.float32
    )

    # maybe_wrap_dim reports an out-of-range dim as IndexError; a candidate may
    # surface the same invalid argument as a RuntimeError.
    with pytest.raises((IndexError, RuntimeError)):
        flag_gems._sparse_softmax_backward_data(grad, output, dim, self_tensor)


def _incompatible_output(kind):
    # Native-invalid output for a fully sparse (5, 7) grad_output.
    if kind == "size":
        # Different size: rejected by checkSameSize.
        return _make_inputs(Row((5, 8), -1, 2, ["-1", "1"]), torch.float32)[1]
    # Same size but sparse_dim 1: checkSameSize passes and the sparse_dim
    # equality check then rejects it.
    indices = _indices((5,), 1, 6, None)
    return torch.sparse_coo_tensor(
        indices,
        tu.make_input(torch.float32, (indices.shape[1], 7), ["-1", "1"]),
        (5, 7),
        device=flag_gems.device,
    )


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("kind", ["size", "sparse_dim"])
def test__sparse_softmax_backward_data_incompatible_output(kind):
    grad, _, self_tensor = _make_inputs(Row((5, 7), -1, 2, ["-1", "1"]), torch.float32)

    with pytest.raises(RuntimeError):
        flag_gems._sparse_softmax_backward_data(
            grad, _incompatible_output(kind), -1, self_tensor
        )


@pytest.mark.sparse_softmax_backward_data
def test__sparse_softmax_backward_data_dense_inputs_rejected():
    # Only SparseCPU / SparseCUDA kernels are registered, so dense operands raise
    # NotImplementedError (a RuntimeError subclass).
    dense = tu.make_input(torch.float32, (5, 7), ["-1", "1"])

    with pytest.raises(RuntimeError):
        flag_gems._sparse_softmax_backward_data(dense, dense, -1, dense)


def test_sparse_softmax_backward_data_dispatch():
    """Smoke-test the dispatcher path (base and .out overloads)."""
    idx = torch.tensor([[0, 1], [0, 1]], device=flag_gems.device)
    vals = torch.randn(2, 4, device=flag_gems.device)
    inp = torch.sparse_coo_tensor(idx, vals, (8, 8, 4), device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin":
        # Device-native sparse softmax is unavailable on this backend; run the
        # reference on CPU with the same stored values.
        ref_idx = idx.cpu()
        ref_inp = torch.sparse_coo_tensor(ref_idx, vals.cpu(), (8, 8, 4))
        ref_out = torch.ops.aten._sparse_softmax(ref_inp, 1)
        out = torch.sparse_coo_tensor(
            idx,
            ref_out._values().to(flag_gems.device),
            (8, 8, 4),
            device=flag_gems.device,
        )
        grad_vals = torch.randn(2, 4, device=flag_gems.device)
        grad = torch.sparse_coo_tensor(
            idx, grad_vals, (8, 8, 4), device=flag_gems.device
        )
        ref_grad = torch.sparse_coo_tensor(ref_idx, grad_vals.cpu(), (8, 8, 4))
        ref = torch.ops.aten._sparse_softmax_backward_data(
            ref_grad, ref_out, 1, ref_inp
        )
        o = _zeroed_buffer(grad)
    else:
        out = torch.ops.aten._sparse_softmax(inp, 1)
        grad = torch.sparse_coo_tensor(
            idx,
            torch.randn(2, 4, device=flag_gems.device),
            (8, 8, 4),
            device=flag_gems.device,
        )
        ref = torch.ops.aten._sparse_softmax_backward_data(grad, out, 1, inp)
        o = torch.empty_like(ref)
    res = flag_gems._sparse_softmax_backward_data(grad, out, 1, inp)
    res_out = flag_gems._sparse_softmax_backward_data_out(grad, out, 1, inp, out=o)
    assert res.shape == ref.shape
    assert torch.equal(res._indices().cpu(), ref._indices().cpu())
    assert res_out is o
    assert torch.equal(res_out._values().cpu(), ref._values().cpu())


def _colliding_coords_case(dim, dtype, device):
    """A coalesced operand pair whose entries share the pooled group, so the
    pooled paths and the entry-local path produce different values.

    A negative ``dim`` wraps to sparse dim ``w = dim % 2``; the pooled rule
    would group the entries that share every other sparse coordinate.  The two
    columns below therefore share coordinate ``1 - w`` and differ on ``w``,
    which puts both entries into one pooled group while their wrapped forward
    also normalizes them together.  Random coordinates almost never collide, so
    the shared test grid cannot distinguish the two rules; this support does.
    """
    w = dim % 2
    kept = 1 - w
    indices = torch.zeros((2, 2), dtype=torch.long)
    indices[w] = torch.tensor([0, 1])
    indices[kept] = torch.tensor([kept])  # both entries share this coordinate
    values = torch.tensor([0.3, 1.7], dtype=dtype, device=device)
    grad_values = torch.tensor([1.0, 0.0], dtype=dtype, device=device)
    shape = (6, 5)
    output = torch.sparse_coo_tensor(indices, values, shape, device=device).coalesce()
    grad = torch.sparse_coo_tensor(
        indices, grad_values, shape, device=device
    ).coalesce()
    self_tensor = torch.empty(0, dtype=dtype, device=device)
    return grad, output, self_tensor


# The negative-dim tests are also tagged with the requested backward operator ID
# ``sparse_softmax_backward`` so the CI marker selector collects this backward
# workload set under its own ID (the file itself keeps the upstream
# ``sparse_softmax_backward_data`` marker).


@pytest.mark.sparse_softmax_backward
@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dim", [-2, -1])
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test__sparse_softmax_backward_data_negative_dim_entry_local(dim, dtype):
    """Every negative dim argument takes the entry-local form on this build.

    Measured on the native sparse backend of the target device (CPU and CUDA
    agree): a negative ``dim`` applies ``dv = y * (d - d*y)`` per stored entry
    and never pools the members of a wrapped sparse group, even when the wrapped
    dim would put several entries into one group.  A pooled implementation
    returns finite but wrong values on colliding coordinates, which the main
    grid (distinct random coordinates) cannot expose.
    """
    grad, output, self_tensor = _colliding_coords_case(dim, dtype, flag_gems.device)

    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad),
        _sparse_ref(output),
        dim,
        _sparse_ref(self_tensor),
    )
    res = flag_gems._sparse_softmax_backward_data(grad, output, dim, self_tensor)

    assert res.is_coalesced()
    tu.assert_result_close(res, ref)


@pytest.mark.sparse_softmax_backward
@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dim", [-2, -1])
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test__sparse_softmax_backward_data_negative_dim_differs_from_pooled(dim, dtype):
    """Guard the negative-dim branch against a pooled-regression.

    The entry-local result and the pooled result of the colliding support are
    distinct on this data; the pooled values are computed here only to assert
    that the candidate does not return them.
    """
    grad, output, self_tensor = _colliding_coords_case(dim, dtype, flag_gems.device)

    res = flag_gems._sparse_softmax_backward_data(
        grad, output, dim, self_tensor
    ).coalesce()
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad),
        _sparse_ref(output),
        dim,
        _sparse_ref(self_tensor),
    )

    # The pooled alternative on the same support: one group per wrapped
    # sparse-dim group, per dense position.
    ref_out = utils.to_reference(output)
    y = ref_out._values().cpu()
    d = utils.to_reference(grad)._values().cpu()
    w = dim % 2
    pooled = torch.empty_like(y)
    idx_ref = ref_out._indices().cpu()
    for j in range(y.shape[0]):
        mask = torch.ones(y.shape[0], dtype=torch.bool)
        for s in range(2):
            if s != w:
                mask &= idx_ref[s] == idx_ref[s, j]
        pooled[j] = y[j] * (d[j] - (d[mask] * y[mask]).sum(dim=0))

    utils.gems_assert_close(
        res._values(), utils.to_reference(ref._values()), res._values().dtype
    )
    diff = (ref._values().cpu() - pooled.cpu()).abs()
    distinguishing_idx = int(diff.argmax().item())
    assert diff.reshape(-1)[distinguishing_idx].item() > 1e-2
    utils.gems_assert_close(
        res._values().reshape(-1)[distinguishing_idx : distinguishing_idx + 1],
        utils.to_reference(
            ref._values().reshape(-1)[distinguishing_idx : distinguishing_idx + 1]
        ),
        res._values().dtype,
    )


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize(
    "shape,sparse_dim,dim,nnz",
    [
        ((128, 128), 2, 0, 4000),
        ((256, 256), 2, -1, 1000),
        ((5000, 4, 8), 1, 2, 300),
        ((64, 128, 16), 2, 2, 2000),
    ],
)
def test_sparse_softmax_backward_parallel_paths(dtype, shape, sparse_dim, dim, nnz):
    """Cross-check duplicate and mismatched sparse supports across scan paths."""
    generator = torch.Generator(device="cpu").manual_seed(9573)
    device = flag_gems.device

    def make_sparse():
        indices = torch.stack(
            [
                torch.randint(extent, (nnz,), generator=generator)
                for extent in shape[:sparse_dim]
            ]
        ).to(device)
        values = (
            torch.randn((nnz,) + shape[sparse_dim:], generator=generator, dtype=dtype)
            * 0.1
        ).to(device)
        return torch.sparse_coo_tensor(indices, values, shape, device=device)

    grad = make_sparse()
    out = make_sparse()
    placeholder = torch.empty(1, dtype=dtype, device=device)
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad), _sparse_ref(out), dim, _sparse_ref(placeholder)
    ).coalesce()
    res = flag_gems._sparse_softmax_backward_data(
        grad, out, dim, placeholder
    ).coalesce()
    utils.gems_assert_equal(res.indices(), utils.to_reference(ref.indices()))
    utils.gems_assert_close(res.values(), utils.to_reference(ref.values()), dtype)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("dim", [0, 1, -1, -2])
def test_sparse_softmax_backward_small_duplicate_and_mismatched_support(dtype, dim):
    """Check small coalescing and grouping with duplicates and missing rows."""
    device = flag_gems.device
    out_indices = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 3, 1, 3, 7]], device=device)
    grad_indices = torch.tensor(
        [[0, 0, 0, 1, 1, 1, 2], [1, 1, 7, 1, 3, 7, 0]], device=device
    )
    out_values = torch.tensor(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=dtype, device=device
    )
    grad_values = torch.tensor(
        [0.2, 0.1, -0.3, 0.4, -0.5, 0.6, 0.7], dtype=dtype, device=device
    )
    out = torch.sparse_coo_tensor(out_indices, out_values, (256, 256), device=device)
    grad = torch.sparse_coo_tensor(grad_indices, grad_values, (256, 256), device=device)
    placeholder = torch.empty(1, dtype=dtype, device=device)
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad), _sparse_ref(out), dim, _sparse_ref(placeholder)
    ).coalesce()
    res = flag_gems._sparse_softmax_backward_data(
        grad, out, dim, placeholder
    ).coalesce()
    utils.gems_assert_equal(res.indices(), utils.to_reference(ref.indices()))
    utils.gems_assert_close(res.values(), utils.to_reference(ref.values()), dtype)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("nnz", [1, 2, 3, 7, 16, 31, 32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="Tests generic Triton implementation internals, which do not compile "
    "on Kunlunxin (TritonXPUUnrollControl uni_sram); the Kunlunxin override is "
    "covered by the reference-based tests",
)
def test_sparse_softmax_backward_small_coalesce_boundaries(dtype, nnz):
    """Validate compact COO construction across the small-path block sizes."""
    device = flag_gems.device
    generator = torch.Generator(device="cpu").manual_seed(9573 + nnz)
    indices = torch.randint(0, 4, (2, nnz), generator=generator).to(device)
    values = (torch.arange(nnz, dtype=dtype, device=device) % 8) / 8
    src = torch.sparse_coo_tensor(indices, values, (256, 256), device=device)
    impl = importlib.import_module("flag_gems.ops._sparse_softmax_backward_data")
    if flag_gems.vendor_name == "enflame":
        impl = importlib.import_module(
            "flag_gems.runtime.backend._enflame.gcu400.ops._sparse_softmax_backward_data"
        )
    result_i, result_v, result_n = impl._ssbd_coalesce(src)
    ref = src.coalesce()
    assert result_n == ref._nnz()
    assert torch.equal(result_i, ref.indices())
    utils.gems_assert_equal(result_v, utils.to_reference(ref.values()))


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("dim", [0, 1, -1, -2])
def test_sparse_softmax_backward_gradient_support_larger_than_output(dtype, dim):
    """Grad coordinates beyond the output-sized launch must also be joined."""
    device = flag_gems.device
    flat = torch.arange(3000, dtype=torch.int64, device=device)
    out_flat = torch.tensor([0, 1023, 2048, 2999], dtype=torch.int64, device=device)
    grad_idx = torch.stack((flat // 64, flat % 64))
    out_idx = torch.stack((out_flat // 64, out_flat % 64))
    grad_values = ((flat % 17).to(dtype) - 8) / 16
    out_values = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=dtype, device=device)
    grad = torch.sparse_coo_tensor(
        grad_idx, grad_values, (64, 64), device=device, is_coalesced=True
    )
    output = torch.sparse_coo_tensor(
        out_idx, out_values, (64, 64), device=device, is_coalesced=True
    )
    placeholder = torch.empty(1, dtype=dtype, device=device)
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad), _sparse_ref(output), dim, _sparse_ref(placeholder)
    ).coalesce()
    res = flag_gems._sparse_softmax_backward_data(
        grad, output, dim, placeholder
    ).coalesce()
    utils.gems_assert_equal(res.indices(), utils.to_reference(ref.indices()))
    utils.gems_assert_close(res.values(), utils.to_reference(ref.values()), dtype)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("nnz", [33, 127, 1000])
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="Tests generic Triton implementation internals, which do not compile "
    "on Kunlunxin (TritonXPUUnrollControl uni_sram); the Kunlunxin override is "
    "covered by the reference-based tests",
)
def test_sparse_softmax_backward_sparse_domain_duplicate_coalesce(dtype, nnz):
    """Only the first input occurrence writes each distinct output coordinate."""
    device = flag_gems.device
    generator = torch.Generator(device="cpu").manual_seed(9574 + nnz)
    indices = torch.randint(0, 4, (2, nnz), generator=generator).to(device)
    values = (torch.arange(nnz, dtype=dtype, device=device) % 8) / 8
    src = torch.sparse_coo_tensor(indices, values, (256, 256), device=device)
    impl = importlib.import_module("flag_gems.ops._sparse_softmax_backward_data")
    result_i, result_v, result_n = impl._ssbd_coalesce(src)
    ref = src.coalesce()
    assert result_n == ref._nnz()
    assert torch.equal(result_i, ref.indices())
    utils.gems_assert_equal(result_v, utils.to_reference(ref.values()))


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("width", [1, 63, 128, 257, 1024])
def test_sparse_softmax_backward_dense_tail_tiled(dtype, width):
    """Exercise tiled dense reductions with partially overlapping supports."""
    device = flag_gems.device
    generator = torch.Generator(device="cpu").manual_seed(9575 + width)
    grad_idx = torch.arange(16, 64, dtype=torch.int64, device=device).unsqueeze(0)
    out_idx = torch.arange(0, 32, dtype=torch.int64, device=device).unsqueeze(0)
    grad_val = (torch.randn((48, width), generator=generator, dtype=dtype) * 0.1).to(
        device
    )
    out_val = (torch.randn((32, width), generator=generator, dtype=dtype) * 0.1).to(
        device
    )
    grad = torch.sparse_coo_tensor(
        grad_idx, grad_val, (80, width), device=device, is_coalesced=True
    )
    output = torch.sparse_coo_tensor(
        out_idx, out_val, (80, width), device=device, is_coalesced=True
    )
    placeholder = torch.empty(1, dtype=dtype, device=device)
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad), _sparse_ref(output), 1, _sparse_ref(placeholder)
    ).coalesce()
    res = flag_gems._sparse_softmax_backward_data(
        grad, output, 1, placeholder
    ).coalesce()
    utils.gems_assert_equal(res.indices(), utils.to_reference(ref.indices()))
    utils.gems_assert_close(res.values(), utils.to_reference(ref.values()), dtype)


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.bool])
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="Tests generic Triton implementation internals, which do not compile "
    "on Kunlunxin (TritonXPUUnrollControl uni_sram); the Kunlunxin override is "
    "covered by the reference-based tests",
)
def test_sparse_softmax_backward_coalesce_fallback_dtypes(dtype):
    """Non-FP32/FP64 payloads retain the generic coalescing path."""
    device = flag_gems.device
    indices = torch.tensor([[2, 2, 5, 8], [4, 4, 6, 9]], device=device)
    values = torch.tensor([1, 1, 0, 1], dtype=dtype, device=device)
    src = torch.sparse_coo_tensor(indices, values, (256, 256), device=device)
    impl = importlib.import_module("flag_gems.ops._sparse_softmax_backward_data")
    result_i, result_v, result_n = impl._ssbd_coalesce(src)
    ref = src.coalesce()
    assert result_n == ref._nnz()
    assert torch.equal(result_i, ref.indices())
    utils.gems_assert_equal(result_v, utils.to_reference(ref.values()))


@pytest.mark.sparse_softmax_backward_data
def test_sparse_softmax_backward_uncoalesced_strided_values():
    """Uncoalesced COO with duplicate coords and strided values must coalesce accurately."""
    device = flag_gems.device
    indices = torch.tensor([[0, 0], [1, 1]], dtype=torch.int64, device=device)
    strided_vals = torch.tensor(
        [1.0, 99.0, 2.0, 99.0], dtype=torch.float32, device=device
    )[::2]
    assert strided_vals.stride(0) == 2
    grad = torch.sparse_coo_tensor(indices, strided_vals, (256, 256), device=device)
    out = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]], dtype=torch.int64, device=device),
        torch.tensor([0.5], dtype=torch.float32, device=device),
        (256, 256),
        device=device,
    )
    placeholder = torch.empty(1, dtype=torch.float32, device=device)
    ref = torch.ops.aten._sparse_softmax_backward_data(
        _sparse_ref(grad), _sparse_ref(out), -1, _sparse_ref(placeholder)
    ).coalesce()
    res = flag_gems._sparse_softmax_backward_data(grad, out, -1, placeholder).coalesce()
    utils.gems_assert_equal(res.indices(), utils.to_reference(ref.indices()))
    utils.gems_assert_close(
        res.values(), utils.to_reference(ref.values()), torch.float32
    )


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="KLX strided COO values"
)
def test_matching_indices_strided_values():
    device = flag_gems.device
    idx = torch.tensor([[0, 0], [0, 1]], device=device)
    values = torch.tensor([1.0, 99.0, 3.0, 99.0], device=device)[::2]
    grad = torch.sparse_coo_tensor(idx, values, (1, 2), is_coalesced=True)
    out = torch.sparse_coo_tensor(
        idx, torch.tensor([0.25, 0.75], device=device), (1, 2), is_coalesced=True
    )
    res = flag_gems._sparse_softmax_backward_data(grad, out, 1, out)
    expected = torch.tensor([-0.375, 0.375], device=device)
    utils.gems_assert_equal(res._values(), utils.to_reference(expected))
