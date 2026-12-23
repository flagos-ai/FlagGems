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

import os
import subprocess
import sys
import textwrap

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Shapes covering 0-dim, 1-D, multi-D and large flatten spans.
PUT_SHAPES = [
    (),
    (1,),
    (16,),
    (64, 64),
    (20, 320, 15),
    (16, 128, 64, 60),
]

# `put` is dtype-agnostic in ATen: it accepts every integer, floating-point, bool
# and complex dtype. Cover all of them, not just the float set.
PUT_INT_DTYPES = utils.ALL_INT_DTYPES + [torch.int8, torch.uint8]
# `complex32` is excluded on purpose: ATen has no `put_cuda` for ComplexHalf
# (`NotImplementedError: "put_cuda" not implemented for 'ComplexHalf'`), so there
# is no reference to compare against.
PUT_COMPLEX_DTYPES = [torch.complex64] + (
    [torch.complex128] if utils.fp64_is_supported else []
)
PUT_ALL_DTYPES = (
    utils.ALL_FLOAT_DTYPES + PUT_INT_DTYPES + utils.BOOL_TYPES + PUT_COMPLEX_DTYPES
)

# Accumulating many low-precision values via reordered atomic adds accumulates
# rounding error; use a looser tolerance than the default `1e-4` for these cases.
_ACCUMULATE_ATOL = {
    torch.float16: 1e-2,
    torch.bfloat16: 1e-1,
    torch.float32: 1e-4,
}


def accumulate_atol(dtype):
    return _ACCUMULATE_ATOL.get(dtype, 1e-4)


def is_exact(dtype):
    """Integer, bool and complex-integer results must match bit-for-bit."""
    return not dtype.is_floating_point and not dtype.is_complex


def gen_input(shape, dtype, device):
    if dtype.is_floating_point or dtype.is_complex:
        return utils.randn(shape, dtype=dtype, device=device, requires_grad=False)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, device=device).to(dtype)
    # Keep the magnitudes small so an accumulate over many duplicates stays inside
    # the narrow integer dtypes and the comparison is not about overflow wrap.
    return torch.randint(-8, 8, shape, device=device).to(dtype)


def gen_source(count, dtype, device):
    if dtype.is_floating_point or dtype.is_complex:
        return utils.randn(count, dtype=dtype, device=device, requires_grad=False)
    if dtype == torch.bool:
        return torch.randint(0, 2, (count,), device=device).to(dtype)
    return torch.randint(-8, 8, (count,), device=device).to(dtype)


def gen_index_and_source(inp, dtype, device, accumulate, count=None):
    numel = inp.numel()
    if count is None:
        # Use a subset of positions to exercise partial writes.
        count = max(1, numel // 3)
    if accumulate:
        # Duplicate indices are only meaningful with `accumulate=True`, where
        # atomic-add makes the result order-independent. Draw with replacement so
        # duplicates really occur and the sum has to be right.
        index = torch.randint(0, numel, (count,), dtype=torch.int64, device=device)
    else:
        # With `accumulate=False` and duplicate indices ATen's result is
        # unspecified -- the last writer wins and which one that is depends on
        # thread scheduling (measured: not bit-stable across 200 identical runs).
        # Draw unique indices so the expected answer is well defined.
        index = torch.randperm(numel, device=device)[:count].to(torch.int64)
    source = gen_source(count, dtype, device)
    return index, source


def assert_put_close(res, ref, dtype, accumulate=False):
    if is_exact(dtype):
        utils.gems_assert_equal(res, ref)
    elif accumulate:
        utils.gems_assert_close(res, ref, dtype, atol=accumulate_atol(dtype))
    else:
        utils.gems_assert_close(res, ref, dtype)


# ---------------------------------------------------------------------------
# put (out-of-place)
# ---------------------------------------------------------------------------
@pytest.mark.put
@pytest.mark.parametrize("shape", PUT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("accumulate", [False, True])
def test_put(shape, dtype, accumulate):
    inp = gen_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source, accumulate=accumulate)
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)


@pytest.mark.put
@pytest.mark.parametrize("shape", [(16,), (64, 64)])
@pytest.mark.parametrize("dtype", PUT_ALL_DTYPES)
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_dtypes(shape, dtype, accumulate):
    # ATen accepts integer, floating-point, bool and complex `put`; check parity
    # for all of them under both accumulate modes.
    inp = gen_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source, accumulate=accumulate)
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)


@pytest.mark.put_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
# Odd extents cover partial tiles; the 3-D case also exercises flat indexing.
@pytest.mark.parametrize("shape,count", [((17,), 5), ((9, 13), 7), ((4, 5, 7), 16)])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_backward(dtype, shape, count, accumulate):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    source = torch.randn((count,), dtype=dtype, device=flag_gems.device)
    if accumulate:
        index = torch.randint(0, inp.numel(), (count,), device=flag_gems.device)
    else:
        index = torch.randperm(inp.numel(), device=flag_gems.device)[:count]
    if len(shape) == 3:
        # Negative flat indices must wrap identically in both returned gradients.
        index[::2] -= inp.numel()
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True).requires_grad_()
    ref_source = utils.to_reference(source, True).requires_grad_()
    ref_out = torch.put(
        ref_inp, utils.to_reference(index), ref_source, accumulate=accumulate
    )
    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_source), utils.to_reference(grad)
    )

    inp.requires_grad_()
    source.requires_grad_()
    out = flag_gems.put(inp, index, source, accumulate=accumulate)
    grads = torch.autograd.grad(out, (inp, source), grad)
    for result, reference in zip(grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.put_backward
@pytest.mark.parametrize("input_name", ["self", "source"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_backward_selective_gradient(input_name, accumulate):
    inp = torch.randn((7, 11), device=flag_gems.device)
    source = torch.randn((9,), device=flag_gems.device)
    index = torch.randperm(inp.numel(), device=flag_gems.device)[: source.numel()]
    selected = inp if input_name == "self" else source
    selected.requires_grad_()
    out = flag_gems.put(inp, index, source, accumulate=accumulate)
    (gradient,) = torch.autograd.grad(out, (selected,), torch.randn_like(out))
    assert gradient.shape == selected.shape


@pytest.mark.put_backward
def test_put_backward_registered_dispatch():
    inp = torch.randn((7, 11), device=flag_gems.device, requires_grad=True)
    source = torch.randn((9,), device=flag_gems.device, requires_grad=True)
    index = torch.randperm(inp.numel(), device=flag_gems.device)[: source.numel()]
    grad = torch.randn_like(inp)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_source = utils.to_reference(source.detach()).requires_grad_()
    ref_grads = torch.autograd.grad(
        torch.put(ref_inp, utils.to_reference(index), ref_source),
        (ref_inp, ref_source),
        utils.to_reference(grad),
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["put"])
        output = torch.put(inp, index, source)
        if flag_gems.put is flag_gems.ops.put:
            assert "PutFunction" in type(output.grad_fn).__name__
        result_grads = torch.autograd.grad(output, (inp, source), grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    for result, reference in zip(result_grads, ref_grads):
        utils.gems_assert_close(result, reference, inp.dtype)


@pytest.mark.put_backward
def test_put_backward_noncontiguous():
    dtype = torch.float32
    inp = torch.randn((13, 9), dtype=dtype, device=flag_gems.device).t()
    source_storage = torch.randn((24,), dtype=dtype, device=flag_gems.device)
    source = source_storage[::2].reshape(3, 4)
    index = (
        torch.randperm(inp.numel(), device=flag_gems.device)[: source.numel()]
        .reshape(4, 3)
        .t()
    )
    grad = torch.randn((13, 9), dtype=dtype, device=flag_gems.device).t()

    ref_inp = utils.to_reference(inp, True).requires_grad_()
    ref_source = utils.to_reference(source, True).requires_grad_()
    ref_out = torch.put(ref_inp, utils.to_reference(index), ref_source)
    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_source), utils.to_reference(grad)
    )

    inp.requires_grad_()
    source.requires_grad_()
    out = flag_gems.put(inp, index, source)
    grads = torch.autograd.grad(out, (inp, source), grad)
    for result, reference in zip(grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.put_backward
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_backward_complex(accumulate):
    dtype = torch.complex64
    inp = torch.randn((5, 7), dtype=dtype, device=flag_gems.device)
    source = torch.randn((8,), dtype=dtype, device=flag_gems.device)
    index = torch.randint(0, inp.numel(), (source.numel(),), device=flag_gems.device)
    if not accumulate:
        index = torch.randperm(inp.numel(), device=flag_gems.device)[: source.numel()]
    grad = torch.randn((7, 5), dtype=dtype, device=flag_gems.device).t()
    assert not grad.is_contiguous()

    ref_inp = utils.to_reference(inp, True).requires_grad_()
    ref_source = utils.to_reference(source, True).requires_grad_()
    ref_out = torch.put(
        ref_inp, utils.to_reference(index), ref_source, accumulate=accumulate
    )
    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_source), utils.to_reference(grad)
    )

    inp.requires_grad_()
    source.requires_grad_()
    out = flag_gems.put(inp, index, source, accumulate=accumulate)
    grads = torch.autograd.grad(out, (inp, source), grad)
    for result, reference in zip(grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.put_backward
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_backward_across_index_chunks(accumulate):
    # Cross multiple index chunks and gradient tiles.
    grad = torch.randn((1031, 3), device=flag_gems.device).t()
    index = torch.arange(65, device=flag_gems.device) * 47
    index[-1] = -1
    ref_grad = utils.to_reference(grad)
    ref_index = utils.to_reference(index)
    expected_self = (
        ref_grad
        if accumulate
        else torch.put(
            ref_grad, ref_index, torch.zeros_like(ref_index, dtype=grad.dtype)
        )
    )
    expected_source = torch.take(ref_grad, ref_index)

    grad_self, grad_source = flag_gems.put_backward(
        grad, index, index.shape, accumulate, (True, True)
    )

    if accumulate:
        assert grad_self is grad
    utils.gems_assert_equal(grad_self, expected_self)
    utils.gems_assert_equal(grad_source, expected_source)


@pytest.mark.put_backward
def test_put_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile

    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "torch.profiler does not populate GCU device_time_total on enflame backend"
        )
    if flag_gems.vendor_name == "kunlunxin":
        pytest.skip(
            "Kunlunxin torch.profiler reports no XPU kernel events / "
            "device_time_total, so launch counts cannot be observed"
        )

    inp = torch.randn((64, 64), device=flag_gems.device, requires_grad=True)
    index = torch.randperm(inp.numel(), device=flag_gems.device)[:32]
    source = torch.randn((32,), device=flag_gems.device, requires_grad=True)
    out = flag_gems.put(inp, index, source)
    grad = torch.randn_like(out)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, (inp, source), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "put_backward_kernel" in item[0]]
    assert len(backward) == 1 and backward[0][1] == 1, launches


@pytest.mark.put
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.int32,
        torch.int64,
        torch.int8,
        torch.uint8,
        torch.bool,
    ],
)
def test_put_accumulate_duplicates(dtype):
    # Every slot is written many times over: a plain store would silently keep one
    # contribution and drop the rest, so this pins the atomic-add path. The narrow
    # integer dtypes have no `tl.atomic_add` lowering and go through an int32
    # staging buffer; ATen wraps on overflow and so must we.
    numel = 17
    repeats = 512
    inp = gen_input((numel,), dtype, flag_gems.device)
    index = torch.arange(numel, device=flag_gems.device).repeat(repeats)
    source = torch.ones(index.numel(), dtype=dtype, device=flag_gems.device)

    ref_out = torch.put(
        utils.to_reference(inp),
        utils.to_reference(index),
        utils.to_reference(source),
        accumulate=True,
    )
    res_out = flag_gems.put(inp, index, source, accumulate=True)

    assert_put_close(res_out, ref_out, dtype, accumulate=True)

    if dtype == torch.int64:
        # The Kunlunxin duplicate path reduces int64 segments through
        # `_sum_int64`: 64 contributions stay in the single-tile segment kernel,
        # 65 take the chunked loop kernel. Include values above 2**32 and
        # negative values so the 16-bit field split and sign reconstruction are
        # both exercised.
        values = [
            (1 << 33) + 3,
            -((1 << 32) + 5),
            (1 << 40) + 7,
            -(1 << 35) - 11,
        ]
        for count in (64, 65):
            inp = gen_input((3,), dtype, flag_gems.device)
            index = torch.zeros(count, dtype=torch.int64, device=flag_gems.device)
            source = torch.tensor(
                [values[i % len(values)] for i in range(count)],
                dtype=dtype,
                device=flag_gems.device,
            )
            ref_out = torch.put(
                utils.to_reference(inp),
                utils.to_reference(index),
                utils.to_reference(source),
                accumulate=True,
            )
            res_out = flag_gems.put(inp, index, source, accumulate=True)
            utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.put
@pytest.mark.parametrize("shape", PUT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_put_negative_index(shape, dtype):
    inp = gen_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    numel = inp.numel()
    count = max(1, numel // 2)
    # Unique indices so the non-accumulating overwrite is order-independent;
    # shift half of them to the negative range to exercise negative indexing.
    perm = torch.randperm(numel, device=flag_gems.device)[:count].to(torch.int64)
    neg_mask = torch.arange(count, device=flag_gems.device) % 2 == 0
    index = torch.where(neg_mask, perm - numel, perm)
    source = gen_source(count, dtype, flag_gems.device)

    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source)
    res_out = flag_gems.put(inp, index, source)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.put
@pytest.mark.parametrize("numel", [1, 2, 3, 5, 6, 7, 8, 64])
@pytest.mark.parametrize("index_at", ["first", "last", "neg_first", "neg_last"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_index_bounds(numel, index_at, accumulate):
    # The exact ends of the valid range: 0, numel-1, -numel and -1. Each is put in
    # its own call because -numel and 0 alias the same slot (as do -1 and
    # numel-1), which would otherwise make this a duplicate-index case.
    dtype = torch.float32
    value = {"first": 0, "last": numel - 1, "neg_first": -numel, "neg_last": -1}[
        index_at
    ]
    inp = gen_input((numel,), dtype, flag_gems.device)
    index = torch.tensor([value], dtype=torch.int64, device=flag_gems.device)
    source = gen_source(1, dtype, flag_gems.device)

    ref_out = torch.put(
        utils.to_reference(inp),
        utils.to_reference(index),
        utils.to_reference(source),
        accumulate=accumulate,
    )
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.put
@pytest.mark.parametrize("numel", [1, 8, 1000])
@pytest.mark.parametrize("bad_offset", [0, 5])
@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_index_out_of_range(numel, bad_offset, negative, accumulate):
    # ATen rejects any index outside [-numel, numel): the CUDA op trips
    # `cuda_take_put_kernel() index out of bounds` as a *device-side* assert.
    # The bounds failure must stay on the device -- on the success path there is
    # no host round trip -- so this runs in a subprocess (a tripped device
    # assertion poisons the CUDA context for the rest of the process) and
    # asserts both the failure and the absence of a host-side sync.
    if flag_gems.vendor_name in {"mthreads", "metax", "iluvatar"}:
        pytest.skip("native put has no target-device trap for invalid indices")
    bad = -numel - 1 - bad_offset if negative else numel + bad_offset
    if flag_gems.vendor_name == "kunlunxin":
        # Native KLX raises IndexError on the call itself, before synchronize().
        inp = torch.randn(numel, dtype=torch.float32, device=flag_gems.device)
        index = torch.tensor([0, bad], dtype=torch.int64, device=inp.device)
        source = torch.randn(2, dtype=inp.dtype, device=inp.device)
        for op in (torch.put, flag_gems.put):
            with pytest.raises(IndexError, match="out of range"):
                op(inp, index, source, accumulate=accumulate)
        return
    code = textwrap.dedent(
        f"""
        import torch
        import flag_gems

        numel, bad, accumulate = {numel}, {bad}, {accumulate}
        inp = torch.randn(numel, dtype=torch.float32, device=flag_gems.device)
        index = torch.tensor([0, bad], dtype=torch.int64, device=flag_gems.device)
        source = torch.randn(2, dtype=torch.float32, device=flag_gems.device)

        # Success path must not synchronize (no host round trip on a valid call).
        flag_gems.put(inp, index[:1], source[:1], accumulate=accumulate)

        out = flag_gems.put(inp, index, source, accumulate=accumulate)
        flag_gems.runtime.torch_device_fn.synchronize()
        print("NO_ERROR")
        """
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    # The GCU driver dumps a ~500 MB device coredump when the SIP assert this test
    # deliberately trips fires; disable it so the crash subprocess doesn't litter
    # the working tree. A no-op on CUDA/ROCm.
    if flag_gems.vendor_name == "enflame":
        env["EFRT_ENABLE_GCU_COREDUMP"] = "false"
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert "NO_ERROR" not in proc.stdout, (
        "an out-of-range index was silently accepted; "
        f"stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}"
    )
    # CUDA reports a device-side assert/trap; ROCm surfaces the s_trap as an
    # HSA hardware exception.
    assert (
        "device-side assert" in proc.stderr
        or "trap" in proc.stderr.lower()
        or "HSA_STATUS_ERROR_EXCEPTION" in proc.stderr
        or "sip assert" in proc.stderr.lower()
    ), ("expected a device-side failure, got: " + proc.stderr[-300:])


@pytest.mark.put
@pytest.mark.parametrize("shape", [(64, 64), (20, 320, 15), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_put_non_contiguous(shape, dtype):
    # A transposed (non-contiguous) tensor exercises the multi-dim offset path.
    base = gen_input(shape, dtype, flag_gems.device)
    inp = base.transpose(0, 1)
    ref_inp = utils.to_reference(base).transpose(0, 1)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate=False)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source)
    res_out = flag_gems.put(inp, index, source)

    utils.gems_assert_close(res_out, ref_out, dtype)
    assert res_out.stride() == ref_out.stride()


@pytest.mark.put
@pytest.mark.parametrize(
    "shape, perm",
    [
        ((2, 3, 2, 3, 2), (4, 0, 3, 1, 2)),
        ((2, 3, 2, 3, 2, 3), (5, 0, 2, 1, 4, 3)),
        ((2, 2, 2, 3, 2, 2, 2), (6, 0, 5, 1, 4, 2, 3)),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_non_contiguous_high_rank(shape, perm, accumulate):
    # `put` places no limit on rank, so a permuted 6-D or 7-D `self` must work
    # rather than trip a rank assertion.
    dtype = torch.float32
    base = gen_input(shape, dtype, flag_gems.device)
    inp = base.permute(perm)
    ref_inp = utils.to_reference(base).permute(perm)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source, accumulate=accumulate)
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)
    assert res_out.stride() == ref_out.stride()


@pytest.mark.put
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_storage_offset(dtype, accumulate):
    # A view into the middle of a larger buffer. A kernel that assumed a zero
    # storage offset would corrupt the elements on either side of the view, so the
    # untouched remainder of the base tensor is checked too.
    base = gen_input((64,), dtype, flag_gems.device)
    base_snapshot = base.clone()
    inp = base[7:31].reshape(4, 6).t()
    ref_inp = utils.to_reference(inp)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source, accumulate=accumulate)
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)
    # `put` is out-of-place: neither the view nor its neighbours may change.
    assert torch.equal(base, base_snapshot)


@pytest.mark.put
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_non_contiguous_index_and_source(dtype, accumulate):
    # `index` and `source` are consumed in row-major flatten order, so a
    # transposed index/source pair must be read through its strides.
    inp = gen_input((64,), dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    if accumulate:
        index = (
            torch.randint(0, 64, (36,), dtype=torch.int64, device=flag_gems.device)
            .reshape(6, 6)
            .t()
        )
    else:
        index = (
            torch.randperm(64, device=flag_gems.device)[:36]
            .to(torch.int64)
            .reshape(6, 6)
            .t()
        )
    source = gen_source(36, dtype, flag_gems.device).reshape(6, 6).t()

    ref_out = torch.put(
        ref_inp,
        utils.to_reference(index),
        utils.to_reference(source),
        accumulate=accumulate,
    )
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)


@pytest.mark.put
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.complex64])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_empty_index(dtype, accumulate):
    # An empty index/source pair leaves `self` untouched.
    inp = gen_input((16,), dtype, flag_gems.device)
    index = torch.tensor([], dtype=torch.int64, device=flag_gems.device)
    source = torch.tensor([], dtype=dtype, device=flag_gems.device)

    ref_out = torch.put(
        utils.to_reference(inp),
        utils.to_reference(index),
        utils.to_reference(source),
        accumulate=accumulate,
    )
    res_out = flag_gems.put(inp, index, source, accumulate=accumulate)

    assert_put_close(res_out, ref_out, dtype, accumulate)


@pytest.mark.put
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_put_zero_sized_self(dtype):
    # An empty index into an empty `self` is a no-op; a non-empty one is an error.
    inp = torch.empty(0, dtype=dtype, device=flag_gems.device)
    empty_index = torch.tensor([], dtype=torch.int64, device=flag_gems.device)
    empty_source = torch.tensor([], dtype=dtype, device=flag_gems.device)

    ref_out = torch.put(
        utils.to_reference(inp),
        utils.to_reference(empty_index),
        utils.to_reference(empty_source),
    )
    res_out = flag_gems.put(inp, empty_index, empty_source)
    utils.gems_assert_equal(res_out, ref_out)

    with pytest.raises(IndexError):
        flag_gems.put(
            inp,
            torch.tensor([0], dtype=torch.int64, device=flag_gems.device),
            gen_source(1, dtype, flag_gems.device),
        )


@pytest.mark.put
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.complex64])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_does_not_mutate_self(dtype, accumulate):
    # `put` is the out-of-place variant: `self` must come back untouched.
    for inp in (
        gen_input((64,), dtype, flag_gems.device),
        gen_input((8, 12), dtype, flag_gems.device).t(),
    ):
        snapshot = inp.clone()
        index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
        flag_gems.put(inp, index, source, accumulate=accumulate)
        if flag_gems.vendor_name == "kunlunxin" and inp.is_complex():
            # Native KLX equal supports the real and imaginary components.
            utils.gems_assert_equal(
                torch.view_as_real(inp).cpu(), torch.view_as_real(snapshot).cpu()
            )
        else:
            utils.gems_assert_equal(inp, utils.to_reference(snapshot))


@pytest.mark.put
def test_put_device_mismatch():
    # ATen requires self/index/source to share a device and refuses to move them.
    inp = gen_input((16,), torch.float32, flag_gems.device)
    index = torch.tensor([0], dtype=torch.int64, device=flag_gems.device)
    source = gen_source(1, torch.float32, flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.put(inp, index.cpu(), source)
    with pytest.raises(RuntimeError):
        flag_gems.put(inp, index, source.cpu())


@pytest.mark.put
def test_put_invalid_dtypes():
    inp = gen_input((16,), torch.float32, flag_gems.device)
    index = torch.tensor([0], dtype=torch.int64, device=flag_gems.device)

    # index must be int64
    with pytest.raises(RuntimeError):
        flag_gems.put(
            inp,
            index.to(torch.int32),
            gen_source(1, torch.float32, flag_gems.device),
        )
    # source must share self's dtype; fp64 is only a usable "different dtype"
    # on devices that actually support it.
    if utils.fp64_is_supported:
        with pytest.raises(RuntimeError):
            flag_gems.put(inp, index, gen_source(1, torch.float64, flag_gems.device))
    # index and source must have the same number of elements
    with pytest.raises(IndexError):
        flag_gems.put(
            inp,
            torch.tensor([0, 1], dtype=torch.int64, device=flag_gems.device),
            gen_source(1, torch.float32, flag_gems.device),
        )


@pytest.mark.put
@pytest.mark.parametrize("shape", [(64,), (64, 64)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_put_index_source_diff_shapes(shape, dtype):
    # index and source may have different shapes as long as they share numel.
    inp = gen_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    count = max(1, inp.numel() // 2)
    # Unique indices for a deterministic, order-independent overwrite.
    index = torch.randperm(inp.numel(), device=flag_gems.device)[:count].to(torch.int64)
    # Reshape source to a different shape with the same number of elements.
    source = gen_source(count, dtype, flag_gems.device).reshape(
        (count // 4, 4) if count % 4 == 0 else (count,)
    )

    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    ref_out = torch.put(ref_inp, ref_index, ref_source)
    res_out = flag_gems.put(inp, index, source)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# put.out
# ---------------------------------------------------------------------------
@pytest.mark.put_out
@pytest.mark.parametrize("shape", PUT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_out(shape, dtype, accumulate):
    # `torch.put` has no `out=` overload, so the reference is `torch.ops.aten.put.out`,
    # which is available on CPU as well as CUDA and so works under --ref=cpu too.
    inp = gen_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)
    ref_out = torch.ops.aten.put.out(
        ref_inp, ref_index, ref_source, accumulate, out=ref_out
    )
    res_out = flag_gems.put_out(inp, index, source, accumulate, out=out)

    assert_put_close(res_out, ref_out, dtype, accumulate)
    assert_put_close(out, ref_out, dtype, accumulate)


@pytest.mark.put_out
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_put_out_non_contiguous_out(dtype, accumulate):
    # ATen writes into `out` through its own strides and leaves them alone.
    inp = gen_input((12, 8), dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)

    index, source = gen_index_and_source(inp, dtype, flag_gems.device, accumulate)
    ref_index = utils.to_reference(index)
    ref_source = utils.to_reference(source)

    out = torch.empty((8, 12), dtype=dtype, device=flag_gems.device).t()
    ref_out = torch.empty_like(utils.to_reference(out))
    ref_out = torch.ops.aten.put.out(
        ref_inp, ref_index, ref_source, accumulate, out=ref_out
    )
    res_out = flag_gems.put_out(inp, index, source, accumulate, out=out)

    assert_put_close(res_out, ref_out, dtype, accumulate)
    assert res_out is out


@pytest.mark.put_out
def test_put_out_invalid():
    inp = gen_input((16,), torch.float32, flag_gems.device)
    index = torch.tensor([0], dtype=torch.int64, device=flag_gems.device)
    source = gen_source(1, torch.float32, flag_gems.device)

    # `out` must share self's dtype and device; fp64 is only a usable
    # "different dtype" on devices that actually support it.
    if utils.fp64_is_supported:
        with pytest.raises(RuntimeError):
            flag_gems.put_out(
                inp,
                index,
                source,
                False,
                out=torch.empty(16, dtype=torch.float64, device=flag_gems.device),
            )
    with pytest.raises(RuntimeError):
        flag_gems.put_out(inp, index, source, False, out=torch.empty(16))


@pytest.mark.put_out
@pytest.mark.parametrize(
    "bad_arg",
    ["index_dtype", "source_dtype", "numel", "out_dtype"],
)
def test_put_out_error_leaves_out_untouched(bad_arg):
    """A rejected call must not write anything into ``out``.

    Native validates before it materializes anything, so a caller-provided
    buffer keeps its data on the error path. The ``out=`` overload used to
    copy ``self`` into ``out`` first, clobbering it before the dtype/numel
    validation ran.
    """
    if bad_arg in ("source_dtype", "out_dtype") and not utils.fp64_is_supported:
        pytest.skip("needs fp64 to build a different dtype")
    shape = (3, 4)
    inp = gen_input(shape, torch.float32, flag_gems.device)
    index = torch.tensor([0, 1], dtype=torch.int64, device=flag_gems.device)
    source = gen_source(2, torch.float32, flag_gems.device)
    out_dtype = torch.float32

    if bad_arg == "index_dtype":
        index = index.to(torch.int32)
    elif bad_arg == "source_dtype":
        source = source.to(torch.float64)
    elif bad_arg == "numel":
        source = source[:1]
    else:
        out_dtype = torch.float64

    sentinel = 99.0
    ref_out = torch.full(shape, sentinel, dtype=out_dtype, device=flag_gems.device)
    ref_exc = None
    try:
        torch.ops.aten.put.out(inp, index, source, False, out=ref_out)
    except (RuntimeError, IndexError) as e:
        ref_exc = e

    res_out = torch.full(shape, sentinel, dtype=out_dtype, device=flag_gems.device)
    with pytest.raises(type(ref_exc)) as exc_info:
        flag_gems.put_out(inp, index, source, False, out=res_out)

    assert str(exc_info.value) == str(ref_exc)
    assert torch.equal(
        res_out, torch.full(shape, sentinel, dtype=out_dtype, device=flag_gems.device)
    ), "out was mutated on the error path"
    assert torch.equal(res_out, ref_out)


@pytest.mark.put
def test_put_complex32_rejected():
    # Native CUDA `put` has no ComplexHalf kernel. `complex32` used to be routed
    # through the FP16 real-view path, silently producing a result where ATen
    # raises; the two must agree on the exception type and message.
    inp = torch.empty(4, dtype=torch.complex32, device=flag_gems.device)
    index = torch.tensor([0], dtype=torch.int64, device=flag_gems.device)
    source = torch.empty(1, dtype=torch.complex32, device=flag_gems.device)

    # Compare against the native call on the same device so the message and the
    # exception type are checked against the CUDA kernel, not the CPU fallback.
    with pytest.raises(NotImplementedError) as ref_err:
        torch.put(inp, index, source)
    with pytest.raises(NotImplementedError) as res_err:
        flag_gems.put(inp, index, source)

    assert str(ref_err.value) == str(res_err.value)


@pytest.mark.put_out
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
def test_put_out_empty_input_preserves_buffer():
    dev = flag_gems.device
    inp = torch.empty(0, device=dev)
    index = torch.tensor([0], device=dev, dtype=torch.int64)
    source = torch.ones(1, device=dev)
    out = torch.full((2, 3), 99.0, device=dev)
    before = utils.to_reference(out.clone())
    with pytest.raises(IndexError):
        flag_gems.put_out(inp, index, source, False, out=out)
    assert out.shape == before.shape
    utils.gems_assert_equal(out, before)
