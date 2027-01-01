import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chunk_cat_1d(dtype):
    # Test 1D tensor with single input
    shapes = [(16,), (32,), (64,)]
    num_chunks_list = [2, 4]

    for shape in shapes:
        for num_chunks in num_chunks_list:
            inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
            ref_inp = utils.to_reference(inp)

            ref_out = torch.ops.aten._chunk_cat.default(
                [ref_inp], dim=0, num_chunks=num_chunks
            )
            res_out = flag_gems._chunk_cat([inp], dim=0, num_chunks=num_chunks)

            utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chunk_cat_2d_dim0(dtype):
    # Test 2D tensor with dim=0
    shapes = [(8, 16), (16, 32)]
    num_chunks_list = [2, 4]

    for shape in shapes:
        for num_chunks in num_chunks_list:
            inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
            ref_inp = utils.to_reference(inp)

            ref_out = torch.ops.aten._chunk_cat.default(
                [ref_inp], dim=0, num_chunks=num_chunks
            )
            res_out = flag_gems._chunk_cat([inp], dim=0, num_chunks=num_chunks)

            utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chunk_cat_2d_dim1(dtype):
    # Test 2D tensor with dim=1
    shapes = [(8, 16), (16, 32)]
    num_chunks_list = [2, 4]

    for shape in shapes:
        for num_chunks in num_chunks_list:
            inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
            ref_inp = utils.to_reference(inp)

            ref_out = torch.ops.aten._chunk_cat.default(
                [ref_inp], dim=1, num_chunks=num_chunks
            )
            res_out = flag_gems._chunk_cat([inp], dim=1, num_chunks=num_chunks)

            utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chunk_cat_multiple_tensors(dtype):
    # Test with multiple input tensors
    shape = (8, 16)
    num_chunks = 2

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.ops.aten._chunk_cat.default(
        [ref_inp1, ref_inp2], dim=0, num_chunks=num_chunks
    )
    res_out = flag_gems._chunk_cat([inp1, inp2], dim=0, num_chunks=num_chunks)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape, dim, num_chunks",
    # ATen folds the dimensions after `dim` into the last output dimension and zero
    # pads the last chunk up to the chunk size.
    [
        ((2, 5, 3), 1, 2),
        ((2, 3, 4, 5), 2, 3),
        ((2, 3, 4, 5), -1, 3),
        ((2, 3, 4, 5), -2, 8),
    ],
)
def test_chunk_cat_trailing_dims(shape, dim, num_chunks, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    if dim < 0 and flag_gems.vendor_name == "ascend":
        # aten::_chunk_cat of torch-npu 2.10.0 gives its shape helper the negative
        # dim unwrapped: the helper indexes out of bounds, a segfault for -2.
        ref_inp = inp.cpu()

    ref_out = torch.ops.aten._chunk_cat([ref_inp], dim=dim, num_chunks=num_chunks)
    res_out = flag_gems._chunk_cat([inp], dim=dim, num_chunks=num_chunks)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shapes, dim, num_chunks",
    # In every chunk the tensors lie side by side along the last dimension.
    [
        ([(4, 6), (4, 6)], 1, 3),
        ([(2, 5, 3)] * 3, 1, 2),
        ([(2, 3, 4, 5)] * 2, 2, 4),
        ([(4, 6), (4, 8)], 1, 2),
    ],
)
def test_chunk_cat_several_tensors(shapes, dim, num_chunks, dtype):
    inputs = [
        torch.randn(shape, dtype=dtype, device=flag_gems.device) for shape in shapes
    ]

    ref_out = torch.ops.aten._chunk_cat(
        [utils.to_reference(inp) for inp in inputs], dim=dim, num_chunks=num_chunks
    )
    res_out = flag_gems._chunk_cat(inputs, dim=dim, num_chunks=num_chunks)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("dim, num_chunks", [(0, 2), (1, 2)])
def test_chunk_cat_non_contiguous(dim, num_chunks, dtype):
    inp = torch.randn((4, 3), dtype=dtype, device=flag_gems.device).t()

    ref_out = torch.ops.aten._chunk_cat(
        [utils.to_reference(inp)], dim=dim, num_chunks=num_chunks
    )
    res_out = flag_gems._chunk_cat([inp], dim=dim, num_chunks=num_chunks)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.chunk_cat
def test_chunk_cat_rejects_empty_tensor():
    inp = torch.empty((0, 3), device=flag_gems.device)

    # torch_npu accepts an empty tensor: the CPU implementation of ATen holds
    # the contract.
    with pytest.raises(Exception, match="non-empty"):
        torch.ops.aten._chunk_cat([utils.to_reference(inp).cpu()], dim=0, num_chunks=2)
    with pytest.raises(Exception, match="non-empty"):
        flag_gems._chunk_cat([inp], dim=0, num_chunks=2)


@pytest.mark.chunk_cat
def test_chunk_cat_zero_tensor():
    # A zero tensor has no storage to read. Its chunks are the zeros it stands
    # for, also next to the chunks of another tensor.
    zero = flag_gems._efficientzerotensor((8,), device=flag_gems.device)
    assert zero._is_zerotensor()
    value = torch.arange(8.0, device=flag_gems.device)
    zeros = torch.zeros_like(value)
    for tensors, values in (
        ([zero, zero], [zeros, zeros]),
        ([zero], [zeros]),
        ([value, zero], [value, zeros]),
    ):
        ref_out = torch.ops.aten._chunk_cat(
            [utils.to_reference(tensor_value) for tensor_value in values],
            dim=0,
            num_chunks=2,
        )
        res_out = flag_gems._chunk_cat(tensors, dim=0, num_chunks=2)
        assert not res_out._is_zerotensor()
        utils.gems_assert_close(res_out, ref_out, ref_out.dtype)


COMPLEX_DTYPES = (
    [torch.complex64, torch.complex128] if utils.complex_is_supported else []
)


def _cpu_reference(inp):
    """The reference of the complex dtypes runs on the CPU: torch_xmlir of Kunlunxin
    answers ``aten::_chunk_cat`` of a complex tensor with NOT IMPLEMENTED."""
    return utils.to_reference(inp).cpu()


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("conjugated", [False, True])
@pytest.mark.parametrize("count", [1, 2])
def test_chunk_cat_complex(dtype, conjugated, count):
    inputs = [
        utils.randn((4, 6), dtype=dtype, device=flag_gems.device) for _ in range(count)
    ]
    if conjugated:
        # The view keeps the stored values and carries a lazy bit.
        inputs = [inp.conj() for inp in inputs]

    ref_out = torch.ops.aten._chunk_cat(
        [_cpu_reference(inp) for inp in inputs], dim=1, num_chunks=3
    )
    res_out = flag_gems._chunk_cat(inputs, dim=1, num_chunks=3)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.chunk_cat
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("count", [1, 2])
def test_chunk_cat_negative_view(dtype, count):
    # .conj().imag is a contiguous view whose storage holds the negated values.
    inp = utils.randn((2, 3, 4), dtype=dtype, device=flag_gems.device).conj().imag
    assert inp.is_neg()
    inputs = [inp] * count

    ref_out = torch.ops.aten._chunk_cat(
        [_cpu_reference(inp) for inp in inputs], dim=1, num_chunks=2
    )
    res_out = flag_gems._chunk_cat(inputs, dim=1, num_chunks=2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.chunk_cat
def test_chunk_cat_more_than_int32_elements():
    # The output has more elements than an int32 offset reaches although the size
    # of every input tensor still fits in it.
    if flag_gems.vendor_name == "enflame":
        # The GCU cuda-shim requires a query without a device argument.
        device_api = torch.cuda
    else:
        device_api = flag_gems.runtime.torch_device_fn
    if not hasattr(device_api, "mem_get_info"):
        pytest.skip("needs a device free-memory query")
    free_bytes, _ = device_api.mem_get_info()
    if free_bytes < 5 * 2**30:
        pytest.skip(f"needs about 4 GiB of free device memory, found {free_bytes}")

    size = 2**30 + 512
    period = 2**16
    tile = torch.arange(period, device=flag_gems.device).remainder(251).to(torch.uint8)
    other = torch.arange(period, device=flag_gems.device).remainder(241).to(torch.uint8)
    inputs = [
        tile.repeat(size // period + 1)[:size],
        other.repeat(size // period + 1)[:size],
    ]
    res_out = flag_gems._chunk_cat(inputs, dim=0, num_chunks=2)
    del inputs
    assert res_out.shape == (2, size)

    # With FlagGems registered, the operator of ATen on the device is this one, so
    # the reference comes from the host. Both inputs are periodic, and a column of
    # the output is the row of its chunk in the first or in the second input.
    patterns = (tile.cpu(), other.cpu())

    def columns_of_the_reference(start, stop, patterns, chunk_width):
        columns = torch.arange(start, stop, dtype=torch.int64)
        rows = columns % chunk_width
        first = columns < chunk_width
        host = torch.empty((2, stop - start), dtype=patterns[0].dtype)
        for chunk in range(2):
            index = (chunk * chunk_width + rows) % patterns[0].numel()
            host[chunk] = torch.where(first, patterns[0][index], patterns[1][index])
        return host

    # The layout of the formula is the one of ATen, checked on a small input of the host.
    short = [pattern[:8].repeat(6)[:44] for pattern in patterns]
    chunk_width = 44 // 2
    torch.testing.assert_close(
        columns_of_the_reference(
            0, 44, (patterns[0][:8], patterns[1][:8]), chunk_width
        ),
        torch.ops.aten._chunk_cat(short, dim=0, num_chunks=2),
    )

    chunk_width = size // 2
    for start in range(0, size, 2**28):
        stop = min(start + 2**28, size)
        utils.gems_assert_equal(
            res_out[:, start:stop].cpu(),
            columns_of_the_reference(start, stop, patterns, chunk_width),
        )


@pytest.mark.chunk_cat
def test_chunk_cat_on_another_device():
    # The kernel is launched on the device of the inputs, not on the current one.
    device_api = flag_gems.runtime.torch_device_fn
    count = getattr(device_api, "device_count", lambda: 0)()
    if count < 2:
        pytest.skip("needs two devices")
    other = torch.device(flag_gems.device, (device_api.current_device() + 1) % count)
    inputs = [torch.randn((4, 6), device=other) for _ in range(2)]

    # torch_npu allocates the output of aten::_chunk_cat on the current device,
    # so the reference of tensors on another device comes from the host.
    ref_out = torch.ops.aten._chunk_cat(
        [inp.cpu() for inp in inputs], dim=1, num_chunks=3
    )
    res_out = flag_gems._chunk_cat(inputs, dim=1, num_chunks=3)

    assert res_out.device == other
    utils.gems_assert_close(res_out, ref_out, torch.float32)
