import triton
import triton.language as tl


@triton.jit
def _gather_scatter(
    source,
    source_rows,
    destination_rows,
    output,
    count,
    source_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < count
    source_row = tl.load(source_rows + offsets, mask=mask, other=0)
    destination_row = tl.load(destination_rows + offsets, mask=mask, other=0)
    values = tl.load(source + source_row * source_stride, mask=mask, other=0)
    tl.store(output + destination_row, values, mask=mask)


def gather_scatter(source, source_rows, destination_rows, output):
    """Gather column zero and scatter to distinct, in-bounds destinations.

    The runner provides contiguous int64 index vectors and non-overlapping
    int32 buffers on the same device. Source rows may repeat.
    """
    count = source_rows.numel()
    if count:
        _gather_scatter[(triton.cdiv(count, 256),)](
            source, source_rows, destination_rows, output, count,
            source.stride(0), 256, num_warps=4,
        )
