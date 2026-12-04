"""Measure controlled PointwiseDynamic rank and traversal-order ablations on NVIDIA."""

import argparse
import hashlib
from pathlib import Path
import statistics
import time

from pointwise_paper import checked_latency, compiler_evidence, git_state, timer_for, write_jsonl


def split_outer_axis(side_log2, rank):
    """Split the outer axis without changing the last extent or physical indexing."""
    exponent, remainder = divmod(side_log2, rank - 1)
    outer = tuple(2 ** (exponent + (idx < remainder)) for idx in range(rank - 1))
    return (*outer, 2 ** side_log2)


def source_evidence(add_func, rank):
    info = add_func.get_kernel_info(rank)
    source = Path(info.file_path).read_bytes()
    return {'module': Path(info.file_path).name, 'kernel': info.kernel_name,
            'wrapper': info.wrapper_name, 'lines': len(source.splitlines()),
            'sha256': hashlib.sha256(source).hexdigest()}


def submit_latency_us(fn, synchronize, samples):
    elapsed_ns = []
    for _ in range(samples):
        # Drain the stream outside the measured interval to avoid queue backpressure.
        synchronize()
        start = time.perf_counter_ns()
        fn()
        elapsed_ns.append(time.perf_counter_ns() - start)
    synchronize()
    return statistics.median(elapsed_ns) / 1000


def measure(torch, add_func, label, views, canonical, expected, bench, sync, samples):
    lhs, rhs, out = views
    rank = lhs.ndim
    if not (lhs.shape == rhs.shape == out.shape):
        raise ValueError('Direct generated wrappers require equal task shapes')
    launch = add_func.instantiate(rank)

    def call():
        launch(lhs, rhs, 1, out0=out)

    call()
    torch.testing.assert_close(canonical, expected)
    device_ms = checked_latency(bench(call))
    submit_us = submit_latency_us(call, sync, samples)
    logical_bytes = 3 * canonical.numel() * canonical.element_size()
    return {'record': 'case', 'status': 'passed', 'name': label, 'task_rank': rank,
            'shape': list(lhs.shape), 'strides': [list(tensor.stride()) for tensor in views],
            'logical_bytes': logical_bytes, 'device_ms': device_ms,
            'effective_gbps': logical_bytes / (1e6 * device_ms), 'host_submit_us': submit_us,
            'generated_source': source_evidence(add_func, rank)}


def rank_cases(torch, lhs, rhs, out, side_log2, max_rank):
    expected = torch.add(lhs, rhs)
    # Compare rank 1 and forced rank 2 through the same preallocated wrapper interface.
    flat_views = (lhs.view(-1), rhs.view(-1), out.view(-1))
    yield 'contiguous_rank1', flat_views, out, expected
    yield 'contiguous_rank2_forced', (lhs, rhs, out), out, expected
    del expected

    rhs = rhs.t()
    expected = torch.add(lhs, rhs)
    for rank in range(2, max_rank + 1):
        shape = split_outer_axis(side_log2, rank)
        views = (lhs.view(shape), rhs.view(shape), out.view(shape))
        yield f'mixed_rank{rank}', views, out, expected

    # The transposed views change iteration order while sharing the original output
    # storage. The second contrast also changes the physical output layout.
    yield 'mixed_swapped_iteration', (lhs.t(), rhs.t(), out.t()), out, expected
    # Transpose a fresh contiguous buffer to obtain a column-major output.
    column_out = torch.empty_like(out).t()
    yield 'mixed_column_major_output', (lhs, rhs, column_out), column_out, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--side-log2', type=int, default=12,
                        help='Log2 of the two base matrix dimensions')
    parser.add_argument('--max-rank', type=int, default=6)
    parser.add_argument('--dtype', choices=('float16', 'float32'), default='float32')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=25)
    parser.add_argument('--samples', type=int, default=101)
    parser.add_argument('--submit-samples', type=int, default=31)
    args = parser.parse_args()
    if not 2 <= args.max_rank <= args.side_log2 + 1:
        parser.error('require 2 <= max-rank <= side-log2 + 1 for non-singleton axes')
    if min(args.warmup, args.samples, args.submit_samples) <= 0:
        parser.error('timing intervals and sample count must be positive')

    import triton

    try:
        compiler = compiler_evidence(triton, 'nvidia')
    except ValueError as error:
        parser.error(str(error))

    import flag_gems
    import torch
    from flag_gems.ops.add import add_func
    from flag_gems.runtime import torch_device_fn

    if flag_gems.vendor_name != 'nvidia':
        parser.error(f'expected NVIDIA, detected {flag_gems.vendor_name!r}')
    bench, timing = timer_for(torch_device_fn, args)
    side = 2 ** args.side_log2
    metadata = {'record': 'environment', 'schema_version': 1, 'suite': 'rank_and_traversal',
                'vendor': flag_gems.vendor_name, 'device_name': torch_device_fn.get_device_name(),
                'torch': str(torch.__version__), 'triton': str(triton.__version__),
                'compiler': compiler,
                'torch_cuda': getattr(torch.version, 'cuda', None),
                'source': git_state(flag_gems.__file__),
                'timing': timing, 'submit_samples': args.submit_samples, 'side': side,
                'seed': args.seed, 'dtype': args.dtype, 'max_rank': args.max_rank}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    rows = 0
    with args.output.open('x', encoding='utf8') as stream, torch.inference_mode():
        write_jsonl(stream, metadata)
        generator = torch.Generator().manual_seed(args.seed)
        dtype = getattr(torch, args.dtype)
        buffers = [torch.rand((side, side), generator=generator, dtype=dtype).to(flag_gems.device)
                   for _ in range(2)]
        out = torch.empty_like(buffers[0])
        cases = rank_cases(torch, *buffers, out, args.side_log2, args.max_rank)
        for label, views, canonical, expected in cases:
            rows += 1
            try:
                result = measure(torch, add_func, label, views, canonical, expected, bench,
                                 torch_device_fn.synchronize, args.submit_samples)
            except Exception as error:
                failures += 1
                result = {'record': 'case', 'status': 'failed', 'name': label,
                          'error_type': type(error).__name__, 'error': str(error)}
            write_jsonl(stream, result)
        write_jsonl(stream, {'record': 'end', 'cases': rows, 'failed': failures})
    return int(failures != 0)


if __name__ == '__main__':
    raise SystemExit(main())
