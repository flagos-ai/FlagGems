"""Measure the PointwiseDynamic operator and layout sweeps against local ATen."""

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import importlib
from importlib import metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess


@dataclass(frozen=True)
class Case:
    operator: str
    layout: str
    size: int
    dtype: str


UPSTREAM = '09eccb25eda1b3426d0e8cca0e56b8b946e1466d'
LOSS = 'binary_cross_entropy_with_logits'
OPERATORS = ('add', 'mul', 'gelu', 'isclose', 'isinf', 'softplus', LOSS,
             'masked_fill', 'ldexp', 'isfinite')
UNARY = ('gelu', 'isinf', 'softplus', 'isfinite')
PREDICATES = ('isclose', 'isinf', 'isfinite')
ADD_LAYOUTS = ('contiguous', 'both_transposed', 'one_transposed', 'row_broadcast')
DTYPES = ('float16', 'float32')
NVIDIA_TRITON = '3.6.0'
POLICY_FIELDS = ('max_tile_size', 'max_grid_size', 'max_num_warps_per_cta',
                 'prefer_block_pointer', 'prefer_1d_tile', 'balance_grid')


def case_matrix(sizes, operators, dtypes):
    for size in sizes:
        for dtype in dtypes:
            for op in operators:
                if dtype not in operator_dtypes(op):
                    continue
                layouts = ADD_LAYOUTS if op == 'add' else ('contiguous',)
                for layout in layouts:
                    yield Case(op, layout, size, dtype)


def operator_dtypes(operator):
    return ('float32',) if operator == LOSS else DTYPES


def expected_logical_bytes(case):
    data_bytes = {'float16': 2, 'float32': 4}[case.dtype]
    output_bytes = 1 if case.operator in PREDICATES else data_bytes
    input_bytes = data_bytes
    if case.operator not in UNARY:
        input_bytes += 1 if case.operator == 'masked_fill' else data_bytes
    return case.size**2 * (input_bytes + output_bytes)


def make_args(torch, case, device, seed):
    # Generate CPU inputs from a private generator for identical values across vendors.
    generator = torch.Generator().manual_seed(seed)
    shape = (case.size, case.size)
    dtype = getattr(torch, case.dtype)

    def tensor(tensor_shape):
        return torch.rand(tensor_shape, dtype=dtype, generator=generator)

    lhs = tensor(shape)
    if case.operator in ('softplus', 'ldexp', 'masked_fill', LOSS, *PREDICATES):
        lhs.mul_(16).sub_(8)
    if case.operator in PREDICATES:
        lhs[0, :3] = torch.tensor([float('nan'), float('inf'), -float('inf')], dtype=dtype)
    if case.operator in UNARY:
        return (lhs.to(device),)
    rhs_shape = (1, case.size) if case.layout == 'row_broadcast' else shape
    rhs = tensor(rhs_shape)
    if case.operator == 'masked_fill':
        return lhs.to(device), (rhs > 0.65).to(device), 0.25
    if case.operator == 'ldexp':
        rhs.mul_(9).floor_().sub_(4)
    if case.operator == 'isclose':
        rhs[0, :3] = lhs[0, :3]
        if case.size >= 3:
            rhs[1].copy_(lhs[1])
            rhs[2].copy_(lhs[2] * 1.000004)
    if case.layout in {'both_transposed', 'one_transposed'}:
        rhs = rhs.t()
    if case.layout == 'both_transposed':
        lhs = lhs.t()
    return lhs.to(device), rhs.to(device)


def timer_for(device_module, args):
    def time(fn):
        for _ in range(args.warmup):
            fn()
        device_module.synchronize()
        starts = [device_module.Event(enable_timing=True) for _ in range(args.samples)]
        ends = [device_module.Event(enable_timing=True) for _ in range(args.samples)]
        for event in (*starts, *ends):
            event.record()
        device_module.synchronize()
        for start, end in zip(starts, ends):
            start.record()
            fn()
            end.record()
        device_module.synchronize()
        return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))

    return time, {
        'name': 'torch accelerator events',
        'cache': 'warm',
        'warmup_calls': args.warmup,
        'samples': args.samples,
        'statistic': 'median',
    }


def compiler_evidence(triton, vendor):
    version = str(triton.__version__)
    triton_path = Path(triton.__file__).resolve()
    owners = importlib_metadata.packages_distributions().get('triton', ())
    distributions = []
    for owner in sorted(set(owners)):
        distribution = importlib_metadata.distribution(owner)
        owns_import = any(
            path.name == triton_path.name and distribution.locate_file(path).resolve() == triton_path
            for path in distribution.files or ()
        )
        distributions.append({'name': owner, 'version': distribution.version,
                              'owns_import': owns_import})
    flagtree = (
        hasattr(triton, 'spec_call')
        or triton_path.with_name('_flagtree_spec.py').is_file()
        or any('flagtree' in item['name'].lower() and item['owns_import']
               for item in distributions)
    )
    if vendor == 'nvidia':
        official_record = {'name': 'triton', 'version': NVIDIA_TRITON, 'owns_import': True}
        if version != NVIDIA_TRITON or flagtree or official_record not in distributions:
            raise ValueError(
                f'NVIDIA requires the upstream triton=={NVIDIA_TRITON} distribution; '
                f'imported {version} from {triton_path}, distributions={distributions}, '
                f'FlagTree marker={flagtree}'
            )
    return {'version': version, 'module_path': str(triton_path),
            'distributions': distributions, 'flagtree_detected': flagtree}


def checked_latency(value):
    latency_ms = float(value)
    if not math.isfinite(latency_ms) or latency_ms <= 0:
        raise ValueError(f'Invalid latency: {latency_ms}')
    return latency_ms


def run_case(torch, case, operations, implementations, time, device, seed,
             jiterator, add_func):
    inputs = make_args(torch, case, device, seed)
    operation = operations[case.operator]
    candidate = implementations[case.operator]

    expected = operation(*inputs)
    actual = candidate(*inputs)
    assert_correct(torch, actual, expected, case.operator)
    del actual
    native_ms = checked_latency(time(lambda: operation(*inputs)))
    candidate_ms = checked_latency(time(lambda: candidate(*inputs)))

    # Effective traffic assumes one logical read per input and one output write.
    logical_bytes = expected_logical_bytes(case)
    strides = [list(tensor.stride()) for tensor in inputs if torch.is_tensor(tensor)]
    result = {'status': 'passed', 'shape': [case.size, case.size],
              'input_strides': strides,
              'baseline_ms': native_ms, 'flaggems_ms': candidate_ms,
              'speedup': native_ms / candidate_ms, 'logical_bytes': logical_bytes,
              'baseline_gbps': logical_bytes / (native_ms * 1e6),
              'flaggems_gbps': logical_bytes / (candidate_ms * 1e6)}
    if case.operator == 'add':
        result['task_rank'] = add_func.prepare_args(*inputs, 1)[0]
    if jiterator is not None and case.operator == 'add':
        try:
            assert_correct(torch, jiterator(*inputs), expected, case.operator)
            jit_ms = checked_latency(time(lambda: jiterator(*inputs)))
            result['jiterator'] = {'status': 'passed', 'ms': jit_ms,
                                  'gbps': logical_bytes / (jit_ms * 1e6)}
        except Exception as error:
            result['jiterator'] = {'status': 'failed', 'error_type': type(error).__name__,
                                  'error': str(error)}
    return result


def assert_correct(torch, actual, expected, operator):
    options = {'rtol': 2e-3, 'atol': 2e-3} if operator == 'gelu' else {}
    torch.testing.assert_close(actual.cpu(), expected.cpu(), **options)


def jiterator_add():
    from torch.cuda.jiterator import _create_jit_fn

    kernel = _create_jit_fn(
        'template <typename T> T paper_add(T lhs, T rhs) { return lhs + rhs; }'
    )

    def add(lhs, rhs, *, alpha=1):
        if alpha != 1:
            raise ValueError('The Jiterator experiment uses alpha=1')
        return kernel(lhs, rhs)

    return add


def git_state(package_path):
    repo = Path(__file__).resolve().parents[1]
    loaded_package = Path(package_path).resolve()
    if not loaded_package.is_relative_to(repo / 'src' / 'flag_gems'):
        raise ValueError(f'FlagGems was imported from outside the demo checkout: {loaded_package}')
    revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True)
    dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'],
                           check=True, capture_output=True, text=True)
    return {'commit': revision.stdout.strip(), 'tracked_changes': dirty.stdout.splitlines()}


def write_jsonl(stream, value):
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSONL results file')
    parser.add_argument('--expect-vendor', required=True, help='Expected FlagGems vendor name')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1024, 2048, 4096, 8192])
    parser.add_argument('--operators', choices=OPERATORS, nargs='+', default=list(OPERATORS))
    parser.add_argument('--dtypes', choices=DTYPES, nargs='+', default=list(DTYPES))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=25)
    parser.add_argument('--samples', type=int, default=101)
    parser.add_argument('--jiterator', action='store_true',
                        help='Also measure the CUDA Jiterator baseline for add')
    args = parser.parse_args()
    if min(*args.sizes, args.warmup, args.samples) <= 0:
        parser.error('tensor sizes, warmup calls, and sample count must be positive')
    if any(name in PREDICATES for name in args.operators) and min(args.sizes) < 3:
        parser.error('predicate coverage requires at least three elements per row')
    for values in (args.sizes, args.operators, args.dtypes):
        if len(values) != len(set(values)):
            parser.error('case selectors must not contain duplicates')
    if args.jiterator and (args.expect_vendor != 'nvidia' or 'add' not in args.operators):
        parser.error('--jiterator requires the NVIDIA backend and the add operator')

    import triton

    try:
        compiler = compiler_evidence(triton, args.expect_vendor)
    except ValueError as error:
        parser.error(str(error))

    import flag_gems
    import torch
    from flag_gems.runtime import torch_device_fn

    vendor = flag_gems.vendor_name
    if vendor != args.expect_vendor:
        parser.error(f'expected vendor {args.expect_vendor!r}, detected {vendor!r}')

    device = flag_gems.device
    get_name = getattr(torch_device_fn, 'get_device_name', None)
    if not torch_device_fn.is_available():
        parser.error(f'{vendor} device {device!r} is unavailable')
    target = triton.runtime.driver.active.get_current_target()
    timing, timing_config = timer_for(torch_device_fn, args)
    implementations = {name: getattr(flag_gems, name) for name in args.operators}
    if 'isclose' in implementations:
        implementations['isclose'] = partial(flag_gems.isclose, equal_nan=True)
    add_func = importlib.import_module(flag_gems.add.__module__).add_func
    jiterator = jiterator_add() if args.jiterator else None
    functional = torch.nn.functional
    operations = {
        'add': torch.add, 'mul': torch.mul, 'gelu': functional.gelu,
        'isclose': partial(torch.isclose, equal_nan=True), 'isinf': torch.isinf,
        'softplus': functional.softplus,
        LOSS: partial(functional.binary_cross_entropy_with_logits, reduction='none'),
        'masked_fill': torch.masked_fill, 'ldexp': torch.ldexp, 'isfinite': torch.isfinite,
    }
    cases = list(case_matrix(args.sizes, args.operators, args.dtypes))
    if not cases:
        parser.error('no operator supports the requested precisions')
    metadata = {'record': 'environment', 'schema_version': 1, 'vendor': vendor,
                'torch_device': str(device), 'device_name': get_name(torch_device_fn.current_device()) if get_name else None,
                'platform': platform.platform(), 'python': platform.python_version(),
                'torch': str(torch.__version__), 'triton': str(triton.__version__),
                'compiler': compiler,
                'triton_target': {'backend': target.backend, 'arch': target.arch,
                                  'warp_size': target.warp_size},
                'add_generator': type(add_func).__module__,
                'add_codegen_policy': {field: getattr(add_func.config, field, None)
                                       for field in POLICY_FIELDS},
                'torch_cuda': getattr(torch.version, 'cuda', None),
                'torch_hip': getattr(torch.version, 'hip', None),
                'source': git_state(flag_gems.__file__),
                'upstream': UPSTREAM,
                'implementation_modules': {name: getattr(flag_gems, name).__module__
                                           for name in implementations},
                'sizes': args.sizes, 'dtypes': args.dtypes, 'operators': args.operators,
                'seed': args.seed, 'timing': timing_config, 'planned_cases': len(cases),
                'jiterator': args.jiterator,
                'candidate': 'direct FlagGems PointwiseDynamic operator calls'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open('x', encoding='utf8') as stream, torch.inference_mode():
        write_jsonl(stream, metadata)
        for case in cases:
            row = {'record': 'case', **asdict(case)}
            try:
                result = run_case(torch, case, operations, implementations, timing, device,
                                  args.seed, jiterator, add_func)
                failures += result.get('jiterator', {}).get('status') == 'failed'
                row.update(result)
            except Exception as error:
                failures += 1
                row.update(status='failed', error_type=type(error).__name__, error=str(error))
            write_jsonl(stream, row)
        write_jsonl(stream, {'record': 'end', 'cases': len(cases), 'failed': failures})
    return int(failures != 0)


if __name__ == '__main__':
    raise SystemExit(main())
