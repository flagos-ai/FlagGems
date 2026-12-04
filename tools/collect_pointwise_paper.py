"""Validate raw NVIDIA runs and extract controlled tables and figure data."""

import argparse
import json
import math
from pathlib import Path
import statistics


LAYOUTS = ('contiguous', 'both_transposed', 'one_transposed', 'row_broadcast')
FIGURE4_CASES = [('add', 'contiguous'), ('mul', 'contiguous'), ('gelu', 'contiguous'),
                 ('silu', 'contiguous'), ('add', 'row_broadcast'), ('add', 'one_transposed')]
SIZE_POINTS = (2048, 4096, 8192)


def read_run(path, chip):
    with path.open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream]
    if len(records) < 3:
        raise ValueError(f'{path}: run is missing environment, cases, or terminal record')
    metadata, *rows, end = records
    if metadata.get('record') != 'environment' or metadata.get('schema_version') != 1:
        raise ValueError(f'{path}: unrecognized run schema')
    name = str(metadata.get('device_name', '')).upper()
    if metadata.get('vendor') != 'nvidia' or chip.upper() not in name:
        raise ValueError(f'{path}: {metadata.get("device_name")!r} is not the expected {chip} device')
    compiler = metadata.get('compiler', {})
    official_record = {'name': 'triton', 'version': '3.6.0', 'owns_import': True}
    if (compiler.get('version') != '3.6.0' or compiler.get('flagtree_detected') is not False
            or official_record not in compiler.get('distributions', ())):
        raise ValueError(f'{path}: run lacks upstream Triton 3.6.0 provenance')
    failures = sum(row.get('status') == 'failed' or
                   row.get('jiterator', {}).get('status') == 'failed' for row in rows)
    if end != {'record': 'end', 'cases': len(rows), 'failed': failures}:
        raise ValueError(f'{path}: inconsistent terminal record')
    if 'planned_cases' in metadata and metadata['planned_cases'] != len(rows):
        raise ValueError(f'{path}: incomplete planned case matrix')
    for row in rows:
        if row.get('record') != 'case' or row.get('status') not in {'passed', 'failed'}:
            raise ValueError(f'{path}: malformed case {row}')
    return metadata, rows


def keyed(rows, key):
    result = {}
    for row in rows:
        case = key(row)
        if case in result:
            raise ValueError(f'duplicate case {case!r}')
        result[case] = row
    return result


def positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'invalid raw measurement {value!r}')
    return value


def measured(rows, key):
    row = rows.get(key)
    if row is None or row['status'] != 'passed':
        raise ValueError(f'missing successful case {key!r}')
    return row


def layout_metrics(row):
    width = 4 if row['dtype'] == 'float32' else 2
    size = row['size']
    volume = size * size * width * 3
    if row['shape'] != [size, size] or row['logical_bytes'] != volume:
        raise ValueError(f'inconsistent layout shape or logical volume for {size}, {row["dtype"]}')
    baseline_ms = positive(row['baseline_ms'])
    generated_ms = positive(row['flaggems_ms'])
    return {'size': size, 'layout': row['layout'], 'task_rank': row['task_rank'],
            'aten_gbps': volume / (baseline_ms * 1e6), 'pwd_gbps': volume / (generated_ms * 1e6),
            'pwd_over_aten': baseline_ms / generated_ms}


def layout_table(rows, dtype):
    return [layout_metrics(measured(rows, ('add', layout, size, dtype)))
            for size in SIZE_POINTS for layout in LAYOUTS]


def layout_cliff(table):
    fast = max(row['pwd_gbps'] for row in table if row['task_rank'] == 1)
    mixed = [row for row in table if row['layout'] == 'one_transposed']
    generic = statistics.mean(row['pwd_gbps'] for row in mixed)
    return {'fast_path_gbps': fast, 'mean_mixed_gbps': generic, 'fast_over_mixed': fast / generic,
            'mean_mixed_over_aten': statistics.mean(row['pwd_over_aten'] for row in mixed)}


def figure4(rows):
    result = []
    for dtype in ('float16', 'float32'):
        for size in (1024, 4096, 8192):
            for op, layout in FIGURE4_CASES:
                row = measured(rows, (op, layout, size, dtype))
                ratio = positive(row['baseline_ms']) / positive(row['flaggems_ms'])
                result.append(dict(dtype=dtype, size=size, operator=op, layout=layout,
                                   pwd_over_aten=ratio))
    return result


def figure5(rows, dtype):
    result = []
    for layout in LAYOUTS:
        row = measured(rows, ('add', layout, 8192, dtype))
        jiterator = row.get('jiterator')
        if jiterator is None or jiterator.get('status') != 'passed':
            raise ValueError(f'missing successful Jiterator result for {layout}, {dtype}')
        values = layout_metrics(row)
        values['jiterator_gbps'] = row['logical_bytes'] / (positive(jiterator['ms']) * 1e6)
        result.append(values)
    return result


def rank_results(metadata, rows):
    if metadata.get('suite') != 'rank_and_traversal' or metadata.get('max_rank') != 6:
        raise ValueError('Figure 6 requires the rank and traversal suite through rank 6')
    rows_by_name = keyed(rows, lambda row: row['name'])
    names = ['contiguous_rank1', 'contiguous_rank2_forced',
             *(f'mixed_rank{rank}' for rank in range(2, 7)),
             'mixed_swapped_iteration', 'mixed_column_major_output']
    result = [measured(rows_by_name, name) for name in names]
    volumes = {row['logical_bytes'] for row in result}
    if len(volumes) != 1:
        raise ValueError('rank ablation must use a fixed logical data volume')
    return result


def operator_key(row):
    return row['operator'], row['layout'], row['size'], row['dtype']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h100', required=True, type=Path)
    parser.add_argument('--h20', required=True, type=Path)
    parser.add_argument('--rank', required=True, type=Path)
    parser.add_argument('--layout-dtype', required=True, choices=('float16', 'float32'))
    args = parser.parse_args()
    try:
        h100_env, h100_rows = read_run(args.h100, 'H100')
        h20_env, h20_rows = read_run(args.h20, 'H20')
        rank_env, rank_rows = read_run(args.rank, 'H100')
        if len({env['source']['commit'] for env in (h100_env, h20_env, rank_env)}) != 1:
            raise ValueError('controlled results refer to different FlagGems commits')
        h100 = keyed(h100_rows, operator_key)
        h20 = keyed(h20_rows, operator_key)
        h100_layouts = layout_table(h100, args.layout_dtype)
        h20_layouts = layout_table(h20, args.layout_dtype)
        result = {
            'environment': {'h100': h100_env, 'h20': h20_env, 'rank': rank_env},
            'layout_dtype': args.layout_dtype,
            'table4': h100_layouts,
            'table5': {'sizes': SIZE_POINTS, 'h100': layout_cliff(h100_layouts),
                       'h20': layout_cliff(h20_layouts)},
            'figure4': figure4(h100),
            'figure5': figure5(h100, args.layout_dtype),
            'figure6_and_rank_ablations': rank_results(rank_env, rank_rows),
        }
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
