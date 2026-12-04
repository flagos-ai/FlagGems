"""Validate accelerator records and generate the paper's JSON and LaTeX inputs."""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import statistics
from xml.etree import ElementTree


CHIPS = {
    'h100': ('NVIDIA H100', 'nvidia', ('H100',)),
    'h20': ('NVIDIA H20', 'nvidia', ('H20',)),
    'v150': ('Iluvatar V150', 'iluvatar', ('V150',)),
    '810e': ('T-Head 810E', 'thead', ('810E',)),
    '910b4': ('Ascend 910B4', 'ascend', ('910B', '910B4')),
    'p800': ('Kunlunxin P800', 'kunlunxin', ('P800', 'GPU')),
    'bw1100': ('Hygon BW1100', 'hygon', ('BW1100', 'BW1101')),
}
SIZES = (1024, 2048, 4096, 8192)
DTYPES = ('float16', 'float32')
OPS = ('add', 'mul', 'gelu', 'silu')
LAYOUTS = ('contiguous', 'both_transposed', 'one_transposed', 'row_broadcast')
CASES = set(product(('add',), LAYOUTS, SIZES, DTYPES)) | set(
    product(OPS[1:], ('contiguous',), SIZES, DTYPES)
)
TIMER = {'name': 'torch accelerator events', 'cache': 'warm',
         'warmup_calls': 25, 'samples': 101, 'statistic': 'median'}
OFFICIAL = {'name': 'triton', 'version': '3.6.0', 'owns_import': True}


def read_run(path, chip):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) < 3:
        raise ValueError(f'{path}: missing environment, cases or terminal record')
    env, *rows, end = records
    label, vendor, names = CHIPS[chip]
    if (env.get('record'), env.get('schema_version'), env.get('vendor')) != ('environment', 1, vendor):
        raise ValueError(f'{path}: invalid environment for {label}')
    if not any(name in env['device_name'].upper() for name in names):
        raise ValueError(f'{path}: unexpected device {env["device_name"]!r}')
    if chip == 'p800':
        device_report = (path.parent / 'device.txt').read_text()
        if env['triton_target']['backend'] != 'xpu' or 'P800 OAM' not in device_report:
            raise ValueError(f'{path}: missing physical P800 and Triton XPU evidence')
    compiler = env['compiler']
    if vendor == 'nvidia' and (
        compiler['version'] != '3.6.0' or compiler['flagtree_detected']
        or OFFICIAL not in compiler['distributions']
    ):
        raise ValueError(f'{path}: missing upstream Triton 3.6.0 provenance')
    if env['timing'] != TIMER or env['seed'] != 42 or env['source']['tracked_changes']:
        raise ValueError(f'{path}: expected default timing, seed and a clean source checkout')
    if not all(row['record'] == 'case' and row['status'] in ('passed', 'failed') for row in rows):
        raise ValueError(f'{path}: malformed case record')
    failed = sum(row['status'] == 'failed' or row.get('jiterator', {}).get('status') == 'failed'
                 for row in rows)
    if end != {'record': 'end', 'cases': len(rows), 'failed': failed}:
        raise ValueError(f'{path}: invalid terminal record')
    return env, rows


def timing_metrics(row):
    expected = row['size'] ** 2 * (4 if row['dtype'] == 'float32' else 2)
    expected *= 3 if row['operator'] in ('add', 'mul') else 2
    base, pwd = (float(row[k]) for k in ('baseline_ms', 'flaggems_ms'))
    if row['logical_bytes'] != expected or not all(
        math.isfinite(value) and value > 0 for value in (base, pwd)
    ):
        raise ValueError(f'invalid data volume or latencies for {row}')
    return {'aten_gbps': expected / (base * 1e6), 'pwd_gbps': expected / (pwd * 1e6),
            'speedup': base / pwd}


def accuracy_evidence(path):
    xml = ElementTree.parse(path)
    cases = xml.findall('.//testcase')
    ids = sorted(f'{case.attrib["classname"]}.{case.attrib["name"]}' for case in cases)
    if len(ids) != 19 or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: expected 19 distinct accuracy tests')
    return {'cases': len(cases), 'passed': sum(len(case) == 0 for case in cases),
            'failed': sum(case.find('failure') is not None or case.find('error') is not None
                          for case in cases),
            'skipped': sum(case.find('skipped') is not None for case in cases),
            'test_ids': ids}


def load_chip(root, chip):
    folder = root / chip
    env, rows = read_run(folder / 'operators.jsonl', chip)
    keys = [(r['operator'], r['layout'], r['size'], r['dtype']) for r in rows]
    if len(keys) != len(CASES) or set(keys) != CASES or env['planned_cases'] != len(CASES):
        raise ValueError(f'{folder}: incomplete or duplicate operator cases')
    indexed = dict(zip(keys, rows))
    passed = [timing_metrics(r)['speedup'] for r in rows if r['status'] == 'passed']
    return env, accuracy_evidence(folder / 'accuracy.xml'), indexed, {
        'planned': len(rows), 'passed': len(passed),
        'geomean_speedup': statistics.geometric_mean(passed) if passed else None,
    }


def load_rank(root):
    env, rows = read_run(root / 'h100/rank.jsonl', 'h100')
    by_name = {r['name']: r for r in rows}
    names = ['contiguous_rank1', 'contiguous_rank2_forced',
             *(f'mixed_rank{rank}' for rank in range(2, 7)),
             'mixed_swapped_iteration', 'mixed_column_major_output']
    if (env['side'], env['max_rank'], env['dtype'], env['submit_samples']) != (4096, 6, 'float32', 31):
        raise ValueError('The rank run must use the documented paper configuration.')
    if len(rows) != len(names) or set(by_name) != set(names):
        raise ValueError('The rank run has unexpected cases.')
    for row in rows:
        if row['status'] != 'passed' or row['logical_bytes'] != 3 * 4096 ** 2 * 4:
            raise ValueError(f'Invalid rank case {row}')
    return env, by_name


def table(header, rows, columns):
    return ('\\begin{tabular}{@{}' + columns + '@{}}\n\\toprule\n' +
            ' & '.join(header) + r' \\' + '\n\\midrule\n' +
            ''.join(' & '.join(row) + r' \\' + '\n' for row in rows) +
            '\\bottomrule\n\\end{tabular}\n')


def compact_version(env):
    compiler = env['compiler']
    owners = [dist['version'] for dist in compiler['distributions'] if dist['owns_import']]
    return owners[0] if len(owners) == 1 else compiler['version']


def measure(cases, op, layout, dtype, size=8192):
    row = cases[(op, layout, size, dtype)]
    return timing_metrics(row) if row['status'] == 'passed' else {}


def fmt(values, key, places=0):
    return f'{values[key]:.{places}f}' if key in values else '--'


def generate(root, out, allowed_missing):
    audit = json.loads((root / 'upstream-audit.json').read_text())
    run = {}
    for chip in CHIPS:
        if chip not in allowed_missing or (root / chip / 'operators.jsonl').exists():
            run[chip] = load_chip(root, chip)
    rank_env, rank = load_rank(root)
    env, accuracy, h100, _ = run['h100']
    if len({entry[0]['source']['commit'] for entry in run.values()} |
           {rank_env['source']['commit']}) != 1:
        raise ValueError('Device results do not use the same experiment revision.')
    if len({tuple(entry[1]['test_ids']) for entry in run.values()}) != 1:
        raise ValueError('Device results do not use the same accuracy corpus.')

    policy = audit['policy_source']
    bounds = policy['bounds']
    tiles = [row['tile'] for row in bounds.values()]
    warps = [row['warps'] for row in bounds.values()]
    macros = {
        'PwdCommit': audit['revision'][:9],
        'PwdLoC': audit['generator']['lines'],
        'PwdSites': audit['definition_count'],
        'PwdFiles': audit['files_with_definitions'],
        'PwdNumEmitters': len(audit['generator']['body_emitters']),
        'PwdNumFields': len(policy['fields']),
        'PwdNumBackends': len(bounds),
        'PwdTileMin': min(tiles), 'PwdTileMax': max(tiles),
        'PwdTileRatio': max(tiles) // min(tiles),
        'PwdWarpMin': min(warps), 'PwdWarpMax': max(warps),
        'PwdNumPromotionKinds': len(audit['promotion_counts']),
        'PwdTopPromotion': max(audit['promotion_counts'], key=audit['promotion_counts'].get),
        'DemoTriton': env['compiler']['version'],
        'DemoRevision': env['source']['commit'][:9],
        'DemoAccuracyPassed': accuracy['passed'],
        'DemoAccuracyCases': accuracy['cases'],
        'DemoDevices': len(run),
        'DemoOperatorCases': len(CASES),
    }

    support, layouts, policies = [], [], []
    serialized = {}
    for chip, (name, _, _) in CHIPS.items():
        if chip not in run:
            support.append([name, '--', '--', '--'])
            layouts.append([name, '--', '--', '--', '--', '--'])
            continue
        device, acc, cases, agg = run[chip]
        contiguous = measure(cases, 'add', 'contiguous', 'float32')
        transposed = measure(cases, 'add', 'both_transposed', 'float32')
        mixed = measure(cases, 'add', 'one_transposed', 'float32')
        broadcast = measure(cases, 'add', 'row_broadcast', 'float32')
        speedup = f'{agg["geomean_speedup"]:.2f}' if agg['geomean_speedup'] else '--'
        support.append([name, f'{acc["passed"]}/{acc["cases"]}',
                        f'{agg["passed"]}/{agg["planned"]}', speedup])
        layouts.append([name, fmt(contiguous, 'pwd_gbps'), fmt(transposed, 'pwd_gbps'),
                        fmt(mixed, 'pwd_gbps'), fmt(broadcast, 'pwd_gbps'),
                        fmt(mixed, 'speedup', 2)])
        config = device['add_codegen_policy']
        if config['max_tile_size'] is not None and chip != 'h20':
            policies.append([name, str(config['max_tile_size']), str(config['max_grid_size'][0]),
                             str(config['max_num_warps_per_cta']),
                             'yes' if config['prefer_block_pointer'] else 'no',
                             'yes' if config['prefer_1d_tile'] else 'no'])
        serialized[chip] = {'environment': device, 'compiler_distribution': compact_version(device),
                            'accuracy': acc, 'operator_summary': agg,
                            'operator_cases': list(cases.values())}

    op_rows = []
    for op in OPS:
        results = [measure(h100, op, 'contiguous', dtype) for dtype in DTYPES]
        op_rows.append([f'\\texttt{{{op}}}',
                        *(metric for r in results for metric in (fmt(r, 'pwd_gbps'), fmt(r, 'speedup', 2)))])

    comparison = []
    for layout, label in zip(LAYOUTS, ('Contiguous', 'Both transposed', 'One transposed', 'Row broadcast')):
        row = h100[('add', layout, 8192, 'float32')]
        stats = timing_metrics(row)
        jit = row['jiterator']
        jit_bw = {'gbps': jit['gbps']} if jit['status'] == 'passed' else {}
        comparison.append([label, str(row['task_rank']), fmt(stats, 'aten_gbps'),
                           fmt(stats, 'pwd_gbps'), fmt(jit_bw, 'gbps')])
    rank_rows = []
    for name, row in rank.items():
        label = name.replace('_', ' ').replace('rank', 'rank ')
        rank_rows.append([label.capitalize(), str(row['task_rank']),
                          fmt(row, 'effective_gbps'), fmt(row, 'host_submit_us', 1),
                          str(row['generated_source']['lines'])])
    mixed = [rank[f'mixed_rank{i}'] for i in range(2, 7)]
    macros['DemoRankMinBW'] = round(min(r['effective_gbps'] for r in mixed))
    macros['DemoRankMaxBW'] = round(max(r['effective_gbps'] for r in mixed))
    macros['DemoRankFlatBW'] = round(rank['contiguous_rank1']['effective_gbps'])
    macros['DemoRankForcedBW'] = round(rank['contiguous_rank2_forced']['effective_gbps'])
    macros['DemoRankMixedLowSubmit'] = f'{mixed[0]["host_submit_us"]:.1f}'
    macros['DemoRankMixedHighSubmit'] = f'{mixed[-1]["host_submit_us"]:.1f}'
    macros['DemoRankSwapBW'] = round(rank['mixed_swapped_iteration']['effective_gbps'])
    macros['DemoRankColumnBW'] = round(rank['mixed_column_major_output']['effective_gbps'])
    macros['DemoRankLowLines'] = mixed[0]['generated_source']['lines']
    macros['DemoRankHighLines'] = mixed[-1]['generated_source']['lines']
    macros['DemoContigBW'] = fmt(measure(h100, 'add', 'contiguous', 'float32'), 'pwd_gbps')
    macros['DemoBothTBW'] = fmt(measure(h100, 'add', 'both_transposed', 'float32'), 'pwd_gbps')
    macros['DemoMixedBW'] = fmt(measure(h100, 'add', 'one_transposed', 'float32'), 'pwd_gbps')
    macros['DemoBroadcastBW'] = fmt(measure(h100, 'add', 'row_broadcast', 'float32'), 'pwd_gbps')
    macros['DemoBroadcastSpeedup'] = fmt(measure(h100, 'add', 'row_broadcast', 'float32'), 'speedup', 2)
    for size, suffix in ((1024, 'Small'), (8192, 'Large')):
        speedups = [timing_metrics(row)['speedup'] for row in h100.values()
                    if row['size'] == size and row['status'] == 'passed']
        if len(speedups) != 14:
            raise ValueError(f'H100 operator sweep at {size} lacks a successful complete matrix.')
        macros[f'DemoHone{suffix}Geo'] = f'{statistics.geometric_mean(speedups):.2f}'
    if 'p800' in run:
        mixed_stats = measure(run['p800'][2], 'add', 'one_transposed', 'float32')
        macros['DemoKunlunMixedSpeedup'] = fmt(mixed_stats, 'speedup', 2)

    files = {
        'demo_results.tex': ''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n'
                                    for key, value in macros.items()),
        'demo_support.tex': table(['Device', 'Accuracy', 'Timed', 'Geo.'], support, 'lrrr'),
        'demo_xgpu.tex': table(['Device', 'Contig.', 'Both T', 'One T', 'Bcast.', 'vs. ATen'],
                                layouts, 'lrrrrr'),
        'demo_policy.tex': table(['Device', 'Tile', 'Grid', 'Warps', 'Block', 'Flat'],
                                  policies, 'lrrrcc'),
        'demo_ops.tex': table(['Operator', 'FP16 GB/s', 'Speedup', 'FP32 GB/s', 'Speedup'],
                               op_rows, 'lrrrr'),
        'demo_jiterator.tex': table(['Layout', 'Rank', 'ATen', 'PWD', 'Jiterator'],
                                     comparison, 'lrrrr'),
        'demo_rank.tex': table(['Case', 'Rank', 'GB/s', r'Host ($\mu$s)', 'LoC'],
                              rank_rows, 'lrrrr'),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out / name).write_text('% Generated by FlagGems/tools/collect_pointwise_paper.py.\n' + content)
    report = {'static_source': audit, 'devices': serialized, 'rank_environment': rank_env,
              'rank_experiment': rank}
    (out / 'pointwise-paper-data.json').write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Root with upstream-audit.json and per-chip results')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--allow-missing', choices=tuple(CHIPS)[1:], nargs='*', default=(),
                        help='Permit explicit missing device rows in a draft')
    args = parser.parse_args()
    try:
        generate(args.results, args.out, args.allow_missing)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
