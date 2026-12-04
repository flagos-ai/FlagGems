"""Validate accelerator records and generate the paper's JSON and LaTeX inputs."""

import argparse
import ast
from itertools import cycle
import json
import math
from pathlib import Path
import re
import statistics
import sys
from xml.etree import ElementTree


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmark'))
from pointwise_paper import (
    ADD_LAYOUTS, DTYPES, LOSS, OPERATORS, UPSTREAM, Case, case_matrix, expected_logical_bytes,
)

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
SPEEDUP_SIDE = SIZES[-1]
CASES = {(c.operator, c.layout, c.size, c.dtype)
         for c in case_matrix(SIZES, OPERATORS, DTYPES)}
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
    case = Case(row['operator'], row['layout'], row['size'], row['dtype'])
    expected = expected_logical_bytes(case)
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
    if len(ids) != 17 or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: expected 17 distinct accuracy tests')
    failed = sum(case.find('failure') is not None or case.find('error') is not None
                 for case in cases)
    skipped = sum(case.find('skipped') is not None for case in cases)
    if failed or skipped:
        raise ValueError(f'{path}: {failed} failing and {skipped} skipped accuracy tests')
    return {'cases': len(cases), 'passed': len(cases),
            'test_ids': ids}


def operator_paths(folder):
    full_run = folder / 'operators.jsonl'
    return [full_run] if full_run.is_file() else sorted(folder.glob('operators-*.jsonl'))


def load_chip(root, chip):
    folder = root / chip
    common = None
    indexed = {}
    inputs = []
    for path in operator_paths(folder):
        env, rows = read_run(path, chip)
        sizes, dtypes = env.get('sizes'), env.get('dtypes')
        if (not isinstance(sizes, list) or not sizes or len(sizes) != len(set(sizes))
                or not set(sizes) <= set(SIZES) or not isinstance(dtypes, list)
                or not dtypes or len(dtypes) != len(set(dtypes)) or not set(dtypes) <= set(DTYPES)):
            raise ValueError(f'{path}: invalid declared sizes or precisions')
        declared = {key for key in CASES if key[2] in sizes and key[3] in dtypes}
        keys = [(r['operator'], r['layout'], r['size'], r['dtype']) for r in rows]
        if (env.get('upstream') != UPSTREAM or tuple(env['operators']) != OPERATORS
                or len(keys) != len(declared) or set(keys) != declared
                or env['planned_cases'] != len(declared)):
            raise ValueError(f'{path}: incomplete or duplicate declared operator cases')
        overlap = indexed.keys() & declared
        if overlap:
            raise ValueError(f'{path}: operator cases overlap an earlier input: {sorted(overlap)}')
        normalized = {key: value for key, value in env.items()
                      if key not in {'sizes', 'dtypes', 'planned_cases'}}
        if common is None:
            common = normalized
        elif normalized != common:
            differences = sorted(key for key in normalized.keys() | common.keys()
                                 if normalized.get(key) != common.get(key))
            raise ValueError(f'{path}: operator input environment differs in {differences}')
        failed = [key for key, row in zip(keys, rows)
                  if row['status'] != 'passed' or row.get('jiterator', {}).get('status') == 'failed']
        if failed:
            raise ValueError(f'{path}: operator cases did not pass: {failed}')
        for row in rows:
            timing_metrics(row)
        indexed.update(zip(keys, rows))
        inputs.append({'path': path.name, 'sizes': sizes, 'dtypes': dtypes, 'cases': len(rows)})
    if indexed.keys() != CASES:
        raise ValueError(f'{folder}: incomplete operator matrix: have {len(indexed)}/{len(CASES)} cases')
    return common, accuracy_evidence(folder / 'accuracy.xml'), indexed, inputs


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


def measured_revisions(evidence, runs):
    revisions = {chip: env['source']['commit'] for chip, (env, _, _, _) in runs.items()}
    if any(not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit)
           for commit in revisions.values()):
        raise ValueError('operator runs must record full Git commit hashes')
    manifest = evidence / 'source_revisions.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != revisions:
            raise ValueError(f'{manifest}: expected the exact measured device-to-commit map')
    elif len(set(revisions.values())) != 1:
        raise ValueError('mixed measured demo revisions require an explicit source_revisions.json')
    return revisions


def table(header, rows, columns):
    return ('\\begin{tabular}{@{}' + columns + '@{}}\n\\toprule\n' +
            ' & '.join(header) + r' \\' + '\n\\midrule\n' +
            ''.join(' & '.join(row) + r' \\' + '\n' for row in rows) +
            '\\bottomrule\n\\end{tabular}\n')


LABELS = {
    'ascend': 'Ascend', 'kunlunxin': 'Kunlunxin', 'nvidia': 'NVIDIA', 'spacemit': 'SpacemiT',
    'iluvatar': 'Iluvatar', 'mthreads': 'Moore Threads', 'hygon': 'Hygon', 'metax': 'MetaX',
    'enflame': 'Enflame', 'tsingmicro': 'Tsingmicro', 'cambricon': 'Cambricon',
}
NAMES = {op: op for op in OPERATORS} | {LOSS: 'BCE logits'}
LAYOUT_NAMES = ('C/C', 'T/T', 'C/T', 'Row broadcast')
SAMPLE_MACROS = {
    'isclose': 'Isclose', 'isinf': 'Isinf', 'softplus': 'Softplus', LOSS: 'Bce',
    'masked_fill': 'MaskedFill', 'ldexp': 'Ldexp', 'isfinite': 'Isfinite',
}


def fmt(values, key, places=0):
    return f'{values[key]:.{places}f}' if key in values else '--'


def policy_rows(audit, runs):
    actual = {run[0]['vendor']: run[0]['add_codegen_policy'] for run in runs.values()}
    source = audit['policy_source']
    for backend, label in LABELS.items():
        bounds = source['bounds'][backend]
        node = ast.parse(source['declared_policy'][f'vendors.{backend.upper()}'], mode='eval').body
        call = node.body if isinstance(node, ast.IfExp) else node
        value = next(kw.value for kw in call.keywords if kw.arg == 'prefer_1d_tile')
        flat = isinstance(value, ast.Constant) and ast.literal_eval(value)
        tile, warps = bounds['tile'], bounds['warps']
        block = bounds['block_pointer_declared'] and not flat
        grid = ast.literal_eval(bounds['grid'])[0] if bounds['grid'].startswith('(') else '$C$'
        if backend in actual:
            row = actual[backend]
            tile, grid, warps = row['max_tile_size'], row['max_grid_size'][0], row['max_num_warps_per_cta']
            block, flat = row['prefer_block_pointer'], row['prefer_1d_tile']
        grid = {65536: '$2^{16}$', 2147483647: '$2^{31}-1$'}.get(grid, str(grid))
        yield [label, str(tile), grid, str(warps), 'yes' if block else 'no', 'yes' if flat else 'no']


def callpath_rows(audit, runs):
    modules = {}
    for record in audit['backend_generator_files']:
        vendor = Path(record['path']).parts[4].lstrip('_')
        kind = 'fork' if 'FunctionSchema' in record['classes'] else 'extension'
        modules.setdefault(vendor, (kind, []))[1].append(record['lines'])
    measured = {env['vendor']: env['add_generator'].split('.')[-3].lstrip('_')
                if '.backend.' in env['add_generator'] else 'shared'
                for env, _, _, _ in runs.values()}
    for vendor, label in LABELS.items():
        kind, sizes = modules.get(vendor, ('shared', []))
        extent = '--' if not sizes else str(min(sizes)) if min(sizes) == max(sizes) else f'{min(sizes)}--{max(sizes)}'
        implementation = measured.get(vendor, '--')
        yield [label, kind, extent, implementation]


def operator_speedup_rows(runs):
    for op in OPERATORS:
        for dtype in DTYPES:
            key = (op, 'contiguous', SPEEDUP_SIDE, dtype)
            if key in CASES:
                yield {'operator': op, 'label': NAMES[op], 'dtype': dtype,
                       'speedups': [timing_metrics(indexed[key])['speedup']
                                    for _, _, indexed, _ in runs.values()]}


def latex_operator(label):
    return label.replace('_', r'\_')


def speedup_cell(value):
    rounded = f'{value:.2f}'
    return f'\\textbf{{{rounded}}}' if float(rounded) > 1.0 else rounded


def paired_speedup_rows(speedups_by_op, platform_count):
    for op, by_dtype in speedups_by_op.items():
        row = [latex_operator(NAMES[op])]
        for column in range(platform_count):
            values = [speedup_cell(by_dtype[dtype][column]) if dtype in by_dtype else '--'
                      for dtype in DTYPES]
            row.append(r'\,/\,'.join(values))
        yield row


def add_plot(values, label, style):
    coords = ' '.join(f'({i},{v})' for i, v in enumerate(values, 1) if v is not None)
    return f'\\addplot[{style}] coordinates {{{coords}}};\n\\addlegendentry{{{label}}}\n'


def plots(out, h100, ranks):
    colors = ['blue!77!black', 'orange!90!black', 'teal!80!black', 'violet!83!black',
              'red!77!black', 'cyan!65!black', 'gray!83!black', 'brown!85!black',
              'magenta!75!black', 'green!60!black', 'black']
    markers = ['*', 'square*', 'triangle*', 'diamond*', 'pentagon*', 'x', '+',
               'o', 'asterisk', 'star', 'square']
    h100_speedups = {(op, dtype, size): timing_metrics(row)['speedup']
                     for (op, layout, size, dtype), row in h100.items()
                     if layout == 'contiguous'}
    ymin = min(.10, .8 * min(h100_speedups.values()))
    ymax = max(18, 1.1 * max(h100_speedups.values()))
    yticks = [2.0 ** exp for exp in range(math.ceil(math.log2(ymin)), math.ceil(math.log2(ymax)))
              if .25 <= 2.0 ** exp < ymax]
    ticks = ','.join(f'{value:g}' for value in yticks)
    opts = 'grid=major,tick label style={font=\\scriptsize},label style={font=\\scriptsize}'
    parts = ['\\begin{tikzpicture}\n']
    for i, dtype in enumerate(DTYPES):
        offset = 'at={(4.1cm,0)},' if i else 'ylabel={Speedup vs ATen},'
        legend = ('legend style={at={(1.02,1.10)},anchor=south,font=\\scriptsize,'
                  'legend columns=4,draw=none,column sep=2pt},') if i == 0 else ''
        parts.append(f'\\begin{{semilogyaxis}}[{offset}{legend}{opts},'
                     'width=4.1cm,height=4.4cm,xmin=.8,xmax=4.2,'
                     'xtick={1,2,3,4},xticklabels={1K,2K,4K,8K},xlabel={Side},'
                     f'ytick={{{ticks}}},yticklabels={{{ticks}}},'
                     f'ymin={ymin:g},ymax={ymax:g},title={dtype.replace("float", "FP")},'
                     'title style={font=\\scriptsize}]\n')
        parts.append('\\addplot[black!55,dashed,forget plot] coordinates {(.8,1) (4.2,1)};\n')
        for name, color, mark in zip(OPERATORS, cycle(colors), cycle(markers)):
            label = latex_operator(NAMES[name])
            if (name, dtype, SPEEDUP_SIDE) not in h100_speedups:
                if i == 0:
                    parts.append(f'\\addlegendimage{{{color},mark={mark},thick}}\\addlegendentry{{{label}}}\n')
                continue
            points = [f'{h100_speedups[name, dtype, size]:.6g}' for size in SIZES]
            plot = add_plot(points, label, f'{color},mark={mark},mark size=1.6pt,thick')
            parts.append(plot if i == 0 else plot.split('\\addlegendentry')[0])
        parts.append('\\end{semilogyaxis}\n')
    parts.append('\\end{tikzpicture}\n')
    (out / 'fig_ops.tex').write_text(''.join(parts))

    parts = ['\\begin{tikzpicture}\n',
             f'\\begin{{axis}}[{opts},width=8.2cm,height=4.3cm,ybar,bar width=5pt,ymin=0,'
             'ylabel={Effective GB/s},xtick={1,2,3,4},xticklabels={C/C,T/T,C/T,Bcast},'
             'legend style={at={(.5,1.03)},anchor=south,legend columns=3,font=\\scriptsize,draw=none}]\n']
    row = [h100['add', layout, 8192, 'float32'] for layout in ADD_LAYOUTS]
    for key, label, shade in [('pwd_gbps', 'PointwiseDynamic', '20'), ('aten_gbps', 'ATen', '45'),
                              ('jiterator', 'Jiterator', '70')]:
        values = [round(r['jiterator']['gbps'] if key == 'jiterator' else timing_metrics(r)[key]) for r in row]
        parts.append(add_plot(values, label, f'fill=black!{shade}'))
    parts.append('\\end{axis}\n\\end{tikzpicture}\n')
    (out / 'fig_jiterator.tex').write_text(''.join(parts))

    mixed = [ranks[f'mixed_rank{n}'] for n in range(2, 7)]
    parts = ['\\begin{tikzpicture}\n']
    for i, (key, title) in enumerate([('effective_gbps', 'Effective GB/s'), ('host_submit_us', 'Host submit ($\\mu$s)')]):
        offset = 'at={(4.15cm,0)},' if i else ''
        parts.append(f'\\begin{{axis}}[{opts},{offset}width=4.15cm,height=3.5cm,'
                     f'xlabel={{Task rank}},ylabel={{{title}}},xmin=1.7,xmax=6.3,xtick={{2,3,4,5,6}}]\n')
        coords = ' '.join(f'({n},{row[key]:.1f})' for n, row in enumerate(mixed, 2))
        parts.append(f'\\addplot[blue!70!black,mark=*,mark size=1.8pt,thick] coordinates {{{coords}}};\n')
        parts.append('\\end{axis}\n')
    parts.append('\\end{tikzpicture}\n')
    (out / 'fig_rank.tex').write_text(''.join(parts))


def generate(evidence, out):
    audit = json.loads((evidence / 'master-audit.json').read_text())
    if audit['revision'] != UPSTREAM:
        raise ValueError('source audit must match the pinned master revision')
    runs = {chip: load_chip(evidence, chip) for chip in CHIPS
            if operator_paths(evidence / chip)}
    rank_env, rank = load_rank(evidence)
    h100_env, accuracy, h100, _ = runs['h100']
    if rank_env['source'] != h100_env['source']:
        raise ValueError('the H100 operator and rank evidence must come from the same verified source')
    revisions = measured_revisions(evidence, runs)
    for chip, (_, tests, _, _) in runs.items():
        if tests['test_ids'] != accuracy['test_ids']:
            raise ValueError(f'{chip}: expected the H100 accuracy test suite')
    policies = list(policy_rows(audit, runs))
    callpaths = list(callpath_rows(audit, runs))
    platforms = [CHIPS[chip][0] for chip in runs]
    platform_speedups = list(operator_speedup_rows(runs))
    speedups_by_op = {op: {row['dtype']: row['speedups'] for row in platform_speedups
                           if row['operator'] == op}
                      for op in OPERATORS}
    vendor_rows = [
        [platform, *(f'{statistics.geometric_mean(values[i] for values in speedups_by_op[op].values()):.2f}'
                     for op in OPERATORS)]
        for i, platform in enumerate(platforms)
    ]
    cross_layout = []
    for label, (_, _, indexed, _) in zip(platforms, runs.values()):
        data = [indexed['add', layout, 8192, 'float32'] for layout in ADD_LAYOUTS]
        cross_layout.append([label, *(fmt(timing_metrics(r), 'pwd_gbps') for r in data),
                             fmt(timing_metrics(data[2]), 'speedup', 2)])

    samples = {}
    for op in OPERATORS:
        parts = [NAMES[op]]
        for dtype in DTYPES:
            row = h100.get((op, 'contiguous', SPEEDUP_SIDE, dtype))
            parts += ['--', '--', '--'] if row is None else [
                f"{row['baseline_ms'] * 1000:.1f}", f"{row['flaggems_ms'] * 1000:.1f}",
                f"{timing_metrics(row)['speedup']:.2f}"]
        samples[op] = parts

    layouts = []
    for size in (1024, 8192):
        for layout, label in zip(ADD_LAYOUTS, LAYOUT_NAMES):
            row = h100['add', layout, size, 'float16']
            stats = timing_metrics(row)
            layouts.append([str(size), label, str(row['task_rank']), fmt(stats, 'pwd_gbps'), fmt(stats, 'speedup', 2)])
    jit = h100['add', 'one_transposed', 8192, 'float32']
    fp16_add = h100['add', 'one_transposed', 8192, 'float16']
    mixed = [rank[f'mixed_rank{n}'] for n in range(2, 7)]
    bounds = audit['policy_source']['bounds']
    tiles = [r['tile'] for r in bounds.values()]
    warps = [r['warps'] for r in bounds.values()]
    fp16_bcast = h100['add', 'row_broadcast', 8192, 'float16']
    metrics = {
        'PwdCommit': UPSTREAM[:9], 'PwdLoC': audit['generator']['lines'],
        'PwdSites': audit['definition_count'], 'PwdFiles': audit['files_with_definitions'],
        'PwdNumBackends': len(bounds), 'PwdTileMin': min(tiles), 'PwdTileMax': max(tiles),
        'PwdTileRatio': max(tiles) // min(tiles), 'PwdWarpMin': min(warps), 'PwdWarpMax': max(warps),
        'PwdNumEmitters': len(audit['generator']['body_emitters']),
        'PwdNumFields': len(audit['policy_source']['fields']),
        'PwdNumPromotionKinds': len(audit['promotion_counts']),
        'PwdTopPromotion': max(audit['promotion_counts'], key=audit['promotion_counts'].get),
        'CpNumShared': sum(r[1] == 'shared' for r in callpaths),
        'CpNumFork': sum(r[1] == 'fork' for r in callpaths),
        'CpNumSubclass': sum(r[1] == 'extension' for r in callpaths),
        'DemoCommit': revisions['h100'][:9],
        'DemoDevices': len(runs), 'DemoOperators': len(OPERATORS),
        'DemoCases': len(CASES) * len(runs),
        'DemoPassed': len(CASES) * len(runs), 'DemoAccuracy': accuracy['passed'],
        'DemoTorch': h100_env['torch'], 'DemoTriton': h100_env['triton'],
        'MixedHalfBW': fmt(timing_metrics(fp16_add), 'pwd_gbps'),
        'MixedHalfSpeed': fmt(timing_metrics(fp16_add), 'speedup', 2),
        'BcastHalfBW': fmt(timing_metrics(fp16_bcast), 'pwd_gbps'),
        'BcastHalfSpeed': fmt(timing_metrics(fp16_bcast), 'speedup', 2),
        'JitMixedPwd': fmt(timing_metrics(jit), 'pwd_gbps'),
        'JitMixedJit': f"{jit['jiterator']['gbps']:.0f}",
        'RkcLineStep': mixed[1]['generated_source']['lines'] - mixed[0]['generated_source']['lines'],
        'RkcMinBW': round(min(r['effective_gbps'] for r in mixed)),
        'RkcMaxBW': round(max(r['effective_gbps'] for r in mixed)),
        'RkcSteadyMin': f"{mixed[0]['host_submit_us']:.1f}",
        'RkcSteadyMax': f"{mixed[-1]['host_submit_us']:.1f}",
        'RkcFlatBW': round(rank['contiguous_rank1']['effective_gbps']),
        'RkcForcedBW': round(rank['contiguous_rank2_forced']['effective_gbps']),
        'ReorderSwap': round(rank['mixed_swapped_iteration']['effective_gbps']),
        'ReorderColumn': round(rank['mixed_column_major_output']['effective_gbps']),
    }
    if '810e' in revisions:
        metrics['DemoTHeadCommit'] = revisions['810e'][:9]
    if 'p800' in revisions:
        metrics['DemoKunlunxinCommit'] = revisions['p800'][:9]
    for op, macro in SAMPLE_MACROS.items():
        if op not in samples:
            continue
        for suffix, speedup in zip(('FpHalf', 'FpFull'), samples[op][3::3]):
            if speedup != '--':
                metrics[macro + suffix] = speedup
    out.mkdir(parents=True, exist_ok=True)
    (out / 'macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in metrics.items()))
    policy = table(['Backend', 'Max tile', 'Grid limit', 'Warps', r'\shortstack{Block\\ptr}',
                    r'\shortstack{1-D\\tile}'], policies, 'lrrrcc')
    (out / 'tab_pwd_policy.tex').write_text(r'\setlength{\tabcolsep}{4pt}' + '\n' + policy)
    (out / 'tab_callpath.tex').write_text(table(
        ['Backend', 'Source path', 'Lines', r'Demo \texttt{add}'], callpaths, 'llrl'))
    (out / 'tab_vendors.tex').write_text(r'\setlength{\tabcolsep}{3pt}' + '\n' + table(
        ['Device', *(latex_operator(NAMES[op]) for op in OPERATORS)],
        vendor_rows, 'l' + 'r' * len(OPERATORS)))
    (out / 'tab_platform_operator_speedups.tex').write_text(r'\setlength{\tabcolsep}{4pt}' + '\n' + table(
        ['Operator', *(platform.split()[-1] for platform in platforms)],
        paired_speedup_rows(speedups_by_op, len(platforms)), 'l' + 'r' * len(platforms)))
    sample_rows = ([latex_operator(row[0]), *row[1:]] for row in samples.values())
    (out / 'tab_ops_selected.tex').write_text(r'\setlength{\tabcolsep}{3pt}' + '\n' + table(
        ['Operator', r'\shortstack{FP16\\ATen}', r'\shortstack{FP16\\PWD}', r'$\times$',
         r'\shortstack{FP32\\ATen}', r'\shortstack{FP32\\PWD}', r'$\times$'], sample_rows, 'lrrrrrr'))
    (out / 'tab_layout.tex').write_text(table(
        ['Side', 'View', 'Rank', 'GB/s', r'ATen $\times$'], layouts, 'llrrr'))
    (out / 'tab_xgpu.tex').write_text(r'\setlength{\tabcolsep}{3pt}' + '\n' + table(
        ['Device', 'C/C', 'T/T', 'C/T', 'Bcast', r'C/T $\times$'], cross_layout, 'lrrrrr'))
    plots(out, h100, rank)
    summary = {
        'metrics': metrics, 'policies': policies, 'callpaths': callpaths, 'vendors': vendor_rows,
        'h100': list(samples.values()), 'layout': layouts, 'cross_layout': cross_layout,
        'platforms': platforms, 'operators': [{'name': op, 'label': NAMES[op]} for op in OPERATORS],
        'speedup_input_side': SPEEDUP_SIDE, 'platform_operator_speedups': platform_speedups,
        'source_revisions': revisions,
        'operator_inputs': {chip: inputs for chip, (_, _, _, inputs) in runs.items()},
    }
    (out / 'selected-operator-data.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    generate(args.evidence, args.out)
