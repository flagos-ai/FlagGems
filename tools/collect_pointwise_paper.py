"""Validate accelerator records and generate the paper's JSON and LaTeX inputs."""

import argparse
import ast
import json
import math
from pathlib import Path
import statistics
import sys
from xml.etree import ElementTree


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmark'))
from pointwise_paper import OPERATORS, ADD_LAYOUTS, DTYPES, LOSS, PREDICATES, UNARY, UPSTREAM, case_matrix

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
    op = row['operator']
    itemsize = 4 if row['dtype'] == 'float32' else 2
    input_bytes = itemsize * (1 if op in UNARY else 2)
    expected = row['size'] ** 2 * (input_bytes + (1 if op in PREDICATES else itemsize))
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
    return {'cases': len(cases), 'passed': sum(len(case) == 0 for case in cases),
            'failed': sum(case.find('failure') is not None or case.find('error') is not None
                          for case in cases),
            'skipped': sum(case.find('skipped') is not None for case in cases),
            'test_ids': ids}


def load_chip(root, chip):
    folder = root / chip
    env, rows = read_run(folder / 'operators.jsonl', chip)
    keys = [(r['operator'], r['layout'], r['size'], r['dtype']) for r in rows]
    if (env.get('upstream') != UPSTREAM or tuple(env['operators']) != OPERATORS
            or len(keys) != len(CASES) or set(keys) != CASES
            or env['planned_cases'] != len(CASES)):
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


LABELS = {
    'ascend': 'Ascend', 'kunlunxin': 'Kunlunxin', 'nvidia': 'NVIDIA', 'spacemit': 'SpacemiT',
    'iluvatar': 'Iluvatar', 'mthreads': 'Moore Threads', 'hygon': 'Hygon', 'metax': 'MetaX',
    'enflame': 'Enflame', 'tsingmicro': 'Tsingmicro', 'cambricon': 'Cambricon',
}
NAMES = {op: op for op in OPERATORS} | {LOSS: 'BCE logits'}
LAYOUT_NAMES = ('C/C', 'T/T', 'C/T', 'Row broadcast')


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


def add_plot(values, label, style):
    coords = ' '.join(f'({i},{v})' for i, v in enumerate(values, 1) if v is not None)
    return f'\\addplot[{style}] coordinates {{{coords}}};\n\\addlegendentry{{{label}}}\n'


def plots(out, h100, ranks):
    colors = ['blue!77!black', 'orange!90!black', 'teal!80!black', 'violet!83!black',
              'red!77!black', 'cyan!65!black', 'gray!83!black']
    markers = ['*', 'square*', 'triangle*', 'diamond*', 'pentagon*', 'x', '+']
    opts = 'grid=major,tick label style={font=\\scriptsize},label style={font=\\scriptsize}'
    parts = ['\\begin{tikzpicture}\n']
    for i, dtype in enumerate(DTYPES):
        offset = 'at={(4.1cm,0)},' if i else 'ylabel={Speedup vs ATen},'
        legend = ('legend style={at={(1.02,1.10)},anchor=south,font=\\scriptsize,'
                  'legend columns=4,draw=none,column sep=2pt},') if i == 0 else ''
        parts.append(f'\\begin{{semilogyaxis}}[{offset}{legend}{opts},'
                     'width=4.1cm,height=4.4cm,xmin=.8,xmax=4.2,'
                     'xtick={1,2,3,4},xticklabels={1K,2K,4K,8K},xlabel={Side},'
                     'ytick={0.25,0.5,1,2,4,8,16},yticklabels={0.25,0.5,1,2,4,8,16},'
                     f'ymin=.10,ymax=18,title={dtype.replace("float", "FP")},title style={{font=\\scriptsize}}]\n')
        parts.append('\\addplot[black!55,dashed,forget plot] coordinates {(.8,1) (4.2,1)};\n')
        for name, color, mark in zip(OPERATORS, colors, markers):
            if dtype != 'float32' and name == LOSS:
                if i == 0:
                    parts.append(f'\\addlegendimage{{{color},mark={mark},thick}}\\addlegendentry{{BCE logits}}\n')
                continue
            points = [round(timing_metrics(h100[name, 'contiguous', size, dtype])['speedup'], 3)
                      if h100[name, 'contiguous', size, dtype]['status'] == 'passed' else None
                      for size in SIZES]
            plot = add_plot(points, NAMES[name], f'{color},mark={mark},mark size=1.6pt,thick')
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
            if (evidence / chip / 'operators.jsonl').exists()}
    rank_env, rank = load_rank(evidence)
    h100_env, accuracy, h100, _ = runs['h100']
    if (any(row['status'] != 'passed' for row in h100.values())
            or rank_env['source'] != h100_env['source']):
        raise ValueError('the H100 operator and rank evidence must come from the same verified source')
    if any(run[0]['source'] != h100_env['source'] for run in runs.values()):
        raise ValueError('all primary runs must use the same measured demo revision')
    policies = list(policy_rows(audit, runs))
    callpaths = list(callpath_rows(audit, runs))
    vendor_rows = []
    cross_layout = []
    samples = []
    for chip, (_, label_accuracy, indexed, status) in runs.items():
        label = CHIPS[chip][0]
        row = [label, f"{label_accuracy['passed']}/{label_accuracy['cases']}",
               f"{status['passed']}/{status['planned']}"]
        for op in OPERATORS:
            subset = [indexed[op, 'contiguous', 8192, dtype] for dtype in DTYPES
                      if (op, 'contiguous', 8192, dtype) in indexed]
            verified = all(r['status'] == 'passed' for r in subset)
            row.append(f"{statistics.geometric_mean(timing_metrics(r)['speedup'] for r in subset):.2f}"
                       if verified else '--')
        vendor_rows.append(row)
        data = [indexed['add', layout, 8192, 'float32'] for layout in ADD_LAYOUTS]
        cross_layout.append([label, *(f"{timing_metrics(r)['pwd_gbps']:.0f}" if r['status'] == 'passed'
                                      else '--' for r in data),
                             fmt(timing_metrics(data[2]) if data[2]['status'] == 'passed' else {}, 'speedup', 2)])

    for op in OPERATORS:
        parts = [NAMES[op]]
        for dtype in DTYPES:
            row = h100.get((op, 'contiguous', 8192, dtype))
            parts += ['--', '--', '--'] if row is None else [
                f"{row['baseline_ms'] * 1000:.1f}", f"{row['flaggems_ms'] * 1000:.1f}",
                f"{timing_metrics(row)['speedup']:.2f}"]
        samples.append(parts)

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
        'DemoCommit': h100_env['source']['commit'][:9],
        'DemoDevices': len(runs), 'DemoCases': sum(r[3]['planned'] for r in runs.values()),
        'DemoPassed': sum(r[3]['passed'] for r in runs.values()), 'DemoAccuracy': accuracy['passed'],
        'DemoTorch': h100_env['torch'], 'DemoTriton': h100_env['triton'],
        'IscloseFpHalf': samples[3][3], 'IscloseFpFull': samples[3][6],
        'IsinfFpHalf': samples[4][3], 'IsinfFpFull': samples[4][6],
        'SoftplusFpHalf': samples[5][3], 'SoftplusFpFull': samples[5][6],
        'BceFpFull': samples[6][6],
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
    out.mkdir(parents=True, exist_ok=True)
    (out / 'macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in metrics.items()))
    policy = table(['Backend', 'Max tile', 'Grid limit', 'Warps', r'\shortstack{Block\\ptr}',
                    r'\shortstack{1-D\\tile}'], policies, 'lrrrcc')
    (out / 'tab_pwd_policy.tex').write_text(r'\setlength{\tabcolsep}{4pt}' + '\n' + policy)
    (out / 'tab_callpath.tex').write_text(table(
        ['Backend', 'Source path', 'Lines', r'Demo \texttt{add}'], callpaths, 'llrl'))
    (out / 'tab_vendors.tex').write_text(table(
        ['Device', 'Tests', 'Timed', *NAMES.values()], vendor_rows, 'lrrrrrrrrr'))
    (out / 'tab_ops_selected.tex').write_text(r'\setlength{\tabcolsep}{3pt}' + '\n' + table(
        ['Operator', r'\shortstack{FP16\\ATen}', r'\shortstack{FP16\\PWD}', r'$\times$',
         r'\shortstack{FP32\\ATen}', r'\shortstack{FP32\\PWD}', r'$\times$'], samples, 'lrrrrrr'))
    (out / 'tab_layout.tex').write_text(table(
        ['Side', 'View', 'Rank', 'GB/s', r'ATen $\times$'], layouts, 'llrrr'))
    (out / 'tab_xgpu.tex').write_text(r'\setlength{\tabcolsep}{3pt}' + '\n' + table(
        ['Device', 'C/C', 'T/T', 'C/T', 'Bcast', r'C/T $\times$'], cross_layout, 'lrrrrr'))
    plots(out, h100, rank)
    summary = {'metrics': metrics, 'policies': policies, 'callpaths': callpaths, 'vendors': vendor_rows,
               'h100': samples, 'layout': layouts, 'cross_layout': cross_layout}
    (out / 'selected-operator-data.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    generate(args.evidence, args.out)
