"""Inventory PointwiseDynamic definitions and policy declarations without importing FlagGems."""

import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


PACKAGE = Path('src/flag_gems')
OPERATOR_DIRS = ('ops', 'fused', 'experimental_ops')
GENERATOR = PACKAGE / 'utils/pointwise_dynamic.py'
POLICIES = PACKAGE / 'utils/codegen_config_utils.py'
BACKENDS = PACKAGE / 'runtime/backend'


def git(repo, *args, **kwargs):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, **kwargs)


def load_sources(repo, ref):
    scopes = [PACKAGE / directory for directory in OPERATOR_DIRS]
    scopes += [GENERATOR, POLICIES, BACKENDS]
    if ref:
        commit = git(repo, 'rev-parse', '--verify', f'{ref}^{{commit}}', check=True)
        revision = commit.stdout.decode().strip()
        paths = git(repo, 'ls-tree', '-z', '--name-only', revision, '--',
                    *(scope.as_posix() for scope in scopes), check=True)
        tracked_scopes = paths.stdout.decode().strip('\0').split('\0')
        if GENERATOR.as_posix() not in tracked_scopes:
            raise ValueError(f'{GENERATOR} is missing from {revision}')
        archive = git(repo, 'archive', '--format=tar', revision, '--',
                      *tracked_scopes, check=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode='r:') as tar:
            sources = {}
            for member in tar:
                if member.isfile() and member.name.endswith('.py') and (
                    not member.name.startswith(f'{BACKENDS}/')
                    or member.name.endswith('/pointwise_dynamic.py')
                ):
                    with tar.extractfile(member) as source:
                        sources[Path(member.name)] = source.read()
        return revision, sources

    files = [path for scope in scopes[:3] for path in (repo / scope).rglob('*.py')]
    files += [repo / path for path in (GENERATOR, POLICIES) if (repo / path).is_file()]
    files.extend((repo / BACKENDS).rglob('pointwise_dynamic.py'))
    return None, {path.relative_to(repo): path.read_bytes() for path in files}


def definition_sites(source, filename):
    module = ast.parse(source, filename)
    aliases = {'pointwise_dynamic'}
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith('flag_gems.'):
                aliases.update(name.asname for name in node.names
                               if name.name == 'pointwise_dynamic' and name.asname)

    for node in ast.walk(module):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = target.id if isinstance(target, ast.Name) else getattr(target, 'attr', '')
            if name not in aliases:
                continue
            arguments = decorator.keywords if isinstance(decorator, ast.Call) else ()
            promotion = next((ast.unparse(kw.value) for kw in arguments
                              if kw.arg == 'promotion_methods'), None)
            yield {'line': decorator.lineno, 'function': node.name, 'promotion': promotion}


def policy_declarations(source):
    module = ast.parse(source, POLICIES.as_posix())
    fields = []
    tables = {}
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == 'CodeGenConfig':
            fields = [item.target.id for item in node.body
                      if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {'CODEGEN_COFIGS', 'HEURISTICS_CONFIG'}:
                tables[target.id] = {ast.unparse(key): ast.unparse(value)
                                     for key, value in zip(node.value.keys, node.value.values)}
    policies = tables.get('CODEGEN_COFIGS', {})
    bounds = {}
    for backend, declaration in policies.items():
        record = ast.parse(declaration, mode='eval').body
        call = record.body if isinstance(record, ast.IfExp) else record
        tile, grid, warps, block_pointer = call.args[:4]
        bounds[backend.removeprefix('vendors.').lower()] = {
            'tile': (ast.literal_eval(tile.left) * ast.literal_eval(tile.right)
                     if isinstance(tile, ast.BinOp) and isinstance(tile.op, ast.Mult)
                     else ast.literal_eval(tile)),
            'grid': ast.unparse(grid),
            'warps': ast.literal_eval(warps),
            'block_pointer_declared': ast.literal_eval(block_pointer),
        }
    return {'fields': fields, 'declared_policy': policies, 'bounds': bounds,
            'warp_heuristic': tables.get('HEURISTICS_CONFIG', {})}


def audit(repo, ref):
    revision, sources = load_sources(repo, ref)
    if GENERATOR not in sources:
        raise ValueError(f'{GENERATOR} is missing from {repo}')
    generator = sources.pop(GENERATOR)
    policies = sources.pop(POLICIES, None)
    overrides = []
    for path in sorted(list(sources)):
        if path.is_relative_to(BACKENDS):
            data = sources.pop(path)
            tree = ast.parse(data, path.as_posix())
            classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
            overrides.append({'path': path.as_posix(), 'lines': len(data.splitlines()),
                              'classes': classes})
    rows = []
    for path, source in sorted(sources.items()):
        name = path.as_posix()
        directory = path.relative_to(PACKAGE).parts[0]
        sites = sorted(definition_sites(source, name), key=lambda site: site['line'])
        rows.extend({'path': name, **site, 'directory': directory} for site in sites)
    site_counts = Counter(row['directory'] for row in rows)
    promotions = Counter()
    for row in rows:
        if row['promotion'] is not None:
            tree = ast.parse(row['promotion'], mode='eval')
            promotions.update(node.value for node in ast.walk(tree)
                              if isinstance(node, ast.Constant)
                              and isinstance(node.value, str))
    emitters = [node.name for node in ast.walk(ast.parse(generator))
                if isinstance(node, ast.FunctionDef) and node.name.startswith('gen_body_')]
    return {
        'revision': revision,
        'operator_dirs': OPERATOR_DIRS,
        'operator_python_files_scanned': len(sources),
        'definition_count': len(rows),
        'files_with_definitions': len({row['path'] for row in rows}),
        'definition_count_by_directory': {name: site_counts[name] for name in OPERATOR_DIRS},
        'generator': {'path': GENERATOR.as_posix(), 'lines': len(generator.splitlines()),
                      'body_emitters': sorted(emitters),
                      'sha256': hashlib.sha256(generator).hexdigest()},
        'policy_source': policy_declarations(policies) if policies is not None else None,
        'promotion_counts': dict(promotions),
        'backend_generator_files': overrides,
        'definitions': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd(), help='FlagGems repository root')
    parser.add_argument('--ref', help='Audit this immutable Git revision instead of the working files')
    args = parser.parse_args()
    try:
        result = audit(args.repo, args.ref)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.decode(errors='replace').strip())
    except (SyntaxError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
