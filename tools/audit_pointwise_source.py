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


def git(repo, *args, **kwargs):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, **kwargs)


def load_sources(repo, ref):
    scopes = [PACKAGE / directory for directory in OPERATOR_DIRS]
    scopes += [GENERATOR, POLICIES]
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
                if member.isfile() and member.name.endswith('.py'):
                    with tar.extractfile(member) as source:
                        sources[Path(member.name)] = source.read()
        return revision, sources

    files = [path for scope in scopes for path in (repo / scope).rglob('*.py')]
    files += [repo / path for path in (GENERATOR, POLICIES) if (repo / path).is_file()]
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
    return {'fields': fields, 'declared_policy': tables.get('CODEGEN_COFIGS', {}),
            'warp_heuristic': tables.get('HEURISTICS_CONFIG', {})}


def audit(repo, ref):
    revision, sources = load_sources(repo, ref)
    if GENERATOR not in sources:
        raise ValueError(f'{GENERATOR} is missing from {repo}')
    generator = sources.pop(GENERATOR)
    policies = sources.pop(POLICIES, None)
    rows = []
    for path, source in sorted(sources.items()):
        name = path.as_posix()
        directory = path.relative_to(PACKAGE).parts[0]
        sites = sorted(definition_sites(source, name), key=lambda site: site['line'])
        rows.extend({'path': name, **site, 'directory': directory} for site in sites)
    site_counts = Counter(row['directory'] for row in rows)
    return {
        'revision': revision,
        'operator_dirs': OPERATOR_DIRS,
        'operator_python_files_scanned': len(sources),
        'definition_count': len(rows),
        'files_with_definitions': len({row['path'] for row in rows}),
        'definition_count_by_directory': {name: site_counts[name] for name in OPERATOR_DIRS},
        'generator': {'path': GENERATOR.as_posix(), 'lines': len(generator.splitlines()),
                      'sha256': hashlib.sha256(generator).hexdigest()},
        'policy_source': policy_declarations(policies) if policies is not None else None,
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
