# CI Rule Checks

Lightweight, incremental rule checks for FlagGems PRs. These checks validate operator definitions, test coverage, and coding conventions without requiring GPU resources.

## Architecture

```
rule-check.yaml (GitHub Actions workflow)
└── derive-changed-operators (git diff → operator IDs)
    ├── pre-commit / code style     [blocking]  changed files on PR, all files on push
    ├── check-operators-yaml       [blocking]  schema + duplicate ID
    ├── check-init-exports         [blocking]  __all__ + registry
    ├── check-exported-symbols     [blocking]  operator yaml IDs and __all__ exports
    ├── check-backend-imports      [blocking]  vendor backends' imports against shared code
    ├── check-direct-ops-imports   [blocking]  tests/benchmarks dispatch via flag_gems.<name>
    ├── check-kernelgen-tests      [blocking]  use_gems() prohibition
    ├── check-operator-markers     [blocking]  test file + marker
    ├── check-aten-operators       [blocking]  aten name format
    ├── check-no-torch-fallback    [blocking]  no torch compute calls on added lines
    ├── check-operator-paths       [blocking]  backend operator files under ops/ or deprecated/
    ├── check-api-logs             [blocking]  logger.debug convention
    └── check-benchmark-coverage   [warning]   benchmark file existence
```

## How It Works

1. `derive_changed_operators.py` diffs `base..head` and maps changed files to operator IDs using `conf/operators.yaml` and `conf/deprecated_operators.yaml`
2. Each check script receives the list of affected operators via `--operators '[...]'`
3. Blocking checks exit 1 on failure; warning checks always exit 0 but emit `::warning` annotations

## Running Locally

PR test routing also uses changed paths directly: generic `ops/`, shared
`runtime/` (excluding vendor directories), and `utils/` changes request
`triton-test` even when no test file changed. Shared code and package/ops
`__init__.py` changes run a fixed smoke set covering registration, cached kernel
binding, pointwise generation, shape helpers, and tensor wrappers.

For changed operator implementations, `tools/test-op.sh` derives markers and
loads `pytest_required_tests.py`. Every derived operator must have at least one
selected accuracy test after pytest filtering; another operator's tests cannot
satisfy that requirement. Skipped tests remain visible as skips, rather than
being treated as missing tests. Unresolved generic markers and derivation errors
fail instead of silently selecting no tests.

CPU-only regression checks run in `rule-check-required`:

```bash
python -m pytest tools/ci_checks/tests/test_pr_test_selection.py -q
```

```bash
# Check a specific operator
python tools/ci_checks/check_operators_yaml.py --operators '["my_new_op"]'
python tools/ci_checks/check_operator_markers.py --operators '["my_new_op"]'
python tools/ci_checks/check_aten_operators.py --operators '["my_new_op"]'
python tools/ci_checks/check_kernelgen_tests.py --operators '["my_new_op"]'
python tools/ci_checks/check_api_logs.py --operators '["my_new_op"]'
python tools/ci_checks/check_no_torch_fallback.py --base origin/master src/flag_gems/ops/my_new_op.py
python tools/ci_checks/check_performance_reference.py --operators '["my_new_op"]'

# Check all (for __init__.py)
python tools/ci_checks/check_init_exports.py

# Audit all active operator IDs and exported symbols
python tools/ci_checks/check_exported_symbols.py

# Check entries in both operator inventories
python tools/ci_checks/check_operators_yaml.py --all
```

## Pre-commit Integration

The no-Torch-compute check rejects calls to all `torch._refs` APIs and their
submodules in operator code, including calls through imports or aliases.
Neither `# allow-torch-compute` nor per-file exemptions allow these calls.
The PR check applies to added lines.

Two checks run as local pre-commit hooks:

- **check-init-exports**: triggers when `src/flag_gems/__init__.py` is modified
- **check-operators-yaml**: triggers when `conf/operators.yaml` or `conf/deprecated_operators.yaml` is modified

These run automatically on `git commit`. To install:

```bash
pre-commit install
```

## Check Details

### check_operators_yaml.py (blocking)

- Required fields: `id`, `description`, `for`, `labels`, `kind`, `stages`
- No duplicate `id` entries within or across the two inventories
- Entries sorted by `id.casefold()` in each inventory

### check_init_exports.py (blocking)

- `__all__` must be sorted alphabetically
- `_FULL_CONFIG` must not have duplicate keys (known exceptions in allowlist)

### check_exported_symbols.py (blocking)

- Operator package `__all__` entries must be declared as IDs in an operator inventory, including `conf/unrecognized_operators.yaml`.
- Each ID in `conf/operators.yaml` must match a literal `__all__` export in FlagGems or a backend operator package. The full audit reports all missing exports, including those tracked in `conf/operators_without_exports.yaml`.
- PRs fail on any unlisted missing export. Listed IDs also fail when the PR changes their metadata or implementation, or removes their last matching export. Remove an ID from the list when it gains an exact export or leaves `conf/operators.yaml`.

### check_kernelgen_tests.py (blocking)

- Test files for KernelGen operators must NOT call `use_gems()`
- KernelGen tests should use `flag_gems.enable()` or direct kernel calls

### check_operator_markers.py (blocking)

- Each operator must have a test file: `tests/test_<op_id>.py`
- Test file must contain `@pytest.mark.<op_id>` decorator
- Supports aliases via `conf/ci_test_aliases.yaml` for non-standard names

### check_aten_operators.py (blocking)

- Operators with `aten` label must have a non-empty `for` field
- Each aten name must match the pattern: `aten::<name>.<overload>` or `aten::<name>`

### check_backend_imports.py (blocking)

- Runs on every PR, not only operator changes
- Detects when a rename or removal in `utils/`, `runtime/`, or `ops/` would break a vendor backend that imports the changed symbol
- Compares the current import surface against `tools/ci_checks/backend_imports_baseline.txt`

### check_direct_ops_imports.py (blocking)

- Tests and benchmarks must reach dispatchable ops via `flag_gems.<name>` so vendor overrides are not bypassed
- Flags any direct import of `flag_gems.ops.*` in `tests/` or `benchmark/`
- Opt out per line with `# noqa: flag_gems_dispatch`

### check_operator_paths.py (blocking)

- Checks changed `.py` files under `src/flag_gems/runtime/backend/` against `--base` and `--head`
- Rejects files outside `ops/` or `deprecated/` (including grouped subpackages such as `ops/fla/`) that declare a top-level function matching an `id` in `conf/operators.yaml` or `conf/deprecated_operators.yaml`

### check_api_logs.py (blocking)

- Source file should have `import logging` + `logger = logging.getLogger(__name__)`
- Public functions should call `logger.debug("GEMS <OP_NAME>")`
- Triton kernels (`@triton.jit`, `@pointwise_dynamic`) are automatically skipped
- Only functions named after an id in `conf/operators.yaml` or `conf/deprecated_operators.yaml` and touched by the PR are checked

### check_performance_reference.py (warning)

- Each operator should have `benchmark/test_<op_id>.py`
- Benchmark file should contain a `.run()` call or Benchmark class

## Skipping / Exemptions

### CI-level skip

If a check is not relevant to your PR (e.g., documentation-only change), the workflow automatically skips when no operators are detected as changed.

### Test aliases

For operators that share test files (e.g., `addmm_out` tested in `test_addmm.py`), add a mapping to `conf/ci_test_aliases.yaml`:

```yaml
addmm_out: addmm
```

### Known duplicate keys

Some `_FULL_CONFIG` duplicates are intentional (overloads). These are listed in the allowlist inside `check_init_exports.py`.

## Dependencies

Only `pyyaml` is needed (already a project dependency). All checks use Python stdlib AST parsing — no import of FlagGems or PyTorch required.

The CI metadata lookups and `tools/add_labels.py` include deprecated operators.
`tools/run_tests.py` keeps its default inventory limited to active operators;
deprecated operators can still be selected explicitly with `--ops`.
`tools/stat_operators.py --yaml conf/deprecated_operators.yaml` reports the
deprecated inventory separately.
