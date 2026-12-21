// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

const {test} = require('node:test');
const assert = require('node:assert/strict');
const backends = require('../backends.json');
const {resolveBackendTests} = require('./resolve_backend_tests.cjs');
const {readFileSync} = require('node:fs');
const backendsYaml = readFileSync(require('node:path').join(__dirname, '../../src/flag_gems/backends.yaml'), 'utf8');
const resolve = (profiles, targets, labels, repository) =>
  resolveBackendTests(profiles, targets, labels, repository, backendsYaml);
const repo = 'flagos-ai/FlagGems';

test('daily Ascend request produces exactly eight executable shards', () => {
  const {include} = resolve(backends, [{backend: 'ascend-cann900', total_shards: 8}], [], repo);
  assert.equal(include.length, 8);
  assert.deepEqual(include.map(t => t.shard_index), ['0', '1', '2', '3', '4', '5', '6', '7']);
  for (const target of include) {
    assert.equal(target.backend, 'ascend-cann900');
    assert.equal(target.runner_label, 'cann9');
    assert.equal(target.container, '');
    assert.equal(target.total_shards, '8');
  }
});

test('PR labels select enabled profiles and deduplicate repeated requests', () => {
  const {include} = resolve(backends, [{backend: 'ascend-cann900'}], ['vendor/NVIDIA', 'vendor/Ascend'], repo);
  assert.deepEqual(include.map(t => t.backend).sort(), ['ascend-cann900', 'nvidia-cuda133']);
});

test('unmatched labels produce an empty matrix, handled before matrix expansion', () => {
  assert.deepEqual(resolve(backends, [], ['documentation'], repo), {include: []});
});

test('command aliases use canonical runners unless explicitly overridden', () => {
  for (const alias of ['ascend', 'cann9', 'metax', 'maca381', 'mthreads', 'thead', 'a100', 'h100']) {
    const {include: [target]} = resolve(backends, [{alias}], [], repo);
    assert.equal(target.alias, alias);
    const expected = {ascend: 'cann9', cann9: 'cann9', metax: 'metax-mxc550-0',
      maca381: 'metax-mxc550-0', mthreads: 'mthreads-s5000-0', thead: 'flagcicd-810e', a100: 'a100', h100: 'h100'};
    assert.equal(target.runner_label, expected[alias]);
  }
});

test('explicit commands may select a profile excluded from automatic PR testing', () => {
  const {include: [target]} = resolve(backends, [{alias: 'h100'}], [], repo);
  assert.equal(target.backend, 'nvidia-cuda128');
  assert.equal(target.compiler, 'triton');
});

test('container config preserves image digest, devices and vendor volumes', () => {
  const {include: [xpu, musa]} = resolve(backends, [{alias: 'kunlunxin'}, {alias: 'mthreads'}], [], repo);
  assert.match(xpu.container.image, /@sha256:/);
  assert.match(xpu.container.options, /--device \/dev\/xpu0/);
  assert.deepEqual(musa.container.volumes, ['/usr/bin/mthreads-gmi:/usr/bin/mthreads-gmi:ro']);
});

test('repository-specific runner selection remains available', () => {
  const {include: [target]} = resolve(backends, [{alias: 'hygon'}], [], 'flagos-ai/FlagGems-vllm');
  assert.equal(target.runner_label, 'hygon-bw1000-1');
});

test('every enabled backend resolves without a vendor-specific job', () => {
  const enabled = backends.filter(b => b.enabled);
  const {include} = resolve(backends, [], enabled.map(b => b.label), repo);
  assert.equal(include.length, enabled.length);
  assert.ok(include.every(t => t.runner_label && (t.container === '' || t.container.image)));
});

test('invalid requests fail before any device job is scheduled', () => {
  for (const request of [{backend: 'missing'}, {alias: 'missing'}, {},
    {backend: 'ascend-cann900', alias: 'ascend'},
    ...[0, -1, 1.5, '8', 257].map(total_shards => ({backend: 'ascend-cann900', total_shards}))]) {
    assert.throws(() => resolve(backends, [request], [], repo));
  }
  assert.throws(() => resolve(backends, {}, [], repo));
  assert.throws(() => resolve(backends, [], {}, repo));
});

test('the combined matrix respects GitHub Actions job limits', () => {
  assert.throws(() => resolve(backends, [
    {backend: 'ascend-cann900', total_shards: 256}, {backend: 'nvidia-cuda133'},
  ], [], repo), /exceeds 256/);
});

test('container startup receives the compiler pin from backends.yaml', () => {
  const {include: [target]} = resolve(backends, [{alias: 'kunlunxin'}], [], repo);
  assert.match(target.container.env.FLAGTREE_VERSION, /^[0-9]/);
  const {include: [changed]} = resolveBackendTests(backends, [{alias: 'kunlunxin'}], [], repo,
    'backends:\n  kunlunxin-xre5371:\n    flagtree: flagtree==9.8.7+test\n');
  assert.equal(changed.container.env.FLAGTREE_VERSION, '9.8.7+test');
});
