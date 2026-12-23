// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Shared by all three CI entrypoints. No hardware or third-party modules needed.
function resolveBackendTests(backends, targets, labels, repository, backendsYaml = '') {
  if (!Array.isArray(targets) || !Array.isArray(labels)) {
    throw new Error('targets and labels must be JSON arrays');
  }
  const requests = [...targets];
  for (const backend of backends) {
    if (backend.enabled && labels.includes(backend.label)) {
      requests.push({backend: backend.backend});
    }
  }
  const include = [];
  const seen = new Set();
  for (const request of requests) {
    if (!request || typeof request !== 'object' || Boolean(request.backend) === Boolean(request.alias)) {
      throw new Error('Each target must specify exactly one backend or command alias');
    }
    const backend = backends.find(b => request.backend
      ? b.backend === request.backend : (b.command_aliases || []).includes(request.alias));
    if (!backend) {
      throw new Error(`Unknown backend or alias: ${request.backend || request.alias}`);
    }
    const shards = request.total_shards ?? 1;
    if (!Number.isInteger(shards) || shards < 1 || shards > 256) {
      throw new Error('total_shards must be an integer between 1 and 256');
    }
    let runner = backend.command_runners?.[request.alias] || backend.runner_label;
    let container = '';
    if (backend.containerized) {
      const config = backend.container;
      runner = repository === 'flagos-ai/FlagGems-vllm'
        ? config?.runs_on_vllm || config?.runs_on_default : config?.runs_on_default;
      if (!config?.image) throw new Error(`Missing container image: ${backend.backend}`);
      container = {image: config.image, options: config.options || '', volumes: config.volumes || []};
      // Runtime images may select their compiler before setup steps execute.
      // Preserve the pinned startup version previously passed through docker options.
      const key = backend.backend.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const block = backendsYaml.match(new RegExp(`(?:^|\\n)  ${key}:.*?(?=\\n  [a-z]|$)`, 's'))?.[0] || '';
      const version = block.match(/flagtree:\s*flagtree==(\S+)/)?.[1];
      if (version) container.env = {FLAGTREE_VERSION: version};
    }
    if (!runner) throw new Error(`Missing runner: ${backend.backend}`);
    for (let shard = 0; shard < shards; shard++) {
      const key = `${backend.backend}/${runner}/${shards}/${shard}`;
      if (seen.has(key)) continue;
      seen.add(key);
      include.push({
        backend: backend.backend,
        runner_label: runner,
        alias: request.alias || backend.runner_label,
        compiler: backend.compiler || '',
        gpu_check: backend.gpu_check || '',
        container,
        total_shards: shards > 1 ? String(shards) : '',
        shard_index: shards > 1 ? String(shard) : '',
      });
    }
  }
  if (include.length > 256) throw new Error('Backend test matrix exceeds 256 jobs');
  return {include};
}

module.exports = {resolveBackendTests};
