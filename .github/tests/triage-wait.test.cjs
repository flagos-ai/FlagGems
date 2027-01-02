// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

const fs = require("node:fs");
const test = require("node:test");
const assert = require("node:assert/strict");
const yaml = fs.readFileSync(".github/workflows/unittest.yaml", "utf8");
const {parseConfig, globToRegExp, computeLabels} = require("../scripts/compute_labels.cjs");
const labelerYaml = fs.readFileSync(".github/labeler.yml", "utf8");

test("preprocess no longer waits for the triage workflow", () => {
  assert.doesNotMatch(yaml, /wait-for-triage/);
  assert.doesNotMatch(yaml, /listWorkflowRuns/);
});

test("preprocess needs no checkout or third-party changed-files action", () => {
  const preprocess = yaml.split("\n  build-doc:")[0];
  assert.doesNotMatch(preprocess, /actions\/checkout/);
  assert.doesNotMatch(preprocess, /tj-actions/);
});

test("superseded triage runs are cancelled", () => {
  const triage = fs.readFileSync(".github/workflows/triage.yaml", "utf8");
  assert.match(triage, /concurrency:\n  group: triage-.*head_branch/);
  assert.match(triage, /cancel-in-progress: true/);
});

test("gate labels come from the base branch labeler config", () => {
  assert.match(yaml, /baseSha = context\.payload\.pull_request\.base\.sha/);
  assert.match(yaml, /ref: baseSha/);
});

test("repository labeler.yml is fully supported by the parser", () => {
  const config = parseConfig(labelerYaml);
  assert.ok(Object.keys(config).length > 20);
  for (const globs of Object.values(config)) assert.ok(globs.length > 0);
});

test("computes labels for representative changes", () => {
  const labels = files => computeLabels(labelerYaml, files).sort();
  assert.deepEqual(labels(["src/flag_gems/ops/add.py", "tests/test_add.py"]), ["ops/aten", "tests"]);
  assert.deepEqual(labels(["README.md"]), ["documentation"]);
  assert.deepEqual(labels(["docs/a/b.rst"]), ["documentation"]);
  assert.deepEqual(labels(["docs/a.md"].concat("sub/dir/x.md")), ["documentation"]);
  assert.deepEqual(labels(["sub/dir/x.md"]), []);
  assert.deepEqual(labels([".github/workflows/unittest.yaml"]), ["ci/cd"]);
  assert.deepEqual(labels(["cpp/lib/a.cpp"]), ["ops/cpp"]);
  assert.deepEqual(labels(["examples/m.py"]), ["examples"]);
  assert.deepEqual(labels(["src/flag_gems/experimental_ops/x.py"]), ["ops/alpha"]);
  assert.deepEqual(labels(["src/flag_gems/runtime/backend/_nvidia/a.py"]), ["vendor/NVIDIA"]);
  assert.deepEqual(labels(["src/flag_gems/runtime/backend/__init__.py"]), ["core"]);
  assert.deepEqual(labels([]), []);
});

test("matches minimatch semantics for ** and *", () => {
  assert.ok(globToRegExp("a/**").test("a/b/c"));
  assert.ok(!globToRegExp("a/**").test("b/a/c"));
  assert.ok(globToRegExp("a/*").test("a/b"));
  assert.ok(!globToRegExp("a/*").test("a/b/c"));
  assert.ok(globToRegExp("**/x.py").test("x.py"));
  assert.ok(globToRegExp("**/x.py").test("a/b/x.py"));
  assert.ok(globToRegExp("a.b").test("a.b") && !globToRegExp("a.b").test("axb"));
});

test("unsupported labeler syntax fails loudly", () => {
  assert.throws(() => parseConfig("x:\n  - head-branch: ['^feat']\n"), /Unsupported/);
});

const {spawnSync} = require("node:child_process");
const gate = yaml.split("  unittest-required:\n")[1];

// Extract the verify script (second run block)
const runBlocks = gate.split("        run: |");
const verifyScript = runBlocks.length > 2 ? runBlocks[2].split("\n").map(line => line.slice(10)).join("\n") : "";

function aggregate(needs) {
  const source = verifyScript.replaceAll("${{ toJSON(needs) }}", JSON.stringify(needs));
  return spawnSync("bash", ["-e", "-c", source], {encoding: "utf8"});
}

test("metadata gate uses cpu-runner and always checks dependency failures", () => {
  assert.match(gate, /runs-on: cpu-runner/);
  assert.match(gate, /if: always\(\)/);
  // Verify that jq installation step exists
  assert.match(gate, /if ! command -v jq/);
  assert.match(gate, /apt-get install -y jq/);
});

// Only run aggregate tests if jq is available (CI environment has it, local dev might not)
const hasJq = spawnSync("which", ["jq"], {encoding: "utf8"}).status === 0;

test("metadata gate accepts success and skipped dependencies", {skip: !hasJq}, () => {
  assert.equal(aggregate({a: {result: "success"}, b: {result: "skipped"}}).status, 0);
});

test("metadata gate rejects failure and cancellation", {skip: !hasJq}, () => {
  for (const result of ["failure", "cancelled"]) {
    assert.notEqual(aggregate({a: {result: "success"}, b: {result}}).status, 0);
  }
});
