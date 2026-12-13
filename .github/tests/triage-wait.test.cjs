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
const block = yaml.split("      - id: wait-for-triage\n")[1].split("      - id: get-pr-id")[0];
const script = block.split("          script: |\n")[1].split("\n").map(line => line.slice(12)).join("\n");
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const sha = "a".repeat(40);
const valid = {id: 123, display_title: `Triage ${sha}`, head_sha: "b".repeat(40), status: "completed", conclusion: "success", html_url: "https://example.test/run"};
async function execute(batches, changed = "src/flag_gems/ops/add.py", jobConclusion = "success") {
  let calls = 0;
  const failures = [];
  const github = {rest: {actions: {listWorkflowRuns() {}, async listJobsForWorkflowRun() {return {data: {jobs: [{name: "triage", conclusion: jobConclusion}]}};}}}, paginate: async (_method, params) => {
    assert.equal(params.event, "workflow_run");
    assert.equal(params.workflow_id, "triage.yaml");
    assert.equal(params.head_sha, undefined);
    return batches[Math.min(calls++, batches.length - 1)];
  }};
  await new AsyncFunction("github", "context", "core", "process", "setTimeout", script)(
    github, {repo: {owner: "o", repo: "r"}, payload: {pull_request: {head: {sha}}}},
    {info() {}, setFailed(message) {failures.push(message);}},
    {env: {CHANGED_FILES: changed}}, callback => callback());
  return {calls, failures};
}
test("matches originating commit despite a different default-branch head", async () => {
  const result = await execute([[{...valid, display_title: `Triage ${"c".repeat(40)}`}, valid]]);
  assert.deepEqual(result, {calls: 1, failures: []});
});
test("does not accept another PR's successful triage", async () => {
  const result = await execute([[{...valid, display_title: "Other PR"}], [valid]]);
  assert.equal(result.calls, 2); assert.deepEqual(result.failures, []);
});
test("waits for completion", async () => {
  const result = await execute([[], [{...valid, status: "in_progress", conclusion: null}], [valid]]);
  assert.equal(result.calls, 3); assert.deepEqual(result.failures, []);
});
test("propagates failed triage", async () => {
  const result = await execute([[{...valid, conclusion: "failure"}]]);
  assert.match(result.failures[0], /failure/);
});
test("times out instead of waiting forever", async () => {
  const result = await execute([[]]);
  assert.equal(result.calls, 60); assert.match(result.failures[0], /Timed out/);
});
test("workflow-only changes need no operator-label wait", async () => {
  assert.deepEqual(await execute([[]], ".github/workflows/unittest.yaml .github/tests/triage-wait.test.cjs"), {calls: 0, failures: []});
});
test("mixed workflow and test changes still wait", async () => {
  assert.equal((await execute([[valid]], ".github/workflows/unittest.yaml tests/test_add.py")).calls, 1);
});

test("does not accept a skipped triage job from a failed collector", async () => {
  const result = await execute([[valid]], "tests/test_add.py", "skipped");
  assert.match(result.failures[0], /job=skipped/);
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
