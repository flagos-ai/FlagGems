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

// Computes the labels that actions/labeler would assign from a changed-file
// list, so unit-test's `preprocess` job does not have to wait for the
// asynchronous `triage` workflow. Only the subset of the labeler.yml syntax
// used by this repository is supported; anything else throws so that a config
// change cannot be silently ignored.
//
// The config text must come from the base branch, never from the PR head.

function parseConfig(text) {
  const config = {};
  let label = null;
  for (const raw of text.split("\n")) {
    const line = raw.replace(/\s+#.*$/, "").replace(/^\s*#.*$/, "");
    if (!line.trim()) continue;
    const top = line.match(/^([^\s:][^:]*):\s*$/);
    if (top) {
      label = top[1].trim().replace(/^['"]|['"]$/g, "");
      config[label] = [];
      continue;
    }
    if (label === null) throw new Error(`Unsupported labeler.yml line: ${raw}`);
    if (/^\s+-\s+changed-files:\s*$/.test(line) || /^\s+-\s+any-glob-to-any-file:\s*$/.test(line) ||
        /^\s+any-glob-to-any-file:\s*$/.test(line)) continue;
    const inline = line.match(/^\s+(?:-\s+)?any-glob-to-any-file:\s*['"](.+)['"]\s*$/);
    const item = line.match(/^\s+-\s+['"](.+)['"]\s*$/);
    const glob = (inline || item || [])[1];
    if (!glob) throw new Error(`Unsupported labeler.yml line: ${raw}`);
    config[label].push(glob);
  }
  return config;
}

// Minimal minimatch(dot: true) semantics: `**` is special only as a whole path
// segment; inside a segment it behaves like `*`.
function globToRegExp(glob) {
  const segments = glob.split("/");
  let source = "";
  segments.forEach((segment, index) => {
    const last = index === segments.length - 1;
    if (segment === "**") {
      source += last ? ".*" : "(?:[^/]+/)*";
      return;
    }
    source += segment
      .split(/\*+/)
      .map(part => part.replace(/[.+^${}()|[\]\\?]/g, "\\$&"))
      .join("[^/]*");
    if (!last) source += "/";
  });
  return new RegExp(`^${source}$`);
}

function computeLabels(configText, files) {
  const config = parseConfig(configText);
  return Object.entries(config)
    .filter(([, globs]) => {
      const patterns = globs.map(globToRegExp);
      return files.some(file => patterns.some(re => re.test(file)));
    })
    .map(([label]) => label);
}

module.exports = {parseConfig, globToRegExp, computeLabels};
