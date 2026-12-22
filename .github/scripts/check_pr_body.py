#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate PR body against .github/PULL_REQUEST_TEMPLATE.md."""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

# New template and patrol merged in PR #12699. Do not retrofit older PRs.
PR_TEMPLATE_EFFECTIVE_AT = datetime(2026, 12, 21, 12, 31, 21, tzinfo=timezone.utc)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.MULTILINE)

REQUIRED_SECTIONS = [
    ("PR Category", ["PR Category"]),
    ("Type of Change", ["Type of Change"]),
    ("Summary", ["Summary (human written only)", "Summary", "Description"]),
    (
        "Verification",
        ["Verification (Accuracy & Tests)", "Verification", "Tests", "Testing"],
    ),
    ("Performance", ["Performance"]),
]

PLACEHOLDER_PATTERNS = [
    r"^\s*$",
    r"^\s*(?:Fixes|Part of)\s+#\s*$",
    r"^\s*Supported by\s+@\s*$",
    r"^\s*[-*]\s*$",
]


def strip_comments(text: str) -> str:
    """Remove HTML comments from markdown text."""
    return HTML_COMMENT_RE.sub("", text or "")


def parse_sections(body: str) -> Dict[str, str]:
    """Split markdown body into {normalized_heading: content} mapping."""
    cleaned = strip_comments(body)
    matches = list(HEADING_RE.finditer(cleaned))
    sections: Dict[str, str] = {}
    for idx, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        content = cleaned[start:end].strip()
        sections[title] = content
    return sections


def is_meaningful(content: str) -> bool:
    """Return True if section content has non-placeholder text."""
    if not content:
        return False
    for pat in PLACEHOLDER_PATTERNS:
        if re.match(pat, content, re.IGNORECASE):
            return False
    return True


def check_pr_body(
    body: str, created_at: Optional[str] = None
) -> Tuple[bool, List[str]]:
    """Check PR description completeness. Returns (is_complete, missing_items)."""
    if created_at is not None:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if created < PR_TEMPLATE_EFFECTIVE_AT:
            return True, []

    if not body or not strip_comments(body).strip():
        return False, ["PR description is empty or contains only template comments"]

    sections = parse_sections(body)
    missing: List[str] = []

    for label, aliases in REQUIRED_SECTIONS:
        found = False
        for alias in aliases:
            if alias in sections and is_meaningful(sections[alias]):
                found = True
                break
        if not found:
            missing.append(f"Missing `{label}` section content")

    return len(missing) == 0, missing


def load_pr_from_event(event_path: str) -> Dict:
    """Read PR metadata from GitHub Actions event JSON."""
    with open(event_path, "r", encoding="utf-8") as f:
        event = json.load(f)
    return event.get("pull_request") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate PR body template.")
    parser.add_argument(
        "--event-path",
        default=os.environ.get("GITHUB_EVENT_PATH", ""),
        help="Path to GitHub Actions event payload JSON.",
    )
    parser.add_argument(
        "--body",
        default=None,
        help="Direct PR body text (for local testing).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when required sections are missing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output result as JSON.",
    )
    args = parser.parse_args()

    created_at = None
    if args.body is not None:
        body = args.body
    elif args.event_path and os.path.exists(args.event_path):
        pr = load_pr_from_event(args.event_path)
        body = pr.get("body") or ""
        created_at = pr.get("created_at")
    else:
        print("::notice::No PR body or event payload found; skipping template check.")
        return 0

    is_complete, missing = check_pr_body(body, created_at)

    if args.json:
        print(
            json.dumps(
                {"complete": is_complete, "missing": missing}, ensure_ascii=False
            )
        )
    elif is_complete:
        print("PR body template check passed.")
    else:
        summary = "; ".join(missing)
        print(f"::warning title=PR Description Template::{summary}")
        for item in missing:
            print(f"- {item}")

    if not is_complete and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
