#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Install CI dependencies with bounded retries for interrupted downloads."""

import subprocess
import sys
import time


def run_install(command: list[str]) -> None:
    for attempt in range(1, 4):
        result = subprocess.run(
            command, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        sys.stderr.write(result.stderr)
        if result.returncode == 0:
            return
        if attempt == 3 or not any(
            error in result.stderr
            for error in ("IncompleteRead", "ReadTimeoutError", "Read timed out")
        ):
            result.check_returncode()
        print(
            f"Retrying pip after an interrupted download ({attempt + 1}/3).",
            file=sys.stderr,
        )
        time.sleep(2 * attempt)


if __name__ == "__main__":
    run_install([sys.executable, "-m", "pip", "install", *sys.argv[1:]])
