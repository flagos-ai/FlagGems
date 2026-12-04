"""Run a demo script or module with Kunlunxin's PyTorch import hook.

Use python -S and place the vendor and compiler site-packages on PYTHONPATH.
This initializes XPU PyTorch without the container's editable FlagGems finder.
"""

from pathlib import Path
import runpy
import sys

import xpytorch_import_hook


if not sys.flags.no_site:
    raise SystemExit("Launch this wrapper with python -S.")
xpytorch_import_hook.hook_torch()
arguments = sys.argv[1:]
if len(arguments) >= 2 and arguments[0] == "-m":
    sys.argv = arguments[1:]
    runpy.run_module(arguments[1], run_name="__main__", alter_sys=True)
elif arguments:
    sys.argv = arguments
    sys.path.insert(0, str(Path(arguments[0]).resolve().parent))
    runpy.run_path(arguments[0], run_name="__main__")
else:
    raise SystemExit("Provide a script path or -m module.")
