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

"""Regression tests for optional CANN version probes on torch_npu-free runtimes."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ascend_cann_version_probes_do_not_require_torch_npu():
    script = textwrap.dedent("""
        import importlib
        import sys
        import types

        import flag_gems  # noqa: F401
        from flag_gems.runtime import device

        for name in list(sys.modules):
            if name == 'torch_npu' or name.startswith('torch_npu.'):
                del sys.modules[name]
        sys.modules['torch_npu'] = types.ModuleType('torch_npu')
        device.vendor_name = 'ascend'

        names = [
            'flag_gems.ops.flash_attention_backward',
            'flag_gems.ops.upsample_bicubic2d_backward',
            'flag_gems.ops.upsample_bilinear2d_backward',
            'flag_gems.ops.upsample_nearest2d_backward',
        ]
        for name in names:
            importlib.reload(sys.modules[name])

        assert sys.modules[names[0]]._COMPENSATED_DV_PRECISION == 'ieee'
        assert sys.modules[names[1]]._ASCEND_CANN_VERSION is None
        assert sys.modules[names[2]]._CANN_VERSION is None
        assert sys.modules[names[2]]._CANN_SIZE_RATIO is False
        assert sys.modules[names[3]]._ASCEND_SIZE_ONLY is False

        stft = importlib.import_module('flag_gems.runtime.backend._ascend.stft_fft')
        assert stft._fused_stft_supported() is False

        from flag_gems.utils.cann_version import get_cann_version
        assert get_cann_version() is None
    """)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
