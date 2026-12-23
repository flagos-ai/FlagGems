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

"""Pure-CPU unit tests for EVAS unified ``out=`` tensor helpers."""

import importlib.util
import pathlib
import sys
import types

import pytest
import torch


def _load_out_tensor_module():
    """Load ``_evas/utils/out_tensor.py`` without triggering ``torch_lpu`` import."""
    utils_dir = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src"
        / "flag_gems"
        / "runtime"
        / "backend"
        / "_evas"
        / "utils"
    )
    pkg_name = "_evas_cpu_test_utils"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(utils_dir)]
    sys.modules[pkg_name] = pkg

    def _load_sub(name: str):
        full = f"{pkg_name}.{name}"
        spec = importlib.util.spec_from_file_location(full, utils_dir / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    _load_sub("inference_views")
    return _load_sub("out_tensor")


_out_tensor = _load_out_tensor_module()
commit_out_tensor = _out_tensor.commit_out_tensor
has_internal_overlap = _out_tensor.has_internal_overlap
prepare_out_tensor = _out_tensor.prepare_out_tensor


def test_has_internal_overlap_detection():
    x = torch.zeros((3, 4))
    assert not has_internal_overlap(x)
    assert not has_internal_overlap(x.t())
    assert not has_internal_overlap(x[::2, ::2])
    assert not has_internal_overlap(torch.zeros((0, 4)))
    assert not has_internal_overlap(torch.zeros((1, 1)))

    # 0-stride broadcast over size > 1 has internal overlap.
    assert has_internal_overlap(torch.zeros((1, 4)).expand(3, 4))
    # 0-stride on a singleton dimension does not overlap.
    assert not has_internal_overlap(torch.zeros((4,)).as_strided((1, 4), (0, 1)))
    # General strided self-overlap (sliding window).
    assert has_internal_overlap(torch.zeros(6).as_strided((3, 3), (1, 1)))


def test_prepare_and_commit_out_tensor_contracts():
    inp = torch.arange(6, dtype=torch.int64).reshape(2, 3)

    # Empty out resizes eagerly and stages into a fresh buffer.
    out_empty = torch.empty(0, dtype=torch.int64)
    pub, target, shape = prepare_out_tensor(
        out_empty, (2,), torch.int64, inp.device, inputs=(inp,)
    )
    assert pub is out_empty
    assert target is not out_empty
    assert out_empty.shape == (2,)
    assert shape == (2,)
    target.copy_(torch.tensor([2, 3], dtype=torch.int64))
    assert commit_out_tensor(pub, target, shape) is out_empty
    assert out_empty.tolist() == [2, 3]

    # Wrong-shaped (2, 2) out resizes to (2,).
    out_wrong = torch.full((2, 2), -1, dtype=torch.int64)
    pub, target, shape = prepare_out_tensor(
        out_wrong, (2,), torch.int64, inp.device, inputs=(inp,)
    )
    assert out_wrong.shape == (2,)
    target.copy_(torch.tensor([2, 3], dtype=torch.int64))
    commit_out_tensor(pub, target, shape)
    assert out_wrong.shape == (2,)
    assert out_wrong.tolist() == [2, 3]

    # Exact-shape contiguous non-aliased out takes direct-write fast path.
    out_fast = torch.empty((2,), dtype=torch.int64)
    pub, target, shape = prepare_out_tensor(
        out_fast, (2,), torch.int64, inp.device, inputs=(inp,)
    )
    assert pub is out_fast and target is out_fast

    # Non-contiguous strided out stages and preserves stride + untouched slots.
    base = torch.full((5,), -7, dtype=torch.int64)
    out_nc = base[::2][:2]
    pub, target, shape = prepare_out_tensor(
        out_nc, (2,), torch.int64, inp.device, inputs=(inp,)
    )
    assert pub is out_nc and target is not out_nc
    target.copy_(torch.tensor([2, 3], dtype=torch.int64))
    commit_out_tensor(pub, target, shape)
    assert out_nc.stride() == (2,)
    assert base.tolist() == [2, -7, 3, -7, -7]

    # Aliased out defers resize until commit so inp remains readable.
    alias = inp.clone()
    pub, target, shape = prepare_out_tensor(
        alias, (2,), torch.int64, alias.device, inputs=(alias,)
    )
    assert target is not alias
    assert alias.shape == (2, 3)  # still intact during compute
    target.copy_(alias.sum(dim=-1))
    commit_out_tensor(pub, target, shape)
    assert alias.shape == (2,)
    assert alias.tolist() == [3, 12]

    # Dtype mismatch fails before mutating out.
    bad_dtype = torch.empty((2, 2), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dtype"):
        prepare_out_tensor(bad_dtype, (2,), torch.int64, inp.device, inputs=(inp,))
    assert bad_dtype.shape == (2, 2)

    # Device mismatch fails before mutating out.
    bad_dev = torch.empty((2, 2), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="device"):
        prepare_out_tensor(
            bad_dev, (2,), torch.int64, torch.device("meta"), inputs=(inp,)
        )
    assert bad_dev.shape == (2, 2)

    # Internal overlap rejected when reject_overlap=True and shape matches.
    exp = torch.zeros((1, 2), dtype=torch.float32).expand(2, 2)
    with pytest.raises(RuntimeError, match="single memory location"):
        prepare_out_tensor(
            exp,
            (2, 2),
            torch.float32,
            exp.device,
            reject_overlap=True,
        )
