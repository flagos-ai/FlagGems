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

import pytest
import torch

import flag_gems


def _reference(x, phases, scale):
    n = phases.size(-1)
    prefix = x[..., :n].float()
    pairs = prefix.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    out = (prefix * phases.cos() + rotated * phases.sin()) * scale
    return torch.cat((out.half(), x[..., n:]), dim=-1)


@pytest.mark.partial_rotary_qk
@pytest.mark.parametrize(
    "tokens,width,rotary,phase_batches,scale",
    [
        (1, 64, 64, 1, 1.0),
        (386, 1024, 64, 1, 2.0),
        (614, 1024, 64, 2, 0.5),
        (13, 333, 32, 2, 1.25),
        (7, 129, 128, 1, 1.0),
        (0, 64, 32, 1, 1.0),
    ],
)
def test_partial_rotary_qk(tokens, width, rotary, phase_batches, scale):
    packed = torch.randn(2, tokens, width * 3, dtype=torch.float16)
    phases = torch.randn(phase_batches, tokens + 2, rotary)
    inputs = packed.to(flag_gems.device)
    q, k, _ = inputs.chunk(3, -1)
    out_q, out_k = flag_gems.partial_rotary_qk(q, k, phases.to(q.device), scale)
    for source, out, s in zip(
        packed.chunk(3, -1)[:2], (out_q, out_k), (scale, 1 / scale)
    ):
        expected = _reference(source, phases[:, 2:], s)
        assert out.is_contiguous()
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(out.cpu()[..., rotary:], source[..., rotary:])
    assert torch.equal(inputs.cpu(), packed)


@pytest.mark.partial_rotary_qk
@pytest.mark.parametrize("operand", ["q", "k", "phases"])
def test_partial_rotary_qk_neg_view(operand):
    packed = torch.randn(2, 3, 192, dtype=torch.float16)
    phases = torch.randn(1, 5, 32)
    q, k, _ = packed.to(flag_gems.device).chunk(3, -1)
    angles = phases.to(q.device)
    if operand == "q":
        q = q._neg_view()
    elif operand == "k":
        k = k._neg_view()
    else:
        angles = angles._neg_view()
    assert q.stride() == k.stride() and not q.is_contiguous()
    assert any(v.is_neg() for v in (q, k, angles))
    out_q, out_k = flag_gems.partial_rotary_qk(q, k, angles, 2.0)
    ref_phases = (-phases if operand == "phases" else phases)[:, 2:]
    for name, source, result, scale in zip(
        ("q", "k"), packed.chunk(3, -1)[:2], (out_q, out_k), (2.0, 0.5)
    ):
        expected = _reference(-source if name == operand else source, ref_phases, scale)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)
        assert torch.equal(result.cpu()[..., 32:], expected[..., 32:])


@pytest.mark.partial_rotary_qk
def test_partial_rotary_qk_invalid_inputs():
    x = torch.empty(1, 3, 64, dtype=torch.float16, device=flag_gems.device)
    phases = torch.empty(1, 3, 64, dtype=torch.float32, device=x.device)
    with pytest.raises(ValueError):
        flag_gems.partial_rotary_qk(x, x, phases[:, :2])
    with pytest.raises(ValueError):
        flag_gems.partial_rotary_qk(x, x, phases, scale=0)
    with pytest.raises(ValueError):
        flag_gems.partial_rotary_qk(x, x, phases.half())
