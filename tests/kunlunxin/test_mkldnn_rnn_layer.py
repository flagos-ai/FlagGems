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
import torch.nn.functional as F

import flag_gems


def _inputs(seq_len=3, input_size=5, hidden=8):
    rng = torch.Generator().manual_seed(10553)
    shapes = (
        (seq_len, 2, input_size),
        (4 * hidden, input_size),
        (4 * hidden, hidden),
        (4 * hidden,),
        (4 * hidden,),
        (2, hidden),
        (2, hidden),
    )
    return [torch.randn(shape, generator=rng, device="cpu") * 0.25 for shape in shapes]


def _reference(args, reverse, bias):
    x, wi, wh, bi, bh, h, c = args
    ys = [None] * len(x)
    for idx in reversed(range(len(x))) if reverse else range(len(x)):
        gates = F.linear(x[idx], wi, bi if bias else None) + F.linear(
            h, wh, bh if bias else None
        )
        i, f, g, o = gates.chunk(4, dim=-1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        ys[idx] = h
    return torch.stack(ys), h, c


def _dispatch(args, reverse=False, bias=True, batch_first=False):
    y, h, c, workspace = torch.mkldnn_rnn_layer(
        *args, reverse, [], 2, args[2].shape[1], 1, bias, False, batch_first, True
    )
    assert type(y.grad_fn).__name__ == "_MkldnnRnnLayerFunctionBackward"
    assert not workspace.requires_grad
    return y, h, c


def _close(actual, expected):
    torch.testing.assert_close(
        actual.detach().cpu(), expected.detach(), rtol=1e-5, atol=1e-5
    )


if flag_gems.vendor_name == "kunlunxin":

    @pytest.mark.mkldnn_rnn_layer
    @pytest.mark.parametrize(
        "case,reverse,bias",
        [
            ("all", False, True),
            ("all", True, False),
            ("parameters_only", True, True),
            ("input_only", False, True),
            ("same_state", True, True),
            ("tied_parameters", False, True),
            ("chained", True, True),
            ("shared_weights", False, True),
        ],
    )
    def test_mkldnn_rnn_layer_dispatch_gradients(case, reverse, bias):
        if case == "shared_weights":
            data = _inputs(seq_len=4, input_size=8)
        else:
            data = _inputs(
                input_size=8 if case in ("chained", "tied_parameters") else 5
            )
        trainable = {
            "parameters_only": {1, 2, 3, 4},
            "input_only": {0},
        }.get(case, set(range(7)))

        def leaves(device):
            args = [
                value.to(device).clone().requires_grad_(j in trainable)
                for j, value in enumerate(data)
            ]
            if case == "same_state":
                args[6] = args[5]
            if case == "tied_parameters":
                args[2], args[4] = args[1], args[3]
            return args

        def run(layer, args):
            result = layer(args, reverse, bias)
            if case == "chained":
                y, h, c = result
                result = layer([y, *args[1:5], h, c], not reverse, bias)
            elif case == "shared_weights":
                _, h, c = result
                result = layer([*args[:5], h, c], reverse, bias)
            return result

        ref = leaves("cpu")
        actual = leaves(flag_gems.device)
        expected = run(_reference, ref)
        rng = torch.Generator().manual_seed(42)
        upstream = [torch.randn(v.shape, generator=rng, device="cpu") for v in expected]
        torch.autograd.backward(expected, upstream)
        with flag_gems.use_gems():
            result = run(_dispatch, actual)
        for value, target in zip(result, expected):
            _close(value, target)
        torch.autograd.backward(result, [v.to(flag_gems.device) for v in upstream])
        for value, target in zip(actual, ref):
            if target.grad is None:
                assert value.grad is None
            else:
                _close(value.grad, target.grad)

    @pytest.mark.mkldnn_rnn_layer
    def test_mkldnn_rnn_layer_frozen_weights_backward_inside_use_gems():
        ref = _inputs()
        args = [v.to(flag_gems.device) for v in ref]
        ref[0].requires_grad_()
        args[0].requires_grad_()
        expected = _reference(ref, True, True)[0]
        dy = torch.ones_like(expected)
        expected.backward(dy)
        dy = dy.to(flag_gems.device)
        with flag_gems.use_gems():
            y, _, _ = _dispatch(args, reverse=True)
            y.backward(dy)
        _close(args[0].grad, ref[0].grad)
        assert all(v.grad is None for v in args[1:])

    @pytest.mark.mkldnn_rnn_layer
    @pytest.mark.parametrize("reverse", [False, True])
    def test_mkldnn_rnn_layer_empty_sequence(reverse):
        args = [v.to(flag_gems.device).requires_grad_() for v in _inputs(seq_len=0)]
        with flag_gems.use_gems():
            y, h, c = _dispatch(args, reverse)
        assert y.shape == (0, 2, 8)
        torch.testing.assert_close(h, args[5])
        torch.testing.assert_close(c, args[6])
        dh, dc = torch.randn_like(h), torch.randn_like(c)
        torch.autograd.backward((y, h, c), (torch.empty_like(y), dh, dc))
        for value in args[:5]:
            torch.testing.assert_close(value.grad, torch.zeros_like(value))
        torch.testing.assert_close(args[5].grad, dh)
        torch.testing.assert_close(args[6].grad, dc)

    @pytest.mark.mkldnn_rnn_layer
    def test_mkldnn_rnn_layer_rejects_batch_first():
        args = [v.to(flag_gems.device) for v in _inputs()]
        with (
            flag_gems.use_gems(),
            pytest.raises(NotImplementedError, match="batch_first"),
        ):
            _dispatch(args, batch_first=True)
