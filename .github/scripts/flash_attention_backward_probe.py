# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
import os
import subprocess
import sys
import traceback
from importlib import metadata
from pathlib import Path

import torch
import triton

import flag_gems as fg

OP = "flash_attention_backward"
ROOT = Path.cwd()
device = getattr(torch, fg.device)
op = fg.flash_attention_backward


def record(**data):
    print(json.dumps(data, default=str), flush=True)


def fingerprint():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    vendor = os.environ["VENDOR"]
    name = device.get_device_name(0)
    record(
        sha=sha,
        name=name,
        op=op.__module__,
        path=fg.__file__,
        route=inspect.getfile(op),
        python=sys.version,
        torch=torch.__version__,
        compiler=triton.__file__,
        triton=triton.__version__,
        flagtree=metadata.version(os.environ["TREE_PACKAGE"]),
        forward=torch.ops.aten._flash_attention_forward.default._schema,
        backward=torch.ops.aten._flash_attention_backward.default._schema,
    )
    assert sha == os.environ["EXPECTED_SHA"]
    assert fg.vendor_name == vendor and os.environ["MODEL"] in name
    assert Path(fg.__file__).resolve().is_relative_to(ROOT / "src")
    assert Path(inspect.getfile(op)).resolve().is_relative_to(ROOT / "src")
    assert Path(triton.__file__).resolve().is_relative_to(Path(os.environ["TREE_DIR"]))
    if sha == os.environ["CANDIDATE"]:
        expected = ROOT / "src/flag_gems/runtime/backend" / f"_{vendor}" / "ops"
        assert Path(inspect.getfile(op)).resolve() == expected / f"{OP}.py"


def philox_keep(sq, sk, sequence, seed, p):
    # Independent integer implementation for the CPU reference only.
    import numpy as np

    m, n = np.ogrid[:sq, :sk]
    position = (m // 16 * 16 + m % 4) * sk + n
    word = (1 << 32) - 1
    a = np.full_like(position, sequence & word, dtype=np.uint64)
    b = np.full_like(a, sequence >> 32)
    c = position.astype(np.uint64)
    d = np.zeros_like(a)
    for i in range(7):
        hi, lo = np.divmod(a * 0xD2511F53, np.uint64(1 << 32))
        high, low = np.divmod(c * 0xCD9E8D57, np.uint64(1 << 32))
        a, b, c, d = (
            high ^ b ^ ((seed + i * 0x9E3779B9) & word),
            low,
            hi ^ d ^ (((seed >> 32) + i * 0xBB67AE85) & word),
            lo,
        )
    rnd = np.choose((m // 4) % 4, [a, b, c, d]).astype(np.float32)
    return torch.from_numpy(rnd > p * (1 << 32)).double() / (1 - p)


def reference(test, config, args):
    import math

    from benchmark.test_flash_attention_backward import _ix_local_dropout_mask

    _, ql, kl, heads, kv_heads, dim, p, causal, left, right = config
    do, q, k, v, out, lse = args[:6]
    lse = -lse.cpu().double() * math.log(2)
    if not p:
        return test._flash_bwd_cpu_oracle(
            q,
            k,
            v,
            do,
            ql,
            kl,
            scale=dim**-0.5,
            causal=causal,
            left=left,
            right=right,
            saved_out=out,
            saved_lse=lse,
        )[2]
    seed, offset = (int(t.item()) for t in args[12:14])
    do, q, k, v, out = (t.detach().cpu().double() for t in args[:5])
    dq, dk, dv = (torch.zeros_like(t) for t in (q, k, v))
    start_q = start_k = 0
    for batch, (sq, sk) in enumerate(zip(ql, kl)):
        valid = test._attention_mask(sq, sk, causal, False, left, right)
        i, j = slice(start_q, start_q + sq), slice(start_k, start_k + sk)
        device_mask = torch.empty(
            (heads, sq, sk), device=fg.device, dtype=torch.float32
        )
        _ix_local_dropout_mask[(heads, triton.cdiv(sq, 32), triton.cdiv(sk, 32))](
            args[12], args[13], device_mask, batch, sq, sk, heads, p, 1.0 / (1.0 - p)
        )
        actual = device_mask.cpu()
        for h in range(heads):
            g = h // (heads // kv_heads)
            mask = philox_keep(sq, sk, offset + batch * heads + h, seed, p)
            assert torch.equal(actual[h], mask.float()), (batch, h)
            scores = q[i, h] @ k[j, g].T / math.sqrt(dim)
            prob = torch.exp(scores - lse[h, i, None]).masked_fill(~valid, 0)
            delta = (do[i, h] * out[i, h]).sum(1, keepdim=True)
            ds = prob * ((do[i, h] @ v[j, g].T) * mask - delta) / math.sqrt(dim)
            dq[i, h] = ds @ k[j, g]
            dk[j, g] += ds.T @ q[i, h]
            dv[j, g] += (prob * mask).T @ do[i, h]
        record(batch=batch, mask_equal=True, elements=actual.numel())
        start_q += sq
        start_k += sk
    return dq, dk, dv


def local_cases():
    from benchmark import test_flash_attention_backward as bench
    from benchmark.conftest import BenchConfig
    from tests import test_flash_attention_backward as test

    # Standalone probes run outside the pytest_configure hook.
    bench.base.Config = BenchConfig()
    torch.set_num_threads(1)
    saved = bench._flash_backward_saved_forward

    def checked(*args, **kwargs):
        try:
            return test._flash_bwd_checked_call(saved, args, kwargs)
        except RuntimeError as exc:
            if not str(exc).startswith("Ixattnbkd error,"):
                raise
            record(rejected=str(exc), inputs_unchanged=True)
            raise

    bench._flash_backward_saved_forward = checked
    errors = 0
    for family in ("varlen-p0", "varlen-dropout"):
        config = bench._FLASH_BWD_NATIVE_FAMILIES[family][1]
        for dtype in (torch.float16, torch.bfloat16):
            try:
                torch.manual_seed(20261020)
                source = bench.flash_attention_backward_native_family_input_fn(
                    config, dtype, fg.device
                )
                try:
                    *args, kw = next(source)
                    assert bench.base.Config.skip_native
                    assert "IxAttn" in bench.base.Config.native_baseline_skip_reason
                    got = test._flash_bwd_checked_call(op, args, kw)
                    expected = reference(test, config, args)
                    record(
                        family=family,
                        dtype=dtype,
                        inputs_unchanged=True,
                        errors=[
                            (a.cpu().double() - b).abs().max().item()
                            for a, b in zip(got, expected)
                        ],
                    )
                    test._assert_flash_gradients(got, expected, args[1:4], dtype)
                    record(passed=family, dtype=dtype)
                finally:
                    source.close()
            except Exception:
                errors += 1
                traceback.print_exc()
    return int(bool(errors))


if __name__ == "__main__":
    fingerprint()
    sys.exit(local_cases())
