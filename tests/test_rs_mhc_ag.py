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

"""Multi-GPU test of the fused RS + mhc_post + pre-norm GEMM + mhc_pre(norm) + AG.
Needs torchrun:

    torchrun --nproc_per_node 8 tests/test_rs_mhc_ag.py [--bench] [--ring810e]

  6.1 d through the ring, bit exact vs a hop-by-hop bf16 model of the ring
  6.2 column order of the GEMM (one-hot fn on column-coded residuals)
  6.3 fixed d: every stage vs an fp32 torch reference and vs sglang (if importable)
  6.4 end to end vs pccl all_reduce + sglang mhc_post + mhc_pre (if sglang importable)
  6.5 --bench: A pccl AR + full sglang mHC, B pccl RS + local sglang mHC + pccl AG,
      C the ring alone (d), D the fused kernel
"""

import argparse
import os
import statistics

import pytest
import torch
import torch.distributed as dist

try:
    from flag_gems.fused.fused_rs_mhc_prenorm_big_ag import (
        fused_rs_mhc_prenorm_big_ag,
        ppu810e_8gpu_rings,
    )
    from flag_gems.fused.fused_rs_norm_ag import ppu810e_rings, row_range
except ImportError:  # run against an installed flag_gems without these files
    import importlib.util
    import sys

    _dir = os.path.join(os.path.dirname(__file__), "..", "src", "flag_gems", "fused")
    for _name in ("fused_rs_norm_ag", "fused_rs_mhc_prenorm_big_ag"):
        _spec = importlib.util.spec_from_file_location(f"flag_gems.fused.{_name}", os.path.join(_dir, f"{_name}.py"))
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[f"flag_gems.fused.{_name}"] = _mod
        _spec.loader.exec_module(_mod)
    fused_rs_mhc_prenorm_big_ag = sys.modules["flag_gems.fused.fused_rs_mhc_prenorm_big_ag"].fused_rs_mhc_prenorm_big_ag
    ppu810e_8gpu_rings = sys.modules["flag_gems.fused.fused_rs_mhc_prenorm_big_ag"].ppu810e_8gpu_rings
    ppu810e_rings = sys.modules["flag_gems.fused.fused_rs_norm_ag"].ppu810e_rings
    row_range = sys.modules["flag_gems.fused.fused_rs_norm_ag"].row_range

H = 4096
K = 4 * H
RMS_EPS = PRE_EPS = SK_EPS = NORM_EPS = 1e-6
POST_MULT = 2.0
REPEAT = 20
MAX_TOKENS = 8192
TOKENS = (1, 7, 1024, 2269, 7649, 8192)

# tolerances of the approximate checks: (atol, rtol)
TOL = {
    "mix": (2e-2, 1e-2),
    "sq": (1e-2, 1e-4),
    "post": (1e-2, 1e-2),
    "comb": (1e-2, 1e-2),
    "res": (2e-2, 1.6e-2),
    "y": (2e-2, 1.6e-2),
}

ARGS = [RMS_EPS, PRE_EPS, SK_EPS, POST_MULT, REPEAT, NORM_EPS]


# ---------------------------------------------------------------- inputs / references


def _gen(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def make_x(seed, rank, T, device):
    return torch.randn(T, H, generator=_gen(seed * 1000 + rank, device), device=device).bfloat16()


def make_state(seed, T, device):
    """Full-T state, the same on every rank. Streams differ in scale, comb is not symmetric."""
    g = _gen(seed, device)
    scale4 = torch.tensor([1.0, 2.0, 0.5, 3.0], device=device)
    res = (torch.randn(T, 4, H, generator=g, device=device) * scale4[None, :, None]).bfloat16()
    post = torch.rand(T, 4, generator=g, device=device) * 2
    comb = torch.rand(T, 4, 4, generator=g, device=device)
    comb[:, 0, 1] += 1.0  # comb[i=0, j=1] != comb[1, 0]
    fn = torch.randn(24, K, generator=g, device=device) * 1e-2
    hc_scale = torch.tensor([0.5, 0.7, 0.9], device=device)
    hc_base = torch.randn(24, generator=g, device=device) * 0.1
    w = (1 + 0.1 * torch.randn(H, generator=g, device=device)).bfloat16()
    return dict(res=res, post=post, comb=comb, fn=fn, scale=hc_scale, base=hc_base, w=w)


def ref_ring_d(xs, comm, T):
    """d as the ring computes it: start with the successor of the owner, add hop by hop with
    a bf16 rounding after every add, the owner adds last. Rows follow the kernel's tiles."""
    W = len(xs)
    chunk = (T + W - 1) // W
    _, bm, _, _ = comm.tile_config(T)
    nchan, G = comm.launch_shape(T)
    order = comm.order.tolist()
    d = torch.empty(T, H, dtype=torch.bfloat16, device=xs[0].device)
    for k in range(W):
        b, e = row_range(T, W, k)
        if e <= b:
            continue
        lr = torch.arange(e - b, device=d.device)
        chan = (lr // bm % G) % nchan
        for c in range(nchan):
            rows = (lr[chan == c] + b).tolist()
            if not rows:
                continue
            ring = order[c]
            q = ring.index(k)
            acc = xs[ring[(q + 1) % W]][rows].float()
            for m in range(2, W):
                acc = (acc + xs[ring[(q + m) % W]][rows].float()).bfloat16().float()
            d[rows] = (acc + xs[k][rows].float()).bfloat16()
    assert chunk > 0
    return d


def ref_mhc(d, s):
    """fp32 torch reference of mhc_post + mhc_pre(norm), roundings as in sglang."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    res = s["res"].float()
    new = (s["post"][:, :, None] * d.float()[:, None, :] + torch.einsum("tij,tih->tjh", s["comb"], res)).bfloat16()
    nf = new.float().flatten(1)
    mix = nf @ s["fn"].T
    sq = (nf * nf).sum(1)
    m = mix * torch.rsqrt(sq / K + RMS_EPS)[:, None]
    sc, bs = s["scale"], s["base"]
    pre = torch.sigmoid(m[:, :4] * sc[0] + bs[:4]) + PRE_EPS
    post = torch.sigmoid(m[:, 4:8] * sc[1] + bs[4:8]) * POST_MULT
    cm = (m[:, 8:] * sc[2] + bs[8:]).view(-1, 4, 4)
    cm = cm.softmax(-1) + SK_EPS
    cm = cm / (cm.sum(1, keepdim=True) + SK_EPS)
    for _ in range(REPEAT - 1):
        cm = cm / (cm.sum(2, keepdim=True) + SK_EPS)
        cm = cm / (cm.sum(1, keepdim=True) + SK_EPS)
    z = (pre[:, :, None] * new.float()).sum(1)
    inv = torch.rsqrt((z * z).mean(-1) + NORM_EPS)
    y = (z.bfloat16().float() * inv[:, None] * s["w"].float()).bfloat16()
    torch.backends.cuda.matmul.allow_tf32 = old
    return dict(res=new, post=post, comb=cm, y=y, mix=mix, sq=sq)


_SGL = "unset"


def sglang_mhc():
    """sglang's mhc module and the deep_gemm pre-norm GEMM, or None."""
    global _SGL
    if _SGL == "unset":
        os.environ.setdefault("SGLANG_PLUGINS", "none")
        try:
            import types

            from sglang.srt import server_args
            from sglang.srt.layers import mhc
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

            try:
                server_args.get_global_server_args()
            except ValueError:
                server_args.set_global_server_args_for_scheduler(
                    types.SimpleNamespace(
                        enable_dsa_prefill_context_parallel=False,
                        dsa_prefill_cp_mode="round-robin-split",
                    )
                )

            _SGL = (mhc, tf32_hc_prenorm_gemm)
        except Exception as e:  # noqa: BLE001
            print(f"sglang not importable, sglang checks skipped: {type(e).__name__}: {e}")
            _SGL = None
    return _SGL


def sgl_mhc(d, s):
    mhc, gemm = sglang_mhc()
    new = mhc.mhc_post(d, s["res"], s["post"].unsqueeze(-1), s["comb"])
    post, comb, y = mhc.mhc_pre(
        new, s["fn"], s["scale"], s["base"], RMS_EPS, PRE_EPS, SK_EPS, POST_MULT, REPEAT,
        norm_weight=s["w"], norm_eps=NORM_EPS,
    )
    T = d.shape[0]
    mix = torch.zeros(1, T, 24, device=d.device)
    sq = torch.zeros(1, T, device=d.device)
    gemm(new.view(T, K), s["fn"], mix, sq, 1)
    return dict(res=new, post=post.view(T, 4), comb=comb, y=y, mix=mix[0], sq=sq[0])


def rows_of(s, b, e):
    out = {k: v for k, v in s.items()}
    for k in ("res", "post", "comb"):
        out[k] = s[k][b:e].clone()  # the kernel updates these in place
    return out


def run_fused(comm, x, s, dump=False):
    """Returns the kernel outputs: y [T, H] and this rank's res / post / comb (/ mix, sq)."""
    T = x.shape[0]
    b, e = comm.row_range(T)
    loc = rows_of(s, b, e)
    dbuf = torch.zeros(e - b, 25, device=x.device) if dump else None
    y = comm(x, loc["res"], loc["post"], loc["comb"], s["fn"], s["scale"], s["base"], s["w"], *ARGS, dump=dbuf)
    out = dict(y=y, res=loc["res"], post=loc["post"], comb=loc["comb"])
    if dump:
        out["mix"], out["sq"] = dbuf[:, :24], dbuf[:, 24]
    return out


# ---------------------------------------------------------------- comparison bookkeeping


class Report:
    """Per (check, name): elements over tolerance, non-finite, max abs diff; summed over ranks."""

    def __init__(self, device):
        self.rows = []
        self.device = device

    def add(self, check, name, got, ref, tol=None):
        g, r = got.float(), ref.float()
        diff = (g - r).abs()
        if tol is None:  # bit exact
            bad = (got != ref).sum()
        else:
            atol, rtol = tol
            bad = (diff > atol + rtol * r.abs()).sum()
        nonfin = (~torch.isfinite(g)).sum()
        mx = diff.max() if diff.numel() else torch.zeros((), device=self.device)
        self.rows.append([check, name, "exact" if tol is None else f"{tol[0]:g}/{tol[1]:g}", bad, nonfin, mx])

    def flush(self, rank):
        if not self.rows:
            return True
        t = torch.stack([torch.stack([r[3].float(), r[4].float(), r[5].float()]) for r in self.rows])
        cnt, mx = t[:, :2].contiguous(), t[:, 2].contiguous()
        dist.all_reduce(cnt)
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        ok = True
        if rank == 0:
            print(f"{'check':<28} {'name':<6} {'tol':<14} {'bad':>9} {'nonfin':>7} {'max|diff|':>11}")
        for i, r in enumerate(self.rows):
            bad, nonfin = int(cnt[i, 0]), int(cnt[i, 1])
            info = r[0].endswith("[info]")
            ok &= info or (bad == 0 and nonfin == 0)
            if rank == 0:
                flag = "" if info or (bad == 0 and nonfin == 0) else "  <-- FAIL"
                print(f"{r[0]:<28} {r[1]:<6} {r[2]:<14} {bad:>9} {nonfin:>7} {float(mx[i]):>11.3e}{flag}")
        self.rows = []
        return ok


def same_on_all_ranks(t):
    ref = t.clone()
    dist.broadcast(ref, 0)
    return ref


# ---------------------------------------------------------------- checks


def check_d(comm, rep, rank, W, device):
    """6.1: d through the ring == the hop-by-hop bf16 model, bit for bit."""
    for i, T in enumerate(TOKENS + TOKENS[::-1]):  # repeated calls, alternating T
        x = make_x(100 + i, rank, T, device)
        xs = [torch.empty_like(x) for _ in range(W)]
        dist.all_gather(xs, x)
        d = comm.ring_d(x)
        rep.add(f"6.1 d T={T}", "d", d, ref_ring_d(xs, comm, T))
        hp = torch.stack(xs).float().sum(0).bfloat16()
        rep.add(f"6.1 d T={T} vs fp32 [info]", "d", d, hp, (0.0, 0.0))
        rep.add(f"6.1 d T={T} ranks agree", "d", d, same_on_all_ranks(d))


def check_layout(comm, rep, rank, W, device):
    """6.2: post = 0 and comb = I make new == res; res holds a code of its flat column, fn
    picks one column per output: the raw mix must be exactly that code."""
    T = 64 * W
    probes = [0, 1, 7, 8, 255, 256, 511, 512, 4095, 4096, 4097, 8191, 8192, 8193,
              12287, 12288, 16383, 3, 1000, 5000, 9000, 13000, 2047, 14335]
    k = torch.arange(K, device=device)
    for code in (k % 128, k // 128):
        s = make_state(7, T, device)
        s["res"] = code.view(1, 4, H).expand(T, 4, H).bfloat16().contiguous()
        s["post"] = torch.zeros(T, 4, device=device)
        s["comb"] = torch.eye(4, device=device).expand(T, 4, 4).contiguous()
        s["fn"] = torch.zeros(24, K, device=device)
        s["fn"][torch.arange(24), torch.tensor(probes, device=device)] = 1.0
        x = make_x(5, rank, T, device)
        out = run_fused(comm, x, s, dump=True)
        Tl = out["mix"].shape[0]
        want = code[torch.tensor(probes, device=device)].float().expand(Tl, 24)
        b, e = comm.row_range(T)
        rep.add("6.2 layout", "res", out["res"], s["res"][b:e])
        rep.add("6.2 layout", "mix", out["mix"], want)


def check_fixed_d(comm, rep, rank, W, device):
    """6.3: rank 0 sends d, the others zeros, so the ring delivers d exactly; every stage
    vs the fp32 reference and vs sglang."""
    for i, T in enumerate(TOKENS):
        s = make_state(200 + i, T, device)
        d = torch.randn(T, H, generator=_gen(300 + i, device), device=device).bfloat16()
        x = d.clone() if rank == 0 else torch.zeros_like(d)
        out = run_fused(comm, x, s, dump=True)
        b, e = comm.row_range(T)
        ref = ref_mhc(d, s)
        tag = f"6.3 T={T} vs fp32"
        for name in ("mix", "sq", "post", "comb", "res"):
            rep.add(tag, name, out[name], ref[name][b:e], TOL[name])
        rep.add(tag, "y", out["y"], ref["y"], TOL["y"])
        rep.add(f"6.3 T={T} ranks agree", "y", out["y"], same_on_all_ranks(out["y"]))
        if sglang_mhc():
            sg = sgl_mhc(d, s)
            tag = f"6.3 T={T} vs sglang"
            for name in ("mix", "sq", "post", "comb", "res"):
                rep.add(tag, name, out[name], sg[name][b:e], TOL[name])
            rep.add(tag, "y", out["y"], sg["y"], TOL["y"])


def check_e2e(comm, rep, rank, W, device):
    """6.4: pccl all_reduce + sglang mhc_post + mhc_pre(norm) on the full T."""
    if not sglang_mhc():
        return
    for i, T in enumerate(TOKENS):
        s = make_state(400 + i, T, device)
        x = make_x(500 + i, rank, T, device)
        d = x.clone()
        dist.all_reduce(d)
        sg = sgl_mhc(d, s)
        out = run_fused(comm, x, s)
        b, e = comm.row_range(T)
        tag = f"6.4 T={T} vs pccl+sglang"
        for name in ("post", "comb", "res"):
            rep.add(tag, name, out[name], sg[name][b:e], TOL[name])
        rep.add(tag, "y", out["y"], sg["y"], TOL["y"])


# ---------------------------------------------------------------- bench


def _time(fn, reset, iters, warmup, device):
    """Per-iteration device time of fn, max over ranks; reset() runs outside the window."""
    times = []
    for it in range(warmup + iters):
        reset()
        torch.cuda.synchronize(device)
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize(device)
        if it >= warmup:
            times.append(a.elapsed_time(b) * 1e3)
    t = torch.tensor(times, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    t = sorted(t.tolist())
    return statistics.median(t), t[len(t) // 10], t[-1 - len(t) // 10]


def bench(comm, rank, W, device, T=MAX_TOKENS, iters=20, warmup=5):
    mhc, _ = sglang_mhc() or (None, None)
    s = make_state(900, T, device)
    x = make_x(901, rank, T, device)
    b, e = comm.row_range(T)
    loc = rows_of(s, b, e)
    keep = {k: loc[k].clone() for k in ("res", "post", "comb")}
    noop = lambda: None  # noqa: E731

    def reset():
        for k in keep:
            loc[k].copy_(keep[k])

    res = {}
    if mhc is not None:
        def run_a():
            d = x.clone()
            dist.all_reduce(d)
            new = mhc.mhc_post(d, s["res"], s["post"].unsqueeze(-1), s["comb"])
            mhc.mhc_pre(new, s["fn"], s["scale"], s["base"], RMS_EPS, PRE_EPS, SK_EPS, POST_MULT,
                        REPEAT, norm_weight=s["w"], norm_eps=NORM_EPS)

        d_loc = torch.empty(e - b, H, dtype=torch.bfloat16, device=device)
        y_full = torch.empty(T, H, dtype=torch.bfloat16, device=device)

        def run_rs():
            dist.reduce_scatter_tensor(d_loc, x)

        def run_b():
            run_rs()
            new = mhc.mhc_post(d_loc, loc["res"], loc["post"].unsqueeze(-1), loc["comb"])
            _, _, y = mhc.mhc_pre(new, s["fn"], s["scale"], s["base"], RMS_EPS, PRE_EPS, SK_EPS,
                                  POST_MULT, REPEAT, norm_weight=s["w"], norm_eps=NORM_EPS)
            dist.all_gather_into_tensor(y_full, y)

        def run_ag():
            dist.all_gather_into_tensor(y_full, d_loc)

        res["A pccl AR + sglang (T rows)"] = _time(run_a, noop, iters, warmup, device)
        res["B pccl RS + sglang (Tl) + AG"] = _time(run_b, reset, iters, warmup, device)
        res["  B: pccl RS"] = _time(run_rs, noop, iters, warmup, device)
        res["  B: pccl AG"] = _time(run_ag, noop, iters, warmup, device)
    out = torch.empty_like(x)
    res["C triton ring RS + AG (d)"] = _time(lambda: comm.ring_d(x, out), noop, iters, warmup, device)
    y = torch.empty_like(x)

    def run_d():
        comm(x, loc["res"], loc["post"], loc["comb"], s["fn"], s["scale"], s["base"], s["w"], *ARGS, out=y)

    res["D fused kernel"] = _time(run_d, reset, iters, warmup, device)
    errs = comm.errors()
    if rank == 0:
        sp, bm, wp, _ = comm.tile_config(T)
        nt = (H // 8) // (wp * 32)
        nchan, G = comm.launch_shape(T)
        print(f"\nbench T={T} H={H} W={W} SPLITS={sp} BM={bm} BK={comm.block_k} "
              f"stages={comm.gemm_stages} warps={wp} NT={nt} "
              f"grid={G} channels={nchan} rings={len(comm.rings)} timeouts={errs}")
        print(f"{'path':<32} {'median us':>10} {'p10':>9} {'p90':>9}")
        for k, (med, lo, hi) in res.items():
            print(f"{k:<32} {med:>10.1f} {lo:>9.1f} {hi:>9.1f}")


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--torch-ref-only", action="store_true", help="run without SGLang model/server setup")
    ap.add_argument("--ring810e", action="store_true", help="pccl's 810E rings instead of identity")
    ap.add_argument("--only", default="", help="comma list of 6.1,6.2,6.3,6.4")
    ap.add_argument("--block-m", type=int, default=None, help="override owner block_m")
    ap.add_argument("--block-k", type=int, default=32)
    ap.add_argument("--gemm-stages", type=int, default=4)
    ap.add_argument("--splits", type=int, default=None, help="override owner split-K count")
    ap.add_argument("--max-groups", type=int, default=None)
    ap.add_argument("--num-warps", type=int, default=None)
    ap.add_argument("--bench-t", type=int, default=MAX_TOKENS, help="token count for --bench")
    args = ap.parse_args()
    if args.torch_ref_only:
        global _SGL
        _SGL = None

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    rank, W = dist.get_rank(), dist.get_world_size()
    cpu = dist.new_group(backend="gloo")
    rings = None
    if args.ring810e:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        phys = [int(v) for v in vis.split(",")][:W] if vis else list(range(W))
        rings = ppu810e_8gpu_rings(phys) if set(phys) == set(range(8)) else ppu810e_rings(phys)
    comm = fused_rs_mhc_prenorm_big_ag(
        dist.group.WORLD, device, MAX_TOKENS, H, cpu_group=cpu, rings=rings,
        block_m=args.block_m, block_k=args.block_k, gemm_stages=args.gemm_stages,
        max_groups=args.max_groups, num_warps=args.num_warps, splits=args.splits,
    )
    rep = Report(device)
    checks = [("6.1", check_d), ("6.2", check_layout), ("6.3", check_fixed_d), ("6.4", check_e2e)]
    only = {c for c in args.only.split(",") if c}
    ok = True
    for name, fn in checks:
        if only and name not in only:
            continue
        fn(comm, rep, rank, W, device)
        torch.cuda.synchronize(device)
        ok &= rep.flush(rank)
    timeouts = comm.errors()
    ok &= timeouts == 0
    if rank == 0:
        print(f"timeouts {timeouts}; {'PASS' if ok else 'FAIL'}")
    if args.bench:
        bench(comm, rank, W, device, T=args.bench_t)
    comm.close()
    dist.destroy_process_group()
    return ok


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="needs torchrun")
def test_rs_mhc_ag():
    assert main()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
