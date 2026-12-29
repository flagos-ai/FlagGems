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

"""Compare public Hygon MM/MV entry points with ATen on identical graph inputs."""

import argparse
import csv
import statistics
import sys

import torch

import flag_gems
from benchmark.gemm_shapes import accuracy_cases


def _cases(suite):
    if suite == "catalog":
        for m, n, k, nt in accuracy_cases("mm"):
            yield "mm", m, n, k, "NT" if nt else "NN"
        for m, k, col in accuracy_cases("mv"):
            yield "mv", m, 1, k, "column" if col else "row"
    elif suite == "regression":
        for m, k in [
            (1, 32),
            (7, 33),
            (31, 65),
            (160, 1024),
            (257, 96),
            (1023, 255),
            (5333, 71),
        ]:
            for op in ("mm", "mm_out"):
                yield op, m, m, k, "gram"
        yield "mm", 128, 256, 256, "broadcast"
        yield "mm_out", 4096, 4096, 3328, "NT"
    else:
        for m, n, k in [
            (17, 95, 513),
            (47, 384, 1536),
            (72, 129, 3073),
            (128, 1024, 512),
            (96, 1152, 1536),
            (192, 2048, 640),
            (160, 2048, 1024),
            (128, 768, 1280),
        ]:
            for layout in ("NN", "NT"):
                yield "mm", m, n, k, layout
        for m, k in [(300, 1536), (157, 2053), (97, 3967), (1024, 3584)]:
            for layout in ("row", "column"):
                yield "mv", m, 1, k, layout


def _inputs(op, m, n, k, layout, dtype):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype)

    if op == "mv":
        return (rand(k, m).t() if layout == "column" else rand(m, k)), rand(k)
    if layout == "gram":
        a = rand(k, m).t()
        return a, a.t()
    if layout == "broadcast":
        return rand().expand(m, k), rand(k, n)
    return rand(m, k), (rand(n, k).t() if layout == "NT" else rand(k, n))


def _measure(case, dtype):
    op, m, n, k, layout = case
    a, b = _inputs(*case, dtype)
    if op == "mm_out":
        native_out = torch.empty((m, n), device=a.device, dtype=dtype)
        gems_out = torch.empty_like(native_out)

        def native():
            return torch.mm(a, b, out=native_out)

        def gems():
            return flag_gems.mm_out(a, b, out=gems_out)

    else:

        def native():
            return getattr(torch, op)(a, b)

        def gems():
            return getattr(flag_gems, op)(a, b)

    reps = 8 if m * n > 2**20 else 48
    graphs = []
    for call in (native, gems):
        for _ in range(5):
            call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(reps):
                output = call()
        graphs.append((graph, output))

    # Mutate an input after capture to catch stale addresses and stale outputs.
    b.normal_()
    for graph, _ in graphs:
        graph.replay()
    reference = torch.mv if op == "mv" else torch.mm
    expected = reference(a.float(), b.float())
    flag_gems.testing.assert_close(graphs[1][1], expected, dtype, reduce_dim=k)
    for graph, _ in graphs:
        graph.replay()
    events = [[], []]
    for i in range(12):
        for index in ((0, 1) if i % 2 else (1, 0)):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[index][0].replay()
            stop.record()
            events[index].append((start, stop))
    torch.cuda.synchronize()
    return [
        statistics.median(
            start.elapsed_time(stop) * 1000 / reps for start, stop in pairs
        )
        for pairs in events
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["catalog", "regression", "extra"], default="catalog"
    )
    args = parser.parse_args()
    assert flag_gems.vendor_name == "hygon" and torch.cuda.device_count() == 1
    torch.manual_seed(123)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["op", "m", "n", "k", "layout", "dtype", "torch_us", "gems_us", "speedup"]
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.bfloat16, torch.float16):
            for case in _cases(args.suite):
                if case[0] == "mm_out" and case[-1] == "NT" and dtype != torch.bfloat16:
                    continue
                native, gems = _measure(case, dtype)
                writer.writerow(
                    [
                        *case,
                        str(dtype).split(".")[-1],
                        round(native, 4),
                        round(gems, 4),
                        round(native / gems, 5),
                    ]
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
