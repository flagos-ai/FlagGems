#include "flag_gems/ops/flash_attention.h"
#include "flag_gems/perf_trace.hpp"
#include <cstdio>
#include <cmath>
#include <chrono>

int main() {
    flag_gems::perf::TraceConfig cfg;
    cfg.capacity = 1024;
    cfg.sample_rate = 1.0f;
    cfg.alert_threshold_us = 3000.0;
    cfg.alert_cb = [](const flag_gems::perf::PerfMeta& m, double th) {
        printf("[ALERT] FA kernel %s over threshold %.2f us, lat=%.2f us\n",
               m.kernel_name, th, m.latency_us);
    };
    cfg.auto_dump_path = "fa_ops_perf.csv";
    FLAGGEMS_PERF_TRACE_INIT(cfg);

    flag_gems::ops::Stream stream;

    int64_t B = 2;
    int64_t Sq = 1024;
    int64_t Skv = 1024;
    int64_t D = 128;
    int64_t Hq = 12;
    int64_t Hkv = 12;
    float scale = 1.0f / sqrtf((float)D);
    bool causal = true;

    void* out = nullptr;
    const void* q = nullptr;
    const void* k = nullptr;
    const void* v = nullptr;
    const void* lse = nullptr;
    const void* dout = nullptr;
    void* dq = nullptr;
    void* dk = nullptr;
    void* dv = nullptr;

    using clock = std::chrono::high_resolution_clock;
    for (int i = 0; i < 8; ++i) {
        auto t0 = clock::now();
        flag_gems::ops::flash_attention_fwd(
            out, q, k, v, lse,
            B, Sq, Skv, D, Hq, Hkv,
            scale, causal, stream
        );
        auto t1 = clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        printf("fwd iter %d: %.3f us\n", i, us);
    }

    for (int i = 0; i < 8; ++i) {
        auto t0 = clock::now();
        flag_gems::ops::flash_attention_bwd(
            dout, q, k, v, out, lse,
            dq, dk, dv,
            B, Sq, Skv, D, Hq, Hkv,
            scale, causal, stream
        );
        auto t1 = clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        printf("bwd iter %d: %.3f us\n", i, us);
    }

    FLAGGEMS_PERF_TRACE_PRINT();
    return 0;
}
