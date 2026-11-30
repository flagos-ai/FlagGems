#include "src/iluvatar/flash_attention/fa_kernel.h"
#include "flag_gems/perf_trace.hpp"
#include <cstdio>
#include <cmath>

int main() {
    flag_gems::perf::TraceConfig cfg;
    cfg.capacity = 1024;
    cfg.sample_rate = 1.0f;
    cfg.alert_threshold_us = 3000.0;
    cfg.alert_cb = [](const flag_gems::perf::PerfMeta& m, double th) {
        printf("[ALERT] FA kernel %s over threshold %.2f us, lat=%.2f us\n",
               m.kernel_name, th, m.latency_us);
    };
    cfg.auto_dump_path = "fa_perf.csv";
    FLAGGEMS_PERF_TRACE_INIT(cfg);

#if defined(FLAG_GEMS_ILUVATAR)
    biStream_t stream = nullptr;
    biStreamCreate(&stream);
#else
    void* stream = nullptr;
#endif

    int64_t B = 2;
    int64_t Sq = 1024;
    int64_t Skv = 1024;
    int64_t Hq = 12;
    int64_t Hkv = 12;
    int64_t D = 128;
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

    for(int i=0;i<8;i++) {
        flag_gems::iluvatar::flash_attention_fwd(out, q, k, v, lse,
            B, Sq, Skv, D, Hq, Hkv, scale, causal, stream);

        flag_gems::iluvatar::flash_attention_bwd(dout, q, k, v, out, lse,
            dq, dk, dv,
            B, Sq, Skv, D, Hq, Hkv, scale, causal, stream);
    }

    FLAGGEMS_PERF_TRACE_PRINT();

#if defined(FLAG_GEMS_ILUVATAR)
    biStreamDestroy(stream);
#endif
    return 0;
}
