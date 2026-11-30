#include "flag_gems/perf_trace.hpp"
#include <cstdio>

int main() {
    flag_gems::perf::TraceConfig cfg;
    cfg.capacity = 1024;
    cfg.sample_rate = 1.0f;
    cfg.alert_threshold_us = 1500.0;
    cfg.alert_cb = [](const flag_gems::perf::PerfMeta& m, double th) {
        printf("[ALERT] kernel %s over threshold %.2f us, lat=%.2f us\n",
               m.kernel_name, th, m.latency_us);
    };
    cfg.auto_dump_path = "ilu_perf.csv";
    FLAGGEMS_PERF_TRACE_INIT(cfg);

    biStream_t stream;
    biStreamCreate(&stream);

    // 模拟Attention kernel
    for(int i=0;i<10;i++){
        FLAGGEMS_PERF_TRACE_RANGE_BW("iluvatar_flash_attention", stream, 2, 1024, 1024,
                                     2*1024*1024*4ULL, 2*1024*1024*4ULL);
        // 模拟kernel耗时
        biSleepUs(300 + i*100);
    }

    FLAGGEMS_PERF_TRACE_PRINT();
    biStreamDestroy(stream);
    return 0;
}
