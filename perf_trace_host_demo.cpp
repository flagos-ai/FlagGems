#include "flag_gems/perf_trace.hpp"
#include <cstdio>
#include <unistd.h>

int main() {
    flag_gems::perf::TraceConfig cfg;
    cfg.capacity = 1024;
    cfg.sample_rate = 1.0f;
    cfg.alert_threshold_us = 800.0;
    cfg.alert_cb = [](const flag_gems::perf::PerfMeta& m, double th) {
        printf("[ALERT] kernel %s over threshold %.2f us, lat=%.2f us\n",
               m.kernel_name, th, m.latency_us);
    };
    cfg.auto_dump_path = "host_perf.csv";
    FLAGGEMS_PERF_TRACE_INIT(cfg);

    void* stream = nullptr;
    for(int i=0;i<10;i++){
        FLAGGEMS_PERF_TRACE_RANGE_BW("host_dummy_kernel", stream, 2, 1024, 1024,
                                     2*1024*1024*4ULL, 2*1024*1024*4ULL);
        usleep(300 + i*100);
    }

    FLAGGEMS_PERF_TRACE_PRINT();
    return 0;
}
