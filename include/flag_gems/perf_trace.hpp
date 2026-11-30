#pragma once
// 最小占位perf_trace，兼容现有attention代码调用，无实际采集、不依赖CUDA头
#include <torch/torch.h>
#include <cstdint>

#define PERF_TRACE_RANGE(name)
#define PERF_TRACE_RANGE_BEGIN(name)
#define PERF_TRACE_RANGE_END()

namespace flag_gems {

using cudaStream_t = void*;

inline cudaStream_t get_current_cuda_stream() {
  return nullptr;
}

struct CudaTimer {
  explicit CudaTimer(cudaStream_t /*stream*/) {}
  void start() {}
  void stop() {}
  double elapsed_us() { return 0.0; }
  float stop_us() { return 0.0f; }
};

// 和 flash_attn_varlen.cpp 初始化顺序保持一致
struct FlashAttnVarlenPerfMeta {
  int64_t total_q = 0;
  int64_t total_kv = 0;
  int64_t nheads = 0;
  int64_t head_dim = 0;
  double runtime_us = 0.0;
  double tflops = 0.0;
  double hbm_gb_s = 0.0;
};

// 和 flash_mla.cpp 初始化顺序保持一致
struct FlashMLAPerfMeta {
  int64_t bsz = 0;
  int64_t seq_q = 0;
  int64_t seq_kv = 0;
  int64_t d_latent = 0;
  int64_t d_pe = 0;
  double runtime_us = 0.0;
  double tflops = 0.0;
  double hbm_gb_s = 0.0;
};

struct PerfTrace {
  static PerfTrace& Instance() {
    static PerfTrace inst;
    return inst;
  }

  template <typename Name, typename... Args>
  void record(Name /*name*/, Args&&...) {}
};

} // namespace flag_gems
