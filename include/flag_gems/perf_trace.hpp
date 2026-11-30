#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <functional>
#include <mutex>

#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define FLAG_GEMS_CUDA 1
#endif

#ifndef FLAGGEMS_PERF_TRACE_ENABLE
# define FLAGGEMS_PERF_TRACE_ENABLE 0
#endif

#ifndef FLAGGEMS_PERF_TRACE_WARN
# define FLAGGEMS_PERF_TRACE_WARN 1
#endif

#ifndef FLAGGEMS_PERF_TRACE_JSON_SUPPORT
# define FLAGGEMS_PERF_TRACE_JSON_SUPPORT 0
#endif

// Iluvatar 前向声明，头文件不引入 bilu.h
#if defined(FLAG_GEMS_ILUVATAR)
typedef struct biStream_st* biStream_t;
typedef struct biEvent_st* biEvent_t;
#endif

namespace flag_gems {
namespace perf {

struct TraceConfig {
  size_t capacity = 4096;
  float sample_rate = 1.0f;
  size_t warmup_skip = 0;
  double alert_threshold_us = 0.0;
  std::function<void(const struct PerfMeta&, double)> alert_cb;
  bool rolling_enable = false;
  size_t rolling_max_bytes = 64 * 1024 * 1024;
  size_t rolling_max_file = 4;
  std::string auto_dump_path;
  bool cuda_graph_mode = false;
};

struct PerfMeta {
  uint64_t seq_id{0};
  const char* kernel_name{nullptr};
#if FLAG_GEMS_CUDA
  cudaStream_t stream{nullptr};
#elif defined(FLAG_GEMS_ILUVATAR)
  biStream_t stream{nullptr};
#else
  void* stream{nullptr};
#endif
  int64_t batch_size{0};
  int64_t seq_len_q{0};
  int64_t seq_len_kv{0};
  uint64_t bytes_in{0};
  uint64_t bytes_out{0};
  double latency_us{0.0};
  double timestamp_us{0.0};
};

struct PerfStats {
  size_t count = 0;
  double min_us = 0.0;
  double max_us = 0.0;
  double avg_us = 0.0;
  double p50_us = 0.0;
  double p90_us = 0.0;
  double p99_us = 0.0;
  double total_bytes = 0.0;
  double bw_gbps = 0.0;
};

struct KernelGroupStats {
  std::string name;
  PerfStats stats;
};

class PerfRingBuffer {
public:
  static PerfRingBuffer& Instance();
  ~PerfRingBuffer();

  void Configure(const TraceConfig& cfg);
  bool Push(const PerfMeta& meta);
  size_t Drain(std::vector<PerfMeta>& out);
  void Clear();

  uint64_t TotalCount() const;
  uint64_t DropCount() const;
  bool IsCudaGraphMode() const;

  static PerfStats ComputeStats(const std::vector<PerfMeta>& records);
  static std::vector<KernelGroupStats> ComputeGroupStats(const std::vector<PerfMeta>& records);

  void DumpCsv(const std::string& path, bool with_stats = true, bool with_group = true);
#if FLAGGEMS_PERF_TRACE_JSON_SUPPORT
  void DumpJson(const std::string& path, bool with_stats = true, bool with_group = true);
#endif
  void PrintStdout();

private:
  PerfRingBuffer();
  mutable std::mutex mtx_;
  TraceConfig cfg_;
  std::vector<PerfMeta> ring_;
  size_t head_ = 0;
  size_t tail_ = 0;
  uint64_t total_push_ = 0;
  uint64_t drop_cnt_ = 0;
};

#if FLAG_GEMS_CUDA
class CudaTimer {
public:
  CudaTimer(bool graph_mode = false);
  ~CudaTimer();
  void Start(cudaStream_t stream = nullptr);
  float ElapsedUs(bool allow_sync = true);
private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t end_{nullptr};
  cudaStream_t stream_{nullptr};
  bool graph_mode_{false};
};
#elif defined(FLAG_GEMS_ILUVATAR)
class CudaTimer {
public:
  CudaTimer(bool graph_mode = false);
  ~CudaTimer();
  void Start(biStream_t stream = nullptr);
  float ElapsedUs(bool allow_sync = true);
private:
  biEvent_t start_{nullptr};
  biEvent_t end_{nullptr};
  biStream_t stream_{nullptr};
  bool graph_mode_{false};
};
#else
class CudaTimer {
public:
  CudaTimer(bool /*graph_mode*/ = false) {}
  void Start(void* = nullptr);
  float ElapsedUs(bool /*allow_sync*/ = true);
private:
  uint64_t start_ns_{0};
};
#endif

#if FLAG_GEMS_CUDA
class PerfTraceRange {
public:
  PerfTraceRange(const char* kernel_name,
                 cudaStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_q = 0,
                 int64_t seq_kv = 0,
                 uint64_t bin = 0,
                 uint64_t bout = 0);
  ~PerfTraceRange();
private:
  CudaTimer timer_;
  PerfMeta meta_;
};
#elif defined(FLAG_GEMS_ILUVATAR)
class PerfTraceRange {
public:
  PerfTraceRange(const char* kernel_name,
                 biStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_q = 0,
                 int64_t seq_kv = 0,
                 uint64_t bin = 0,
                 uint64_t bout = 0);
  ~PerfTraceRange();
private:
  CudaTimer timer_;
  PerfMeta meta_;
};
#else
class PerfTraceRange {
public:
  PerfTraceRange(const char* kernel_name,
                 void* stream,
                 int64_t batch_size = 0,
                 int64_t seq_q = 0,
                 int64_t seq_kv = 0,
                 uint64_t bin = 0,
                 uint64_t bout = 0);
  ~PerfTraceRange();
private:
  CudaTimer timer_;
  PerfMeta meta_;
};
#endif

#if FLAGGEMS_PERF_TRACE_ENABLE
# define FLAGGEMS_PERF_TRACE_INIT(cfg) flag_gems::perf::PerfRingBuffer::Instance().Configure(cfg)
# define FLAGGEMS_PERF_TRACE_RANGE(name, stream, B, SQ, SKV) \
    flag_gems::perf::PerfTraceRange _perf_range_##__LINE__(name, stream, B, SQ, SKV, 0, 0)
# define FLAGGEMS_PERF_TRACE_RANGE_BW(name, stream, B, SQ, SKV, bin, bout) \
    flag_gems::perf::PerfTraceRange _perf_range_##__LINE__(name, stream, B, SQ, SKV, bin, bout)
# define FLAGGEMS_PERF_TRACE_DUMP_CSV(path) flag_gems::perf::PerfRingBuffer::Instance().DumpCsv(path)
# define FLAGGEMS_PERF_TRACE_PRINT() flag_gems::perf::PerfRingBuffer::Instance().PrintStdout()
#else
# define FLAGGEMS_PERF_TRACE_INIT(cfg) do{}while(0)
# define FLAGGEMS_PERF_TRACE_RANGE(name, stream, B, SQ, SKV) do{}while(0)
# define FLAGGEMS_PERF_TRACE_RANGE_BW(name, stream, B, SQ, SKV, bin, bout) do{}while(0)
# define FLAGGEMS_PERF_TRACE_DUMP_CSV(path) do{}while(0)
# define FLAGGEMS_PERF_TRACE_PRINT() do{}while(0)
#endif

} // namespace perf
} // namespace flag_gems
