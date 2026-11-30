#pragma once

#include <cstdint>
#include <string>
#include <vector>

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#endif

#ifndef FLAGGEMS_PERF_TRACE_ENABLE
#  define FLAGGEMS_PERF_TRACE_ENABLE 0
#endif

#ifndef FLAGGEMS_PERF_TRACE_WARN
#  define FLAGGEMS_PERF_TRACE_WARN 1
#endif

namespace flag_gems {
namespace perf {

struct PerfMeta {
  uint64_t seq_id{0};
  const char* kernel_name{nullptr};
#ifdef __CUDACC__
  cudaStream_t stream{nullptr};
#else
  void* stream{nullptr};
#endif
  int64_t batch_size{0};
  int64_t seq_len_q{0};
  int64_t seq_len_kv{0};
  uint64_t bytes_in{0};
  uint64_t bytes_out{0};
  float duration_us{0.0f};
  uint64_t ts_start_ns{0};
  uint64_t ts_end_ns{0};
};

struct PerfStats {
  size_t count{0};
  float mean_us{0.0f};
  float min_us{0.0f};
  float max_us{0.0f};
  float p50_us{0.0f};
  float p90_us{0.0f};
  float p99_us{0.0f};

  float mean_gb_s{0.0f};
  float min_gb_s{0.0f};
  float max_gb_s{0.0f};
  float p50_gb_s{0.0f};
  float p90_gb_s{0.0f};
  float p99_gb_s{0.0f};
};

struct KernelGroupStats {
  char kernel_name[128];
  PerfStats stats;
};

class PerfRingBuffer {
public:
  static PerfRingBuffer& Instance();
  ~PerfRingBuffer();

  void Configure(size_t capacity,
                 float sample_rate = 1.0f,
                 float threshold_us = 0.0f,
                 std::string auto_dump_path = "",
                 bool warn_on_drop = true);

  bool Push(const PerfMeta& meta);
  size_t Drain(std::vector<PerfMeta>& out);
  void Clear();

  uint64_t TotalCount() const;
  uint64_t DropCount() const;

  static PerfStats ComputeStats(const std::vector<PerfMeta>& records);
  static std::vector<KernelGroupStats> ComputeGroupStats(const std::vector<PerfMeta>& records);

  void DumpPerfToCsv(const std::string& path, bool with_stats = true, bool with_group_stats = true);
  void PrintStatsToStdout();

private:
  PerfRingBuffer();
  PerfRingBuffer(const PerfRingBuffer&) = delete;
  PerfRingBuffer& operator=(const PerfRingBuffer&) = delete;
};

#ifdef __CUDACC__
class CudaTimer {
public:
  CudaTimer();
  ~CudaTimer();
  void Start(cudaStream_t stream = nullptr);
  float ElapsedUs(bool sync = true);
private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t end_{nullptr};
  cudaStream_t stream_{nullptr};
};
#else
class CudaTimer {
public:
  void Start(void* = nullptr);
  float ElapsedUs(bool sync = true);
private:
  uint64_t start_ns_{0};
};
#endif

uint64_t GetHostNs();

class PerfTraceRange {
public:
#ifdef __CUDACC__
  PerfTraceRange(const char* kernel_name,
                 cudaStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0,
                 uint64_t bytes_in = 0,
                 uint64_t bytes_out = 0,
                 uint64_t seq_id = 0,
                 bool sync = true);
#else
  PerfTraceRange(const char* kernel_name,
                 void* stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0,
                 uint64_t bytes_in = 0,
                 uint64_t bytes_out = 0,
                 uint64_t seq_id = 0,
                 bool sync = true);
#endif
  ~PerfTraceRange();
private:
  CudaTimer timer_;
  const char* kernel_name_{nullptr};
#ifdef __CUDACC__
  cudaStream_t stream_{nullptr};
#else
  void* stream_{nullptr};
#endif
  int64_t batch_size_{0};
  int64_t seq_len_q_{0};
  int64_t seq_len_kv_{0};
  uint64_t bytes_in_{0};
  uint64_t bytes_out_{0};
  uint64_t seq_id_{0};
  uint64_t ts_start_ns_{0};
  bool sync_{true};
};

inline void PerfTraceInit(size_t capacity = 4096,
                          float sample_rate = 1.0f,
                          float threshold_us = 0.0f,
                          const std::string& auto_dump_path = "",
                          bool warn_on_drop = true) {
  PerfRingBuffer::Instance().Configure(capacity, sample_rate, threshold_us, auto_dump_path, warn_on_drop);
}

inline void PerfTraceClear() {
  PerfRingBuffer::Instance().Clear();
}

inline void DumpPerfToCsv(const std::string& path, bool with_stats = true, bool with_group_stats = true) {
  PerfRingBuffer::Instance().DumpPerfToCsv(path, with_stats, with_group_stats);
}

inline void PrintPerfStats() {
  PerfRingBuffer::Instance().PrintStatsToStdout();
}

inline PerfStats PerfTraceGetStats() {
  std::vector<PerfMeta> rec;
  PerfRingBuffer::Instance().Drain(rec);
  return PerfRingBuffer::ComputeStats(rec);
}

inline std::vector<KernelGroupStats> PerfTraceGetGroupStats() {
  std::vector<PerfMeta> rec;
  PerfRingBuffer::Instance().Drain(rec);
  return PerfRingBuffer::ComputeGroupStats(rec);
}

} // namespace perf
} // namespace flag_gems

#if FLAGGEMS_PERF_TRACE_ENABLE

#  define FLAGGEMS_PERF_TRACE_INIT(cap, rate) ::flag_gems::perf::PerfTraceInit(cap, rate, 0.0f, "", true)
#  define FLAGGEMS_PERF_TRACE_INIT_THRESHOLD(cap, rate, thresh_us, autodump_path) ::flag_gems::perf::PerfTraceInit(cap, rate, thresh_us, autodump_path, true)
#  define FLAGGEMS_PERF_TRACE_INIT_FULL(cap, rate, thresh_us, autodump_path, warn_drop) ::flag_gems::perf::PerfTraceInit(cap, rate, thresh_us, autodump_path, warn_drop)

#ifdef __CUDACC__
#  define FLAGGEMS_PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, 0,0,0,true)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW(name, stream, batch, qlen, kvlen, bin, bout) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, bin, bout,0,true)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW_SEQ(name, stream, batch, qlen, kvlen, bin, bout, seqid) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, bin, bout, seqid, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen, bin, bout) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, bin, bout,0,false)
#else
#  define FLAGGEMS_PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, 0,0,0,true)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW(name, stream, batch, qlen, kvlen, bin, bout) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, bin, bout,0,true)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW_SEQ(name, stream, batch, qlen, kvlen, bin, bout, seqid) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, bin, bout, seqid, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen, bin, bout) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, bin, bout,0,false)
#endif

#  define FLAGGEMS_PERF_TRACE_DUMP_CSV(path) ::flag_gems::perf::DumpPerfToCsv(path, true, true)
#  define FLAGGEMS_PERF_TRACE_PRINT_STATS() ::flag_gems::perf::PrintPerfStats()
#  define FLAGGEMS_PERF_TRACE_CLEAR() ::flag_gems::perf::PerfTraceClear()
#  define FLAGGEMS_PERF_TRACE_GET_STATS() ::flag_gems::perf::PerfTraceGetStats()
#  define FLAGGEMS_PERF_TRACE_GET_GROUP_STATS() ::flag_gems::perf::PerfTraceGetGroupStats()

#else

#  define FLAGGEMS_PERF_TRACE_INIT(cap, rate) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_INIT_THRESHOLD(cap, rate, thresh_us, autodump_path) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_INIT_FULL(cap, rate, thresh_us, autodump_path, warn_drop) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW(name, stream, batch, qlen, kvlen, bin, bout) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_RANGE_BW_SEQ(name, stream, batch, qlen, kvlen, bin, bout, seqid) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen, bin, bout) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_DUMP_CSV(path) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_PRINT_STATS() do {} while(0)
#  define FLAGGEMS_PERF_TRACE_CLEAR() do {} while(0)
#  define FLAGGEMS_PERF_TRACE_GET_STATS() ::flag_gems::perf::PerfStats{}
#  define FLAGGEMS_PERF_TRACE_GET_GROUP_STATS() std::vector<::flag_gems::perf::KernelGroupStats>{}

#endif
