#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <cstdio>
#include <random>
#include <algorithm>
#include <cstring>
#include <map>
#include <ctime>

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
};

struct KernelGroupStats {
  char kernel_name[128];
  PerfStats stats;
};

#ifdef __CUDACC__
class CudaTimer {
public:
  CudaTimer() {
    auto ret = cudaEventCreate(&start_);
    if (ret != cudaSuccess) {
      start_ = nullptr;
#if FLAGGEMS_PERF_TRACE_WARN
      fprintf(stderr, "[PerfTrace WARN] cudaEventCreate start failed %d\n", (int)ret);
#endif
    }
    ret = cudaEventCreate(&end_);
    if (ret != cudaSuccess) {
      end_ = nullptr;
#if FLAGGEMS_PERF_TRACE_WARN
      fprintf(stderr, "[PerfTrace WARN] cudaEventCreate end failed %d\n", (int)ret);
#endif
    }
  }

  ~CudaTimer() {
    if (start_) cudaEventDestroy(start_);
    if (end_) cudaEventDestroy(end_);
  }

  void Start(cudaStream_t stream = nullptr) {
    stream_ = stream;
    if (start_) cudaEventRecord(start_, stream_);
  }

  float ElapsedUs(bool sync = true) {
    if (!start_ || !end_) return 0.0f;
    cudaEventRecord(end_, stream_);
    if (sync) {
      cudaEventSynchronize(end_);
    }
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start_, end_);
    return ms * 1000.0f;
  }

private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t end_{nullptr};
  cudaStream_t stream_{nullptr};
};
#else
// Host fallback timer
class CudaTimer {
public:
  void Start(void* = nullptr) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    start_ns_ = (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
  }
  float ElapsedUs(bool /*sync*/ = true) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t now = (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
    return (now - start_ns_) / 1000.0f;
  }
private:
  uint64_t start_ns_{0};
};
#endif

inline uint64_t GetHostNs() {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
}

static inline uint64_t GetRngSeed() {
  std::random_device rd;
  try {
    return rd();
  } catch (...) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec ^ (uint64_t)ts.tv_nsec;
  }
}

class PerfRingBuffer {
public:
  static PerfRingBuffer& Instance() {
    static PerfRingBuffer inst;
    return inst;
  }

  ~PerfRingBuffer() {
    if (!auto_dump_path_.empty()) {
      DumpPerfToCsv(auto_dump_path_, true, true);
    }
  }

  void Configure(size_t capacity,
                 float sample_rate = 1.0f,
                 float threshold_us = 0.0f,
                 std::string auto_dump_path = "",
                 bool warn_on_drop = true) {
    std::lock_guard<std::mutex> lock(mtx_);
    capacity_ = capacity;
    sample_rate_ = sample_rate;
    threshold_us_ = threshold_us;
    auto_dump_path_ = std::move(auto_dump_path);
    warn_on_drop_ = warn_on_drop;
    buffer_.resize(capacity_);
    head_ = 0;
    tail_ = 0;
    count_ = 0;
    drop_count_ = 0;
  }

  bool Push(const PerfMeta& meta) {
    thread_local static std::mt19937_64 rng(GetRngSeed());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(rng) > sample_rate_) {
      return false;
    }
    if (meta.duration_us < threshold_us_) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    size_t next_head = (head_ + 1) % capacity_;
    if (next_head == tail_) {
      drop_count_++;
      if (warn_on_drop_) {
        fprintf(stderr, "[PerfTrace WARN] ring buffer full, drop record, total drop: %lu\n",
                (unsigned long)drop_count_);
      }
      return false;
    }
    buffer_[head_] = meta;
    head_ = next_head;
    count_ += 1;
    return true;
  }

  size_t Drain(std::vector<PerfMeta>& out) {
    std::lock_guard<std::mutex> lock(mtx_);
    out.clear();
    if (head_ == tail_) return 0;
    while (tail_ != head_) {
      out.push_back(buffer_[tail_]);
      tail_ = (tail_ + 1) % capacity_;
    }
    return out.size();
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mtx_);
    head_ = 0;
    tail_ = 0;
    count_ = 0;
    drop_count_ = 0;
  }

  uint64_t TotalCount() const { return count_; }
  uint64_t DropCount() const { return drop_count_; }

  static PerfStats ComputeStats(const std::vector<PerfMeta>& records) {
    PerfStats st{};
    st.count = records.size();
    if (st.count == 0) return st;
    std::vector<float> xs;
    xs.reserve(st.count);
    float sum = 0.0f;
    for (auto& r : records) {
      xs.push_back(r.duration_us);
      sum += r.duration_us;
    }
    st.mean_us = sum / st.count;
    std::sort(xs.begin(), xs.end());
    st.min_us = xs.front();
    st.max_us = xs.back();
    auto pct = [&](float p) -> float {
      size_t idx = static_cast<size_t>(p * (xs.size() - 1));
      return xs[idx];
    };
    st.p50_us = pct(0.50f);
    st.p90_us = pct(0.90f);
    st.p99_us = pct(0.99f);
    return st;
  }

  static std::vector<KernelGroupStats> ComputeGroupStats(const std::vector<PerfMeta>& records) {
    std::vector<KernelGroupStats> ret;
    std::map<std::string, std::vector<float>> groups;
    for (auto& r : records) {
      if (!r.kernel_name) continue;
      groups[r.kernel_name].push_back(r.duration_us);
    }
    for (auto& kv : groups) {
      KernelGroupStats g;
      memset(g.kernel_name, 0, sizeof(g.kernel_name));
      strncpy(g.kernel_name, kv.first.c_str(), sizeof(g.kernel_name)-1);
      auto& xs = kv.second;
      PerfStats st{};
      st.count = xs.size();
      float sum = 0.0f;
      for (auto v : xs) sum += v;
      st.mean_us = sum / st.count;
      std::sort(xs.begin(), xs.end());
      st.min_us = xs.front();
      st.max_us = xs.back();
      auto pct = [&](float p) -> float {
        size_t idx = static_cast<size_t>(p * (xs.size() - 1));
        return xs[idx];
      };
      st.p50_us = pct(0.50f);
      st.p90_us = pct(0.90f);
      st.p99_us = pct(0.99f);
      g.stats = st;
      ret.push_back(g);
    }
    return ret;
  }

  void DumpPerfToCsv(const std::string& path, bool with_stats = true, bool with_group_stats = true) {
    std::vector<PerfMeta> records;
    Drain(records);
    FILE* fp = fopen(path.c_str(), "w");
    if (!fp) {
#if FLAGGEMS_PERF_TRACE_WARN
      fprintf(stderr, "[PerfTrace WARN] fopen %s failed\n", path.c_str());
#endif
      return;
    }
    if (with_stats) {
      auto st = ComputeStats(records);
      fprintf(fp, "# global stats: count=%zu, drop=%lu, mean=%.3f us, min=%.3f, max=%.3f, p50=%.3f, p90=%.3f, p99=%.3f\n",
              st.count, (unsigned long)drop_count_, st.mean_us, st.min_us, st.max_us, st.p50_us, st.p90_us, st.p99_us);
    }
    if (with_group_stats) {
      auto gstats = ComputeGroupStats(records);
      for (auto& g : gstats) {
        fprintf(fp, "# group: %s | count=%zu, mean=%.3f, min=%.3f, max=%.3f, p50=%.3f, p90=%.3f, p99=%.3f\n",
                g.kernel_name, g.stats.count, g.stats.mean_us, g.stats.min_us, g.stats.max_us,
                g.stats.p50_us, g.stats.p90_us, g.stats.p99_us);
      }
    }
    fprintf(fp, "seq_id,kernel_name,batch,seq_q,seq_kv,duration_us,stream_ptr,ts_start_ns,ts_end_ns\n");
    for (auto& m : records) {
      fprintf(fp, "%lu,%s,%lld,%lld,%lld,%.3f,%p,%lu,%lu\n",
              (unsigned long)m.seq_id,
              m.kernel_name,
              (long long)m.batch_size,
              (long long)m.seq_len_q,
              (long long)m.seq_len_kv,
              m.duration_us,
              m.stream,
              (unsigned long)m.ts_start_ns,
              (unsigned long)m.ts_end_ns);
    }
    fclose(fp);
  }

  void PrintStatsToStdout() {
    std::vector<PerfMeta> records;
    Drain(records);
    auto st = ComputeStats(records);
    printf("\n===== FlagGems PerfTrace Global Stats =====\n");
    printf("Total records: %zu | Dropped: %lu\n", st.count, (unsigned long)drop_count_);
    printf("mean: %.3f us | min: %.3f us | max: %.3f us\n", st.mean_us, st.min_us, st.max_us);
    printf("p50: %.3f us | p90: %.3f us | p99: %.3f us\n", st.p50_us, st.p90_us, st.p99_us);
    auto gstats = ComputeGroupStats(records);
    printf("\n----- Per Kernel Group Stats -----\n");
    for (auto& g : gstats) {
      printf("%-32s cnt:%-6zu mean:%8.3f p50:%8.3f p90:%8.3f p99:%8.3f\n",
             g.kernel_name, g.stats.count, g.stats.mean_us, g.stats.p50_us, g.stats.p90_us, g.stats.p99_us);
    }
    printf("===========================================\n\n");
  }

private:
  PerfRingBuffer() = default;
  PerfRingBuffer(const PerfRingBuffer&) = delete;
  PerfRingBuffer& operator=(const PerfRingBuffer&) = delete;

  std::mutex mtx_;
  std::vector<PerfMeta> buffer_;
  size_t capacity_{1024};
  size_t head_{0};
  size_t tail_{0};
  uint64_t count_{0};
  uint64_t drop_count_{0};
  float sample_rate_{1.0f};
  float threshold_us_{0.0f};
  std::string auto_dump_path_;
  bool warn_on_drop_{true};
};

class PerfTraceRange {
public:
#ifdef __CUDACC__
  PerfTraceRange(const char* kernel_name,
                 cudaStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0,
                 uint64_t seq_id = 0,
                 bool sync = true)
#else
  PerfTraceRange(const char* kernel_name,
                 void* stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0,
                 uint64_t seq_id = 0,
                 bool sync = true)
#endif
      : kernel_name_(kernel_name),
        stream_(stream),
        batch_size_(batch_size),
        seq_len_q_(seq_len_q),
        seq_len_kv_(seq_len_kv),
        seq_id_(seq_id),
        sync_(sync) {
    ts_start_ns_ = GetHostNs();
    timer_.Start(stream_);
  }

  ~PerfTraceRange() {
    float dur = timer_.ElapsedUs(sync_);
    uint64_t ts_end = GetHostNs();
    PerfMeta meta;
    meta.seq_id = seq_id_;
    meta.kernel_name = kernel_name_;
    meta.stream = stream_;
    meta.batch_size = batch_size_;
    meta.seq_len_q = seq_len_q_;
    meta.seq_len_kv = seq_len_kv_;
    meta.duration_us = dur;
    meta.ts_start_ns = ts_start_ns_;
    meta.ts_end_ns = ts_end;
    PerfRingBuffer::Instance().Push(meta);
  }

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
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, 0, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_SEQ(name, stream, batch, qlen, kvlen, seqid) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, seqid, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, 0, false)
#else
#  define FLAGGEMS_PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, 0, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_SEQ(name, stream, batch, qlen, kvlen, seqid) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, seqid, true)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, (void*)stream, batch, qlen, kvlen, 0, false)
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
#  define FLAGGEMS_PERF_TRACE_RANGE_SEQ(name, stream, batch, qlen, kvlen, seqid) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_DUMP_CSV(path) do {} while(0)
#  define FLAGGEMS_PERF_TRACE_PRINT_STATS() do {} while(0)
#  define FLAGGEMS_PERF_TRACE_CLEAR() do {} while(0)
#  define FLAGGEMS_PERF_TRACE_GET_STATS() ::flag_gems::perf::PerfStats{}
#  define FLAGGEMS_PERF_TRACE_GET_GROUP_STATS() std::vector<::flag_gems::perf::KernelGroupStats>{}

#endif
