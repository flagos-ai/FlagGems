#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include <cstdio>
#include <random>
#include <algorithm>

#ifndef FLAGGEMS_PERF_TRACE_ENABLE
#  define FLAGGEMS_PERF_TRACE_ENABLE 0
#endif

namespace flag_gems {
namespace perf {

struct PerfMeta {
  uint64_t seq_id{0};
  const char* kernel_name{nullptr};
  cudaStream_t stream{nullptr};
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

class CudaTimer {
public:
  CudaTimer() {
    auto ret = cudaEventCreate(&start_);
    if (ret != cudaSuccess) start_ = nullptr;
    ret = cudaEventCreate(&end_);
    if (ret != cudaSuccess) end_ = nullptr;
  }

  ~CudaTimer() {
    if (start_) cudaEventDestroy(start_);
    if (end_) cudaEventDestroy(end_);
  }

  void Start(cudaStream_t stream = nullptr) {
    stream_ = stream;
    if (start_) cudaEventRecord(start_, stream_);
  }

  // sync=true: cudaEventSynchronize，阻塞拿到真实耗时；sync=false：仅记录事件，适合后续prof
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

class PerfRingBuffer {
public:
  static PerfRingBuffer& Instance() {
    static PerfRingBuffer inst;
    return inst;
  }

  ~PerfRingBuffer() {
    // 进程退出自动落盘兜底
    if (!auto_dump_path_.empty()) {
      DumpPerfToCsv(auto_dump_path_, true);
    }
  }

  void Configure(size_t capacity, float sample_rate = 1.0f, float threshold_us = 0.0f,
                 std::string auto_dump_path = "") {
    std::lock_guard<std::mutex> lock(mtx_);
    capacity_ = capacity;
    sample_rate_ = sample_rate;
    threshold_us_ = threshold_us;
    auto_dump_path_ = std::move(auto_dump_path);
    buffer_.resize(capacity_);
    head_ = 0;
    tail_ = 0;
    count_ = 0;
  }

  bool Push(const PerfMeta& meta) {
    thread_local static std::mt19937 rng(std::random_device{}());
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
  }

  uint64_t TotalCount() const { return count_; }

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

  void DumpPerfToCsv(const std::string& path, bool with_stats = false) {
    std::vector<PerfMeta> records;
    Drain(records);
    FILE* fp = fopen(path.c_str(), "w");
    if (!fp) return;
    if (with_stats) {
      auto st = ComputeStats(records);
      fprintf(fp, "# stats: count=%zu, mean=%.3f us, min=%.3f, max=%.3f, p50=%.3f, p90=%.3f, p99=%.3f\n",
              st.count, st.mean_us, st.min_us, st.max_us, st.p50_us, st.p90_us, st.p99_us);
    }
    fprintf(fp, "seq_id,kernel_name,batch,seq_q,seq_kv,duration_us,stream_ptr\n");
    for (auto& m : records) {
      fprintf(fp, "%lu,%s,%lld,%lld,%lld,%.3f,%p\n",
              (unsigned long)m.seq_id,
              m.kernel_name,
              (long long)m.batch_size,
              (long long)m.seq_len_q,
              (long long)m.seq_len_kv,
              m.duration_us,
              m.stream);
    }
    fclose(fp);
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
  float sample_rate_{1.0f};
  float threshold_us_{0.0f};
  std::string auto_dump_path_;
};

class PerfTraceRange {
public:
  PerfTraceRange(const char* kernel_name,
                 cudaStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0,
                 uint64_t seq_id = 0,
                 bool sync = true)
      : kernel_name_(kernel_name),
        stream_(stream),
        batch_size_(batch_size),
        seq_len_q_(seq_len_q),
        seq_len_kv_(seq_len_kv),
        seq_id_(seq_id),
        sync_(sync) {
    timer_.Start(stream_);
  }

  ~PerfTraceRange() {
    PerfMeta meta;
    meta.seq_id = seq_id_;
    meta.kernel_name = kernel_name_;
    meta.stream = stream_;
    meta.batch_size = batch_size_;
    meta.seq_len_q = seq_len_q_;
    meta.seq_len_kv = seq_len_kv_;
    meta.duration_us = timer_.ElapsedUs(sync_);
    PerfRingBuffer::Instance().Push(meta);
  }

private:
  CudaTimer timer_;
  const char* kernel_name_{nullptr};
  cudaStream_t stream_{nullptr};
  int64_t batch_size_{0};
  int64_t seq_len_q_{0};
  int64_t seq_len_kv_{0};
  uint64_t seq_id_{0};
  bool sync_{true};
};

inline void PerfTraceInit(size_t capacity = 4096,
                          float sample_rate = 1.0f,
                          float threshold_us = 0.0f,
                          const std::string& auto_dump_path = "") {
  PerfRingBuffer::Instance().Configure(capacity, sample_rate, threshold_us, auto_dump_path);
}

inline void PerfTraceClear() {
  PerfRingBuffer::Instance().Clear();
}

inline void DumpPerfToCsv(const std::string& path, bool with_stats = true) {
  PerfRingBuffer::Instance().DumpPerfToCsv(path, with_stats);
}

inline PerfStats PerfTraceGetStats() {
  std::vector<PerfMeta> rec;
  PerfRingBuffer::Instance().Drain(rec);
  return PerfRingBuffer::ComputeStats(rec);
}

} // namespace perf
} // namespace flag_gems

#if FLAGGEMS_PERF_TRACE_ENABLE

#  define PERF_TRACE_INIT(cap, rate) ::flag_gems::perf::PerfTraceInit(cap, rate, 0.0f, "")
#  define PERF_TRACE_INIT_THRESHOLD(cap, rate, thresh_us, autodump_path) ::flag_gems::perf::PerfTraceInit(cap, rate, thresh_us, autodump_path)
#  define PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, 0, true)
#  define PERF_TRACE_RANGE_SEQ(name, stream, batch, qlen, kvlen, seqid) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, seqid, true)
#  define PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen, 0, false)
#  define PERF_TRACE_DUMP_CSV(path) ::flag_gems::perf::DumpPerfToCsv(path, true)
#  define PERF_TRACE_CLEAR() ::flag_gems::perf::PerfTraceClear()
#  define PERF_TRACE_GET_STATS() ::flag_gems::perf::PerfTraceGetStats()

#else

#  define PERF_TRACE_INIT(cap, rate) do {} while(0)
#  define PERF_TRACE_INIT_THRESHOLD(cap, rate, thresh_us, autodump_path) do {} while(0)
#  define PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) do {} while(0)
#  define PERF_TRACE_RANGE_SEQ(name, stream, batch, qlen, kvlen, seqid) do {} while(0)
#  define PERF_TRACE_RANGE_NOSYNC(name, stream, batch, qlen, kvlen) do {} while(0)
#  define PERF_TRACE_DUMP_CSV(path) do {} while(0)
#  define PERF_TRACE_CLEAR() do {} while(0)
#  define PERF_TRACE_GET_STATS() ::flag_gems::perf::PerfStats{}

#endif
