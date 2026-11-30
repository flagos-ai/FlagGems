#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include <cstdio>
#include <nlohmann/json.hpp>

// ==============================================
// 编译开关：开启性能追踪；默认关闭，空实现零开销
// 编译时添加 -DFLAGGEMS_PERF_TRACE_ENABLE=ON 打开
// ==============================================
#ifndef FLAGGEMS_PERF_TRACE_ENABLE
#  define FLAGGEMS_PERF_TRACE_ENABLE 0
#endif

namespace flag_gems {
namespace perf {

// 性能记录元数据：flash attention、mm-conv-glu 等算子共用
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

// CUDA Event 计时器 RAII 封装
class CudaTimer {
public:
  CudaTimer() {
    cudaEventCreate(&start_);
    cudaEventCreate(&end_);
  }
  ~CudaTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(end_);
  }

  void Start(cudaStream_t stream = nullptr) {
    stream_ = stream;
    cudaEventRecord(start_, stream_);
  }

  float ElapsedUs() {
    cudaEventRecord(end_, stream_);
    cudaEventSynchronize(end_);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start_, end_);
    return ms * 1000.0f;
  }

private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t end_{nullptr};
  cudaStream_t stream_{nullptr};
};

// 环形缓冲区：全局单例，存放性能记录
class PerfRingBuffer {
public:
  static PerfRingBuffer& Instance() {
    static PerfRingBuffer inst;
    return inst;
  }

  // 配置：容量上限、采样概率 [0.0,1.0]，1.0=全部采样
  void Configure(size_t capacity, float sample_rate = 1.0f) {
    std::lock_guard<std::mutex> lock(mtx_);
    capacity_ = capacity;
    sample_rate_ = sample_rate;
    buffer_.resize(capacity_);
    head_ = 0;
    tail_ = 0;
  }

  bool Push(const PerfMeta& meta) {
    float r = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    if (r > sample_rate_) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    size_t next_head = (head_ + 1) % capacity_;
    if (next_head == tail_) {
      // 缓冲区满，丢弃本条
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

  uint64_t TotalCount() const { return count_.load(); }

private:
  PerfRingBuffer() = default;
  ~PerfRingBuffer() = default;
  PerfRingBuffer(const PerfRingBuffer&) = delete;
  PerfRingBuffer& operator=(const PerfRingBuffer&) = delete;

  std::mutex mtx_;
  std::vector<PerfMeta> buffer_;
  size_t capacity_{1024};
  std::atomic<size_t> head_{0};
  std::atomic<size_t> tail_{0};
  std::atomic<uint64_t> count_{0};
  float sample_rate_{1.0f};
};

// RAII 打点域：进入自动start，离开作用域自动计时+入队
class PerfTraceRange {
public:
  PerfTraceRange(const char* kernel_name,
                 cudaStream_t stream,
                 int64_t batch_size = 0,
                 int64_t seq_len_q = 0,
                 int64_t seq_len_kv = 0)
      : kernel_name_(kernel_name),
        stream_(stream),
        batch_size_(batch_size),
        seq_len_q_(seq_len_q),
        seq_len_kv_(seq_len_kv) {
    timer_.Start(stream_);
  }

  ~PerfTraceRange() {
    PerfMeta meta;
    meta.kernel_name = kernel_name_;
    meta.stream = stream_;
    meta.batch_size = batch_size_;
    meta.seq_len_q = seq_len_q_;
    meta.seq_len_kv = seq_len_kv_;
    meta.duration_us = timer_.ElapsedUs();
    PerfRingBuffer::Instance().Push(meta);
  }

private:
  CudaTimer timer_;
  const char* kernel_name_{nullptr};
  cudaStream_t stream_{nullptr};
  int64_t batch_size_{0};
  int64_t seq_len_q_{0};
  int64_t seq_len_kv_{0};
};

// 导出接口
inline void DumpPerfToJson(const std::string& path) {
  std::vector<PerfMeta> records;
  PerfRingBuffer::Instance().Drain(records);
  nlohmann::json j = nlohmann::json::array();
  for (auto& m : records) {
    j.push_back({
        {"kernel_name", m.kernel_name},
        {"batch_size", m.batch_size},
        {"seq_len_q", m.seq_len_q},
        {"seq_len_kv", m.seq_len_kv},
        {"duration_us", m.duration_us},
        {"stream", (void*)m.stream}
    });
  }
  std::ofstream f(path);
  f << j.dump(2);
}

inline void DumpPerfToCsv(const std::string& path) {
  std::vector<PerfMeta> records;
  PerfRingBuffer::Instance().Drain(records);
  FILE* fp = fopen(path.c_str(), "w");
  if (!fp) return;
  fprintf(fp, "kernel_name,batch,seq_q,seq_kv,duration_us,stream\n");
  for (auto& m : records) {
    fprintf(fp, "%s,%lld,%lld,%lld,%.3f,%p\n",
            m.kernel_name,
            (long long)m.batch_size,
            (long long)m.seq_len_q,
            (long long)m.seq_len_kv,
            m.duration_us,
            m.stream);
  }
  fclose(fp);
}

// 全局初始化：设置缓冲区大小、采样率
inline void PerfTraceInit(size_t capacity = 4096, float sample_rate = 1.0f) {
  PerfRingBuffer::Instance().Configure(capacity, sample_rate);
}

inline void PerfTraceClear() {
  PerfRingBuffer::Instance().Clear();
}

} // namespace perf
} // namespace flag_gems

// ==============================================
// 对外埋点宏，开关控制
// ==============================================
#if FLAGGEMS_PERF_TRACE_ENABLE

#  define PERF_TRACE_INIT(cap, rate) ::flag_gems::perf::PerfTraceInit(cap, rate)
#  define PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) \
    ::flag_gems::perf::PerfTraceRange __perf_range_##__LINE__(name, stream, batch, qlen, kvlen)
#  define PERF_TRACE_DUMP_JSON(path) ::flag_gems::perf::DumpPerfToJson(path)
#  define PERF_TRACE_DUMP_CSV(path) ::flag_gems::perf::DumpPerfToCsv(path)
#  define PERF_TRACE_CLEAR() ::flag_gems::perf::PerfTraceClear()

#else

// 关闭时全部空实现，零开销
#  define PERF_TRACE_INIT(cap, rate) do {} while(0)
#  define PERF_TRACE_RANGE(name, stream, batch, qlen, kvlen) do {} while(0)
#  define PERF_TRACE_DUMP_JSON(path) do {} while(0)
#  define PERF_TRACE_DUMP_CSV(path) do {} while(0)
#  define PERF_TRACE_CLEAR() do {} while(0)

#endif
