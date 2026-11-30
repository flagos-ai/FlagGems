#include "flag_gems/perf_trace.hpp"
#include <mutex>
#include <cstdio>
#include <random>
#include <algorithm>
#include <cstring>
#include <map>
#include <ctime>

namespace flag_gems {
namespace perf {

uint64_t GetHostNs() {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
}

static uint64_t GetRngSeed() {
  std::random_device rd;
  try {
    return rd();
  } catch (...) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec ^ (uint64_t)ts.tv_nsec;
  }
}

PerfRingBuffer& PerfRingBuffer::Instance() {
  static PerfRingBuffer inst;
  return inst;
}

PerfRingBuffer::PerfRingBuffer() = default;

PerfRingBuffer::~PerfRingBuffer() {
  if (!auto_dump_path_.empty()) {
    DumpPerfToCsv(auto_dump_path_, true, true);
  }
}

void PerfRingBuffer::Configure(size_t capacity,
                               float sample_rate,
                               float threshold_us,
                               std::string auto_dump_path,
                               bool warn_on_drop) {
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

bool PerfRingBuffer::Push(const PerfMeta& meta) {
  thread_local static std::mt19937_64 rng(GetRngSeed());
  std::uniform_real_distribution<float> dist(0.0f,1.0f);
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
#if FLAGGEMS_PERF_TRACE_WARN
      fprintf(stderr, "[PerfTrace WARN] ring buffer full, drop record, total drop: %lu\n", (unsigned long)drop_count_);
#endif
    }
    return false;
  }
  buffer_[head_] = meta;
  head_ = next_head;
  count_ +=1;
  return true;
}

size_t PerfRingBuffer::Drain(std::vector<PerfMeta>& out) {
  std::lock_guard<std::mutex> lock(mtx_);
  out.clear();
  if (head_ == tail_) return 0;
  while (tail_ != head_) {
    out.push_back(buffer_[tail_]);
    tail_ = (tail_ +1) % capacity_;
  }
  return out.size();
}

void PerfRingBuffer::Clear() {
  std::lock_guard<std::mutex> lock(mtx_);
  head_ = 0;
  tail_ = 0;
  count_ = 0;
  drop_count_ =0;
}

uint64_t PerfRingBuffer::TotalCount() const { return count_; }
uint64_t PerfRingBuffer::DropCount() const { return drop_count_; }

PerfStats PerfRingBuffer::ComputeStats(const std::vector<PerfMeta>& records) {
  PerfStats st{};
  st.count = records.size();
  if (st.count ==0) return st;
  std::vector<float> dur_list, bw_list;
  float sum_dur = 0.0f;
  float sum_bw = 0.0f;
  for(auto &r : records) {
    dur_list.push_back(r.duration_us);
    sum_dur += r.duration_us;
    uint64_t total_bytes = r.bytes_in + r.bytes_out;
    float bw = 0.0f;
    if(r.duration_us > 1e-6f) {
      bw = (static_cast<double>(total_bytes) / 1e9) / (static_cast<double>(r.duration_us)/1e6);
    }
    bw_list.push_back(bw);
    sum_bw += bw;
  }
  st.mean_us = sum_dur / st.count;
  st.mean_gb_s = sum_bw / st.count;
  std::sort(dur_list.begin(), dur_list.end());
  std::sort(bw_list.begin(), bw_list.end());
  st.min_us = dur_list.front();
  st.max_us = dur_list.back();
  st.min_gb_s = bw_list.front();
  st.max_gb_s = bw_list.back();
  auto pct = [&](float p, const std::vector<float>& xs) -> float {
    size_t idx = static_cast<size_t>(p * (xs.size()-1));
    return xs[idx];
  };
  st.p50_us = pct(0.50f, dur_list);
  st.p90_us = pct(0.90f, dur_list);
  st.p99_us = pct(0.99f, dur_list);
  st.p50_gb_s = pct(0.50f, bw_list);
  st.p90_gb_s = pct(0.90f, bw_list);
  st.p99_gb_s = pct(0.99f, bw_list);
  return st;
}

std::vector<KernelGroupStats> PerfRingBuffer::ComputeGroupStats(const std::vector<PerfMeta>& records) {
  std::vector<KernelGroupStats> ret;
  std::map<std::string, std::vector<PerfMeta>> groups;
  for(auto &r : records) {
    if(!r.kernel_name) continue;
    groups[r.kernel_name].push_back(r);
  }
  for(auto &kv : groups) {
    KernelGroupStats g;
    memset(g.kernel_name, 0, sizeof(g.kernel_name));
    strncpy(g.kernel_name, kv.first.c_str(), sizeof(g.kernel_name)-1);
    g.stats = ComputeStats(kv.second);
    ret.push_back(g);
  }
  return ret;
}

void PerfRingBuffer::DumpPerfToCsv(const std::string& path, bool with_stats, bool with_group_stats) {
  std::vector<PerfMeta> records;
  Drain(records);
  FILE* fp = fopen(path.c_str(), "w");
  if(!fp) {
#if FLAGGEMS_PERF_TRACE_WARN
    fprintf(stderr, "[PerfTrace WARN] fopen %s failed\n", path.c_str());
#endif
    return;
  }
  if(with_stats) {
    auto st = ComputeStats(records);
    fprintf(fp, "# global stats: count=%zu, drop=%lu, mean_dur=%.3f us, mean_bw=%.3f GB/s, p50_dur=%.3f, p50_bw=%.3f\n",
            st.count, (unsigned long)drop_count_, st.mean_us, st.mean_gb_s, st.p50_us, st.p50_gb_s);
  }
  if(with_group_stats) {
    auto gstats = ComputeGroupStats(records);
    for(auto &g : gstats) {
      fprintf(fp, "# group: %s | cnt=%zu, dur(us): mean=%.3f p50=%.3f p90=%.3f p99=%.3f | bw(GB/s): mean=%.3f p50=%.3f p90=%.3f p99=%.3f\n",
              g.kernel_name, g.stats.count,
              g.stats.mean_us, g.stats.p50_us, g.stats.p90_us, g.stats.p99_us,
              g.stats.mean_gb_s, g.stats.p50_gb_s, g.stats.p90_gb_s, g.stats.p99_gb_s);
    }
  }
  fprintf(fp, "seq_id,kernel_name,batch,seq_q,seq_kv,bytes_in,bytes_out,duration_us,bandwidth_gb_s,stream_ptr,ts_start_ns,ts_end_ns\n");
  for(auto &m : records) {
    float bw = 0.0f;
    uint64_t total_bytes = m.bytes_in + m.bytes_out;
    if(m.duration_us > 1e-6f) {
      bw = (static_cast<double>(total_bytes)/1e9)/(static_cast<double>(m.duration_us)/1e6);
    }
    fprintf(fp, "%lu,%s,%lld,%lld,%lld,%lu,%lu,%.3f,%.3f,%p,%lu,%lu\n",
            (unsigned long)m.seq_id,
            m.kernel_name,
            (long long)m.batch_size,
            (long long)m.seq_len_q,
            (long long)m.seq_len_kv,
            (unsigned long)m.bytes_in,
            (unsigned long)m.bytes_out,
            m.duration_us,
            bw,
            m.stream,
            (unsigned long)m.ts_start_ns,
            (unsigned long)m.ts_end_ns);
  }
  fclose(fp);
}

void PerfRingBuffer::PrintStatsToStdout() {
  std::vector<PerfMeta> records;
  Drain(records);
  auto st = ComputeStats(records);
  printf("\n===== FlagGems PerfTrace Global Stats =====\n");
  printf("Total records: %zu | Dropped: %lu\n", st.count, (unsigned long)drop_count_);
  printf("Duration(us): mean %.3f | min %.3f | max %.3f | p50 %.3f | p90 %.3f | p99 %.3f\n",
         st.mean_us, st.min_us, st.max_us, st.p50_us, st.p90_us, st.p99_us);
  printf("Bandwidth(GB/s): mean %.3f | min %.3f | max %.3f | p50 %.3f | p90 %.3f | p99 %.3f\n",
         st.mean_gb_s, st.min_gb_s, st.max_gb_s, st.p50_gb_s, st.p90_gb_s, st.p99_gb_s);
  auto gstats = ComputeGroupStats(records);
  printf("\n----- Per Kernel Group Stats -----\n");
  for(auto &g : gstats) {
    printf("%-32s cnt:%-6zu dur_mean:%8.3f us bw_mean:%8.3f GB/s p99_dur:%8.3f p99_bw:%8.3f\n",
           g.kernel_name, g.stats.count, g.stats.mean_us, g.stats.mean_gb_s, g.stats.p99_us, g.stats.p99_gb_s);
  }
  printf("===========================================\n\n");
}

#ifdef __CUDACC__
CudaTimer::CudaTimer() {
  auto ret = cudaEventCreate(&start_);
  if(ret != cudaSuccess) {
    start_ = nullptr;
#if FLAGGEMS_PERF_TRACE_WARN
    fprintf(stderr, "[PerfTrace WARN] cudaEventCreate start failed %d\n", (int)ret);
#endif
  }
  ret = cudaEventCreate(&end_);
  if(ret != cudaSuccess) {
    end_ = nullptr;
#if FLAGGEMS_PERF_TRACE_WARN
    fprintf(stderr, "[PerfTrace WARN] cudaEventCreate end failed %d\n", (int)ret);
#endif
  }
}
CudaTimer::~CudaTimer() {
  if(start_) cudaEventDestroy(start_);
  if(end_) cudaEventDestroy(end_);
}
void CudaTimer::Start(cudaStream_t stream) {
  stream_ = stream;
  if(start_) cudaEventRecord(start_, stream_);
}
float CudaTimer::ElapsedUs(bool sync) {
  if(!start_ || !end_) return 0.0f;
  cudaEventRecord(end_, stream_);
  if(sync) cudaEventSynchronize(end_);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start_, end_);
  return ms * 1000.0f;
}
#else
void CudaTimer::Start(void*) {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  start_ns_ = (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
}
float CudaTimer::ElapsedUs(bool) {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  uint64_t now = (uint64_t)ts.tv_sec * 1000000000UL + ts.tv_nsec;
  return (now - start_ns_) / 1000.0f;
}
#endif

#ifdef __CUDACC__
PerfTraceRange::PerfTraceRange(const char* kernel_name,
                               cudaStream_t stream,
                               int64_t batch_size,
                               int64_t seq_len_q,
                               int64_t seq_len_kv,
                               uint64_t bytes_in,
                               uint64_t bytes_out,
                               uint64_t seq_id,
                               bool sync)
    : kernel_name_(kernel_name),
      stream_(stream),
      batch_size_(batch_size),
      seq_len_q_(seq_len_q),
      seq_len_kv_(seq_len_kv),
      bytes_in_(bytes_in),
      bytes_out_(bytes_out),
      seq_id_(seq_id),
      sync_(sync) {
  ts_start_ns_ = GetHostNs();
  timer_.Start(stream_);
}
#else
PerfTraceRange::PerfTraceRange(const char* kernel_name,
                               void* stream,
                               int64_t batch_size,
                               int64_t seq_len_q,
                               int64_t seq_len_kv,
                               uint64_t bytes_in,
                               uint64_t bytes_out,
                               uint64_t seq_id,
                               bool sync)
    : kernel_name_(kernel_name),
      stream_(stream),
      batch_size_(batch_size),
      seq_len_q_(seq_len_q),
      seq_len_kv_(seq_len_kv),
      bytes_in_(bytes_in),
      bytes_out_(bytes_out),
      seq_id_(seq_id),
      sync_(sync) {
  ts_start_ns_ = GetHostNs();
  timer_.Start(stream_);
}
#endif

PerfTraceRange::~PerfTraceRange() {
  float dur = timer_.ElapsedUs(sync_);
  uint64_t ts_end = GetHostNs();
  PerfMeta meta{};
  meta.seq_id = seq_id_;
  meta.kernel_name = kernel_name_;
  meta.stream = stream_;
  meta.batch_size = batch_size_;
  meta.seq_len_q = seq_len_q_;
  meta.seq_len_kv = seq_len_kv_;
  meta.bytes_in = bytes_in_;
  meta.bytes_out = bytes_out_;
  meta.duration_us = dur;
  meta.ts_start_ns = ts_start_ns_;
  meta.ts_end_ns = ts_end;
  PerfRingBuffer::Instance().Push(meta);
}

} // namespace perf
} // namespace flag_gems
