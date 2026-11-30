#include "flag_gems/perf_trace.hpp"
#include <mutex>
#include <cstdio>
#include <random>
#include <algorithm>
#include <cstring>
#include <map>
#include <ctime>
#include <filesystem>

#if defined(FLAG_GEMS_ILUVATAR)
#  include <bilu.h>
#endif

#if FLAGGEMS_PERF_TRACE_JSON_SUPPORT
#include <nlohmann/json.hpp>
using json = nlohmann::json;
#endif

namespace flag_gems {
namespace perf {

uint64_t GetHostNs() {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec)*1000000000UL + static_cast<uint64_t>(ts.tv_nsec);
}

static uint64_t GetRngSeed() {
  std::random_device rd;
  try {
    return rd();
  } catch (...) {
    return GetHostNs();
  }
}

namespace {
std::mutex mtx_global;
}

PerfRingBuffer& PerfRingBuffer::Instance() {
  static PerfRingBuffer inst;
  return inst;
}

PerfRingBuffer::PerfRingBuffer() = default;
PerfRingBuffer::~PerfRingBuffer() {
  if ( ! cfg_.auto_dump_path.empty()) {
    DumpCsv(cfg_.auto_dump_path);
  }
}

void PerfRingBuffer::Configure(const TraceConfig& cfg) {
  std::lock_guard<std::mutex> lk(mtx_);
  cfg_ = cfg;
  ring_.resize(cfg.capacity);
  head_ = 0;
  tail_ = 0;
}

bool PerfRingBuffer::IsCudaGraphMode() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return cfg_.cuda_graph_mode;
}

bool PerfRingBuffer::Push(const PerfMeta& meta) {
  std::lock_guard<std::mutex> lk(mtx_);
  total_push_++;
  if (cfg_.sample_rate < 1.0f) {
    static std::mt19937 rng(GetRngSeed());
    std::uniform_real_distribution<float> dist(0.0f,1.0f);
    if (dist(rng) > cfg_.sample_rate) {
      return true;
    }
  }
  size_t cap = ring_.size();
  if (cap == 0) return false;
  size_t next = (tail_ + 1) % cap;
  if (next == head_) {
    drop_cnt_++;
    return false;
  }
  ring_[tail_] = meta;
  tail_ = next;
  if (cfg_.alert_threshold_us > 0 && meta.latency_us > cfg_.alert_threshold_us && cfg_.alert_cb) {
    cfg_.alert_cb(meta, cfg_.alert_threshold_us);
  }
  return true;
}

size_t PerfRingBuffer::Drain(std::vector<PerfMeta>& out) {
  std::lock_guard<std::mutex> lk(mtx_);
  out.clear();
  while (head_ != tail_) {
    out.push_back(ring_[head_]);
    head_ = (head_ + 1) % ring_.size();
  }
  return out.size();
}

void PerfRingBuffer::Clear() {
  std::lock_guard<std::mutex> lk(mtx_);
  head_ = 0;
  tail_ = 0;
  drop_cnt_ = 0;
}

uint64_t PerfRingBuffer::TotalCount() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return total_push_;
}
uint64_t PerfRingBuffer::DropCount() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return drop_cnt_;
}

PerfStats PerfRingBuffer::ComputeStats(const std::vector<PerfMeta>& records) {
  PerfStats st{};
  st.count = records.size();
  if (st.count == 0) return st;
  std::vector<double> lat;
  double total_bytes = 0;
  for(auto &r : records) {
    lat.push_back(r.latency_us);
    total_bytes += r.bytes_in + r.bytes_out;
  }
  std::sort(lat.begin(), lat.end());
  st.min_us = lat.front();
  st.max_us = lat.back();
  st.avg_us = [&](){double s=0;for(auto x:lat)s+=x;return s/lat.size();}();
  auto pct = [&](double p) {
    int idx = static_cast<int>(p*(lat.size()-1));
    return lat[idx];
  };
  st.p50_us = pct(0.50);
  st.p90_us = pct(0.90);
  st.p99_us = pct(0.99);
  st.total_bytes = total_bytes;
  if(st.avg_us > 1e-9) {
    st.bw_gbps = (total_bytes * 8.0) / (st.avg_us / 1e6) / 1e9;
  }
  return st;
}

std::vector<KernelGroupStats> PerfRingBuffer::ComputeGroupStats(const std::vector<PerfMeta>& records) {
  std::map<std::string, std::vector<PerfMeta>> groups;
  for(auto &r : records) {
    groups[r.kernel_name].push_back(r);
  }
  std::vector<KernelGroupStats> res;
  for(auto &kv : groups) {
    KernelGroupStats g;
    g.name = kv.first;
    g.stats = ComputeStats(kv.second);
    res.push_back(g);
  }
  return res;
}

void PerfRingBuffer::DumpCsv(const std::string& path, bool with_stats, bool with_group) {
  std::vector<PerfMeta> rec;
  Drain(rec);
  FILE* f = fopen(path.c_str(), "w");
  if( ! f) return;
  fprintf(f,"seq_id,kernel_name,batch,seq_q,seq_kv,bytes_in,bytes_out,lat_us,ts_us\n");
  for(auto &r : rec) {
    fprintf(f,"%lu,%s,%lld,%lld,%lld,%lu,%lu,%.3f,%.3f\n",
      r.seq_id, r.kernel_name, r.batch_size, r.seq_len_q, r.seq_len_kv,
      r.bytes_in, r.bytes_out, r.latency_us, r.timestamp_us);
  }
  if(with_stats) {
    auto st = ComputeStats(rec);
    fprintf(f,"\n[Summary],count,min,max,avg,p50,p90,p99,total_bytes,bw_gbps\n");
    fprintf(f,",%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f\n",
      st.count, st.min_us, st.max_us, st.avg_us, st.p50_us, st.p90_us, st.p99_us, st.total_bytes, st.bw_gbps);
  }
  if(with_group) {
    auto gs = ComputeGroupStats(rec);
    fprintf(f,"\n[Group],name,count,min,max,avg,p50,p90,p99,total_bytes,bw_gbps\n");
    for(auto &g : gs) {
      fprintf(f,",%s,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f\n",
        g.name.c_str(), g.stats.count, g.stats.min_us, g.stats.max_us, g.stats.avg_us,
        g.stats.p50_us, g.stats.p90_us, g.stats.p99_us, g.stats.total_bytes, g.stats.bw_gbps);
    }
  }
  fclose(f);
}

#if FLAGGEMS_PERF_TRACE_JSON_SUPPORT
void PerfRingBuffer::DumpJson(const std::string& path, bool with_stats, bool with_group) {
  std::vector<PerfMeta> rec;
  Drain(rec);
  json j;
  json j_rec = json::array();
  for(auto &r : rec) {
    j_rec.push_back({
      {"seq_id", r.seq_id},
      {"kernel", r.kernel_name},
      {"batch", r.batch_size},
      {"seq_q", r.seq_len_q},
      {"seq_kv", r.seq_len_kv},
      {"bytes_in", r.bytes_in},
      {"bytes_out", r.bytes_out},
      {"lat_us", r.latency_us},
      {"ts_us", r.timestamp_us}
    });
  }
  j["records"] = j_rec;
  if(with_stats) {
    auto st = ComputeStats(rec);
    j["summary"] = {
      {"count", st.count}, {"min", st.min_us}, {"max", st.max_us}, {"avg", st.avg_us},
      {"p50", st.p50_us}, {"p90", st.p90_us}, {"p99", st.p99_us},
      {"total_bytes", st.total_bytes}, {"bw_gbps", st.bw_gbps}
    };
  }
  if(with_group) {
    auto gs = ComputeGroupStats(rec);
    json jg = json::array();
    for(auto &g : gs) {
      jg.push_back({
        {"name", g.name},
        {"count", g.stats.count}, {"min", g.stats.min_us}, {"max", g.stats.max_us}, {"avg", g.stats.avg_us},
        {"p50", g.stats.p50_us}, {"p90", g.stats.p90_us}, {"p99", g.stats.p99_us},
        {"total_bytes", g.stats.total_bytes}, {"bw_gbps", g.stats.bw_gbps}
      });
    }
    j["groups"] = jg;
  }
  std::ofstream(path) << j.dump(2);
}
#endif

void PerfRingBuffer::PrintStdout() {
  std::vector<PerfMeta> rec;
  Drain(rec);
  auto st = ComputeStats(rec);
  auto gs = ComputeGroupStats(rec);
  printf("==== PerfTrace Summary ====\n");
  printf("count:%zu min:%.2f us max:%.2f us avg:%.2f us p50:%.2f p90:%.2f p99:%.2f bw:%.2f GB/s\n",
    st.count, st.min_us, st.max_us, st.avg_us, st.p50_us, st.p90_us, st.p99_us, st.bw_gbps);
  for(auto &g : gs) {
    printf("  [%s] cnt:%zu avg:%.2f p99:%.2f\n", g.name.c_str(), g.stats.count, g.stats.avg_us, g.stats.p99_us);
  }
}

#if FLAG_GEMS_CUDA
CudaTimer::CudaTimer(bool graph_mode) : graph_mode_(graph_mode) {
  auto ret = cudaEventCreate(&start_);
  if(ret != cudaSuccess) start_ = nullptr;
  ret = cudaEventCreate(&end_);
  if(ret != cudaSuccess) end_ = nullptr;
}
CudaTimer::~CudaTimer() {
  if (start_) cudaEventDestroy(start_);
  if (end_) cudaEventDestroy(end_);
}
void CudaTimer::Start(cudaStream_t stream) {
  stream_ = stream;
  if (start_) cudaEventRecord(start_, stream_);
}
float CudaTimer::ElapsedUs(bool allow_sync) {
  if ( ! start_ || ! end_) return 0.0f;
  cudaEventRecord(end_, stream_);
  if (allow_sync && ! graph_mode_) cudaEventSynchronize(end_);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start_, end_);
  return ms * 1000.0f;
}
#elif defined(FLAG_GEMS_ILUVATAR)
CudaTimer::CudaTimer(bool graph_mode) : graph_mode_(graph_mode) {
  biStatus_t ret = biEventCreate(&start_);
  if(ret != BI_STATUS_SUCCESS) start_ = nullptr;
  ret = biEventCreate(&end_);
  if(ret != BI_STATUS_SUCCESS) end_ = nullptr;
}
CudaTimer::~CudaTimer() {
  if (start_) biEventDestroy(start_);
  if (end_) biEventDestroy(end_);
}
void CudaTimer::Start(biStream_t stream) {
  stream_ = stream;
  if (start_) biEventRecord(start_, stream_);
}
float CudaTimer::ElapsedUs(bool allow_sync) {
  if ( ! start_ || ! end_) return 0.0f;
  biEventRecord(end_, stream_);
  if (allow_sync && ! graph_mode_) biEventSynchronize(end_);
  float ms = 0.0f;
  biEventElapsedTime(&ms, start_, end_);
  return ms * 1000.0f;
}
#else
void CudaTimer::Start(void*) {
  start_ns_ = GetHostNs();
}
float CudaTimer::ElapsedUs(bool) {
  uint64_t now = GetHostNs();
  return static_cast<float>((now - start_ns_) / 1000.0);
}
#endif

#if FLAG_GEMS_CUDA
PerfTraceRange::PerfTraceRange(const char* kernel_name, cudaStream_t stream,
    int64_t batch_size, int64_t seq_q, int64_t seq_kv, uint64_t bin, uint64_t bout) {
  meta_.kernel_name = kernel_name;
  meta_.stream = stream;
  meta_.batch_size = batch_size;
  meta_.seq_len_q = seq_q;
  meta_.seq_len_kv = seq_kv;
  meta_.bytes_in = bin;
  meta_.bytes_out = bout;
  meta_.timestamp_us = static_cast<double>(GetHostNs()) / 1000.0;
  timer_.Start(stream);
}
#elif defined(FLAG_GEMS_ILUVATAR)
PerfTraceRange::PerfTraceRange(const char* kernel_name, biStream_t stream,
    int64_t batch_size, int64_t seq_q, int64_t seq_kv, uint64_t bin, uint64_t bout) {
  meta_.kernel_name = kernel_name;
  meta_.stream = stream;
  meta_.batch_size = batch_size;
  meta_.seq_len_q = seq_q;
  meta_.seq_len_kv = seq_kv;
  meta_.bytes_in = bin;
  meta_.bytes_out = bout;
  meta_.timestamp_us = static_cast<double>(GetHostNs()) / 1000.0;
  timer_.Start(stream);
}
#else
PerfTraceRange::PerfTraceRange(const char* kernel_name, void* stream,
    int64_t batch_size, int64_t seq_q, int64_t seq_kv, uint64_t bin, uint64_t bout) {
  meta_.kernel_name = kernel_name;
  meta_.stream = stream;
  meta_.batch_size = batch_size;
  meta_.seq_len_q = seq_q;
  meta_.seq_len_kv = seq_kv;
  meta_.bytes_in = bin;
  meta_.bytes_out = bout;
  meta_.timestamp_us = static_cast<double>(GetHostNs()) / 1000.0;
  timer_.Start(stream);
}
#endif

PerfTraceRange::~PerfTraceRange() {
  float dur_us = timer_.ElapsedUs( ! PerfRingBuffer::Instance().IsCudaGraphMode());
  meta_.latency_us = dur_us;
  static uint64_t seq = 0;
  meta_.seq_id = ++seq;
  PerfRingBuffer::Instance().Push(meta_);
}

} // namespace perf
} // namespace flag_gems
