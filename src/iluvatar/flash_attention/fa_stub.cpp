#include "fa_kernel.h"
#include "flag_gems/perf_trace.hpp"
#include <cstdio>
#include <unistd.h>

#if defined(FLAG_GEMS_ILUVATAR)
#include <bilu.h>
#endif

namespace flag_gems {
namespace iluvatar {

void flash_attention_fwd(
    void* out,
    const void* q,
    const void* k,
    const void* v,
    const void* softmax_lse,
    int64_t batch_size,
    int64_t seq_len_q,
    int64_t seq_len_kv,
    int64_t head_dim,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    float softmax_scale,
    bool is_causal,
#if defined(FLAG_GEMS_ILUVATAR)
    biStream_t stream
#else
    void* stream
#endif
) {
    // 计算访存字节：FP16示例，后续可增加dtype分支
    uint64_t elem_size = 2;
    uint64_t bytes_q = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_k = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;
    uint64_t bytes_v = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;
    uint64_t bytes_out = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_lse = softmax_lse ? (batch_size * num_heads_q * seq_len_q * 4ULL) : 0ULL;
    uint64_t bytes_in = bytes_q + bytes_k + bytes_v;
    uint64_t bytes_out_total = bytes_out + bytes_lse;

    // perf trace 埋点
    FLAGGEMS_PERF_TRACE_RANGE_BW(
        "iluvatar_flash_attn_fwd",
        stream,
        batch_size,
        seq_len_q,
        seq_len_kv,
        bytes_in,
        bytes_out_total
    );

#if defined(FLAG_GEMS_ILUVATAR)
    // TODO: 替换成真实 bilu flash attention / custom kernel launch
    // biLaunchKernel(...);
    // biStreamSynchronize(stream);
#else
    // host stub 模拟延迟，方便调试 perf
    usleep(1200);
#endif
}

} // namespace iluvatar
} // namespace flag_gems
