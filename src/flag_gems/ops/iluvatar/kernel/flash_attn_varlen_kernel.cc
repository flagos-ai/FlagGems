#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_flash_attn_varlen(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor cu_seqlens_q, torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q, int64_t max_seqlen_k,
    float softmax_scale, bool causal
) {
    TORCH_CHECK(q.device().type() == c10::kIluvatar);
    auto out = torch::empty_like(q);
    iluvatarLaunchVarlenFlashAttn(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        cu_seqlens_q.data_ptr<int64_t>(), cu_seqlens_k.data_ptr<int64_t>(),
        max_seqlen_q, max_seqlen_k, softmax_scale, causal, q.scalar_type()
    );
    return out;
}
