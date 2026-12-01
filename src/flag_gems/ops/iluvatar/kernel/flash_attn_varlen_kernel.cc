#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor flash_attn_varlen_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor cu_seqlens_q,
    torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    double softmax_scale,
    bool causal
) {
    auto out = IluvatarFlashAttnVarlenImpl(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        cu_seqlens_q.data_ptr(),
        cu_seqlens_k.data_ptr(),
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        q.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attn_varlen_kernel", &flash_attn_varlen_kernel, "Iluvatar varlen flash attention kernel");
}
