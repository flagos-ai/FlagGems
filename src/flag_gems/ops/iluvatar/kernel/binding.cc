#include <torch/extension.h>
torch::Tensor iluvatar_mm(torch::Tensor a, torch::Tensor b);
torch::Tensor iluvatar_addmm(torch::Tensor input, torch::Tensor m1, torch::Tensor m2, double beta, double alpha);
torch::Tensor iluvatar_bmm(torch::Tensor a, torch::Tensor b);
torch::Tensor iluvatar_conv2d(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups
);
torch::Tensor iluvatar_mm_glu(torch::Tensor a, torch::Tensor b);
torch::Tensor iluvatar_flash_mla(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, float softmax_scale, bool causal
);
torch::Tensor iluvatar_flash_attn_varlen(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor cu_seqlens_q, torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q, int64_t max_seqlen_k,
    float softmax_scale, bool causal
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm", &iluvatar_mm, "Iluvatar native mm");
    m.def("addmm", &iluvatar_addmm, "Iluvatar native addmm");
    m.def("bmm", &iluvatar_bmm, "Iluvatar native bmm");
    m.def("conv2d", &iluvatar_conv2d, "Iluvatar native conv2d");
    m.def("mm_glu", &iluvatar_mm_glu, "Iluvatar fused mm-glu");
    m.def("flash_mla", &iluvatar_flash_mla, "Iluvatar flash mla");
    m.def("flash_attn_varlen", &iluvatar_flash_attn_varlen, "Iluvatar varlen flash attention");
}
