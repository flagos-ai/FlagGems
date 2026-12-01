#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor mm_glu_kernel(torch::Tensor x, torch::Tensor weight, torch::optional<torch::Tensor> bias_opt) {
    void* bias_ptr = nullptr;
    if (bias_opt.has_value()) {
        bias_ptr = bias_opt.value().data_ptr();
    }
    auto out = IluvatarMMGluImpl(
        x.data_ptr(),
        weight.data_ptr(),
        bias_ptr,
        x.sizes(),
        weight.sizes(),
        x.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm_glu_kernel", &mm_glu_kernel, "Iluvatar high-performance mm+SwiGLU fused kernel");
}
