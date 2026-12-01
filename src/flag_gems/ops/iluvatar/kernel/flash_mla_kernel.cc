#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor flash_mla_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor block_table,
    torch::Tensor seq_len,
    double softmax_scale
) {
    auto out = IluvatarFlashMLAImpl(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        block_table.data_ptr(),
        seq_len.data_ptr(),
        softmax_scale,
        q.sizes(),
        q.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_mla_kernel", &flash_mla_kernel, "Iluvatar flash mla kernel for LLM decode");
}
