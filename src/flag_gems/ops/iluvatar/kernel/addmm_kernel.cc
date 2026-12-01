#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor addmm_kernel(torch::Tensor input, torch::Tensor mat1, torch::Tensor mat2, double beta, double alpha, torch::Tensor out) {
    IluvatarAddmmImpl(
        input.data_ptr(),
        mat1.data_ptr(),
        mat2.data_ptr(),
        out.data_ptr(),
        beta,
        alpha,
        mat1.size(0),
        mat1.size(1),
        mat2.size(1),
        input.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("addmm_kernel", &addmm_kernel, "Iluvatar high-performance addmm kernel");
}
