#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor mm_kernel(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    IluvatarMMImpl(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        a.size(0),
        a.size(1),
        b.size(1),
        a.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm_kernel", &mm_kernel, "Iluvatar high-performance mm kernel");
}
