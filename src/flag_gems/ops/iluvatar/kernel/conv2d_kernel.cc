#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor conv2d_kernel(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    auto out = IluvatarConv2dImpl(
        x.data_ptr(),
        weight.data_ptr(),
        bias.defined() ? bias.data_ptr() : nullptr,
        stride, padding, dilation, groups,
        x.sizes(), weight.sizes(),
        x.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv2d_kernel", &conv2d_kernel, "Iluvatar high-performance conv2d kernel");
}
