#include <torch/torch.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

// TODO: Iluvatar native high-performance kernel entry
torch::Tensor mm_stub(const torch::Tensor& a, const torch::Tensor& b) {
    return torch::matmul(a, b);
}
void bind_mm(py::module& m) { m.def("mm", &mm_stub, "Iluvatar mm (stub)"); }
