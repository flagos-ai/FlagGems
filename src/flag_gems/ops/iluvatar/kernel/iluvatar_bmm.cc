#include <torch/torch.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

torch::Tensor bmm_stub(const torch::Tensor& a, const torch::Tensor& b) {
    return torch::bmm(a, b);
}
void bind_bmm(py::module& m) { m.def("bmm", &bmm_stub, "Iluvatar bmm (stub)"); }
