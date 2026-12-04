#include <torch/torch.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;

torch::Tensor addmm_stub(const torch::Tensor& input, const torch::Tensor& m1, const torch::Tensor& m2, double beta, double alpha) {
    return torch::addmm(input, m1, m2, beta, alpha);
}
void bind_addmm(py::module& m) { m.def("addmm", &addmm_stub, "Iluvatar addmm (stub)"); }
