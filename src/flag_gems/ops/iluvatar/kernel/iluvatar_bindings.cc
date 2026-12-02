#include <pybind11/pybind11.h>
namespace py = pybind11;

void bind_mm(py::module& m);
void bind_addmm(py::module& m);
void bind_bmm(py::module& m);
void bind_conv2d(py::module& m);
void bind_mm_glu(py::module& m);
void bind_flash_mla(py::module& m);
void bind_flash_attn_varlen(py::module& m);

PYBIND11_MODULE(iluvatar_kernels, m) {
    m.doc() = "Iluvatar backend kernel stubs for FlagGems";
    bind_mm(m);
    bind_addmm(m);
    bind_bmm(m);
    bind_conv2d(m);
    bind_mm_glu(m);
    bind_flash_mla(m);
    bind_flash_attn_varlen(m);
}
