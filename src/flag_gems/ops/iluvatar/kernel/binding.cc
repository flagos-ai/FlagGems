#include <pybind11/pybind11.h>
#include <stdexcept>

namespace py = pybind11;

void iluvatar_mm(py::object a, py::object b, py::object out);
void iluvatar_addmm(py::object bias, py::object a, py::object b, py::object out);
void iluvatar_bmm(py::object a, py::object b, py::object out);
void iluvatar_conv2d(py::object x, py::object w, py::object bias, py::object stride, py::object padding, py::object dilation, py::object out);
void iluvatar_mm_glu(py::object x, py::object w, py::object out);
void iluvatar_flash_mla(py::object q, py::object k, py::object v, py::object out);
void iluvatar_flash_attn_varlen(py::object q, py::object k, py::object v, py::object cu_seqlens_q, py::object cu_seqlens_k, py::object max_seqlen_q, py::object max_seqlen_k, py::object out);

PYBIND11_MODULE(_iluvatar_ops, m) {
    m.def("mm", &iluvatar_mm);
    m.def("addmm", &iluvatar_addmm);
    m.def("bmm", &iluvatar_bmm);
    m.def("conv2d", &iluvatar_conv2d);
    m.def("mm_glu", &iluvatar_mm_glu);
    m.def("flash_mla", &iluvatar_flash_mla);
    m.def("flash_attn_varlen", &iluvatar_flash_attn_varlen);
}
