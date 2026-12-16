#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;

void iluvatar_flash_attn_varlen(py::object q, py::object k, py::object v, py::object cu_seqlens_q, py::object cu_seqlens_k, py::object max_seqlen_q, py::object max_seqlen_k, py::object out) {
    throw std::runtime_error("Iluvatar flash_attn_varlen kernel not implemented yet");
}
