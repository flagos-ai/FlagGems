#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;

void iluvatar_flash_mla(py::object q, py::object k, py::object v, py::object out) {
    throw std::runtime_error("Iluvatar flash_mla kernel not implemented yet");
}
