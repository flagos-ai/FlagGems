#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;

void iluvatar_mm_glu(py::object x, py::object w, py::object out) {
    throw std::runtime_error("Iluvatar mm_glu kernel not implemented yet");
}
