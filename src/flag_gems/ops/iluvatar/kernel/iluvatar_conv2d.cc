#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;

void iluvatar_conv2d(py::object x, py::object w, py::object bias, py::object stride, py::object padding, py::object dilation, py::object out) {
    throw std::runtime_error("Iluvatar conv2d kernel not implemented yet");
}
