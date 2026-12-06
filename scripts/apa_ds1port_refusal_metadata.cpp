#include <pybind11/pybind11.h>
#include "tc/autograd.h"

namespace py = pybind11;

PYBIND11_MODULE(_apa_ds1port_refusal_metadata, m) {
  m.def("cuda_metadata", [](const tc::Tensor& cpu, int rows) {
    auto data = cpu.data();
    if (data.device.is_cuda() || (rows >= 0 && (data.ndim() != 4 || rows > data.shape[2])))
      throw std::invalid_argument("expected host storage and in-range row count");
    if (rows >= 0) data.shape[2] = rows;
    data.device = {tc::DeviceType::CUDA, 0};
    auto var = std::make_shared<tc::Variable>();
    var->data = data;
    var->requires_grad = false;
    return tc::Tensor(var);
  }, py::arg("cpu"), py::arg("rows") = -1);
}
