#include <pybind11/pybind11.h>
#include "tc/autograd.h"

PYBIND11_MODULE(_ds1def_host, module) {
  module.def("descriptor", [](const tc::Tensor& host) {
    auto variable = std::make_shared<tc::Variable>();
    variable->data = host.data();
    variable->data.device = tc::Device{tc::DeviceType::CUDA, 0};
    variable->requires_grad = false;
    return tc::Tensor(std::move(variable));
  });
}
