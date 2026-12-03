#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

static float unpack(std::uint16_t word) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
}

// IEEE 754-2008 fusedMultiplyAdd. ENG7 A4 replays the product's lane and tree order.
extern "C" void eng7_host(const std::uint16_t* q, const std::uint16_t* k,
                          float* out, int n, int d, float scale) {
  for (int i = 0; i < n; ++i) {
    float partial[32]{};
    std::size_t base = static_cast<std::size_t>(i) * d;
    for (int lane = 0; lane < 32; ++lane) {
      for (int x = lane; x < d; x += 32)
        partial[lane] = std::fma(unpack(q[base + x]), unpack(k[base + x]), partial[lane]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      for (int lane = 0; lane < offset; ++lane)
        partial[lane] += partial[lane + offset];
    }
    out[i] = partial[0] * scale;
  }
}
