#pragma once
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
constexpr size_t kHidden = 5120, kIntermediate = 17408, kGroup = 128, kRows = 128;
using infinilm::quantization::ParamsMap;
using infinilm::quantization::W4Execution;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;

size_t weight_bytes(size_t k, size_t n) {
    if (k % kGroup || n % 8) throw std::invalid_argument("unaligned W4 shape");
    return k * n / 2 + (k / kGroup) * n * 5 / 2;
}

Tensor read_tensor(Runtime &runtime, std::ifstream &in, Shape shape, DataType dtype) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    std::vector<char> bytes(tensor->nbytes());
    if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("truncated W4 fixture");
    runtime.memcpyH2D(tensor->data(), bytes.data(), bytes.size(), false);
    return tensor;
}

ParamsMap read_weights(Runtime &runtime, std::ifstream &in, size_t k, size_t n) {
    ParamsMap raw;
    raw["qweight"] = read_tensor(runtime, in, {k, n / 8}, DataType::kInt32);
    raw["qzeros"] = read_tensor(runtime, in, {k / kGroup, n / 8}, DataType::kInt32);
    raw["scales"] = read_tensor(runtime, in, {k / kGroup, n}, DataType::kBFloat16);
    return raw;
}

template <typename Fn>
double measure(Runtime &runtime, Fn &&fn) {
    constexpr int repeats = 20;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) (void)fn();
    runtime.syncStream();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::micro>(elapsed).count() / repeats;
}
} // namespace
