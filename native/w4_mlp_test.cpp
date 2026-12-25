// Exercise Qwen3.8's packed gate/up -> SiluAndMul -> down path with real AWQ weights.
#include "layers/mlp/fused_activation.hpp"
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
constexpr size_t kHidden = 5120;
constexpr size_t kIntermediate = 17408;
constexpr size_t kGroup = 128;
constexpr size_t kRows = 128;

using infinilm::quantization::ParamsMap;
using infinilm::quantization::W4Execution;
using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;

size_t weight_bytes(size_t k, size_t n) {
    if (k % kGroup || n % 8) {
        throw std::invalid_argument("W4 weight shape is not group aligned");
    }
    return k * n / 2 + (k / kGroup) * n * 5 / 2;
}

Tensor read_tensor(Runtime &runtime, std::ifstream &in, Shape shape, DataType dtype) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    std::vector<char> bytes(tensor->nbytes());
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in) {
        throw std::runtime_error("truncated MLP fixture");
    }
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

Tensor forward(Runtime &runtime, const W4Execution &gate_up, const W4Execution &down,
               const Tensor &inputs, size_t rows) {
    auto input = inputs->narrow({{0, 0, rows}});
    auto packed = gate_up.forward(runtime, input, false);
    if (packed->shape() != Shape{rows, 2 * kIntermediate} ||
        packed->dtype() != DataType::kBFloat16 || !packed->is_contiguous()) {
        throw std::runtime_error("unexpected packed gate/up output");
    }
    auto intermediate = Tensor::empty(runtime, {rows, kIntermediate}, DataType::kBFloat16);
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, packed);
    auto output = down.forward(runtime, intermediate, false);
    if (output->shape() != Shape{rows, kHidden} ||
        output->dtype() != DataType::kBFloat16 || !output->is_contiguous()) {
        throw std::runtime_error("unexpected down projection output");
    }
    return output;
}
} // namespace

int main(int argc, char **argv) try {
    using namespace infinilm::runtime;
    if (argc != 3 || std::filesystem::exists(argv[2])) {
        throw std::invalid_argument("usage: test_w4_mlp FIXTURE.bin NEW_OUTPUT.bf16");
    }
    const size_t expected = weight_bytes(kHidden, 2 * kIntermediate) +
                            weight_bytes(kIntermediate, kHidden) + kRows * kHidden * 2;
    if (std::filesystem::file_size(argv[1]) != expected) {
        throw std::invalid_argument("incorrect MLP fixture size");
    }

    std::ifstream in(argv[1], std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto runtime = Runtime::create({Device::Type::kNvidia, 0});
    auto gate_up_raw = read_weights(*runtime, in, kHidden, 2 * kIntermediate);
    auto down_raw = read_weights(*runtime, in, kIntermediate, kHidden);
    auto inputs = read_tensor(*runtime, in, {kRows, kHidden}, DataType::kBFloat16);
    if (in.peek() != EOF) {
        throw std::runtime_error("unexpected trailing MLP fixture bytes");
    }
    const nlohmann::json config{
        {"quant_method", "awq"}, {"bits", 4}, {"group_size", kGroup}, {"version", "gemm"}};
    auto gate_up = W4Execution::prepare(*runtime, gate_up_raw, config, -1);
    auto down = W4Execution::prepare(*runtime, down_raw, config, -1);

    std::vector<char> results;
    nlohmann::json timing;
    for (size_t rows : {size_t{1}, size_t{16}, kRows}) {
        auto output = forward(*runtime, *gate_up, *down, inputs, rows);
        const size_t offset = results.size();
        results.resize(offset + output->nbytes());
        runtime->memcpyD2H(results.data() + offset, output->data(), output->nbytes());
        for (int i = 0; i < 10; ++i) {
            (void)forward(*runtime, *gate_up, *down, inputs, rows);
        }
        runtime->syncStream();
        constexpr int repeats = 20;
        for (int round = 0; round < 9; ++round) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) {
                (void)forward(*runtime, *gate_up, *down, inputs, rows);
            }
            runtime->syncStream();
            const auto elapsed = std::chrono::steady_clock::now() - start;
            timing[std::to_string(rows)].push_back(
                std::chrono::duration<double, std::micro>(elapsed).count() / repeats);
        }
    }
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(results.data(), static_cast<std::streamsize>(results.size()));
    out.close();
    std::puts(timing.dump().c_str());
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "W4 MLP test failed: %s\n", error.what());
    return 1;
}
