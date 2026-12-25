// Compare separate gate/up W4 calls with one packed gate/up call on real weights.
#include "layers/mlp/fused_activation.hpp"
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdint>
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
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;

size_t weight_bytes(size_t k, size_t n) {
    return k * n / 2 + (k / kGroup) * n * 5 / 2;
}

Tensor read_tensor(Runtime &runtime, std::ifstream &in, Shape shape, DataType dtype) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    std::vector<char> bytes(tensor->nbytes());
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("truncated MLP fixture");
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

ParamsMap slice_weights(Runtime &runtime, const ParamsMap &raw, size_t start, size_t width) {
    ParamsMap part;
    for (const auto &entry : raw) {
        const size_t pack = entry.first == "scales" ? 1 : 8;
        const auto &src = entry.second;
        const auto shape = src->shape();
        const size_t offset = start / pack;
        const size_t columns = width / pack;
        auto view = src->narrow({{shape.size() - 1, offset, columns}});
        auto dst = Tensor::empty(runtime, view->shape(), src->dtype());
        const size_t pitch = columns * src->element_size();
        const size_t rows = src->numel() / shape.back();
        const auto err = cudaMemcpy2DAsync(dst->data(), pitch, view->data(),
                                           shape.back() * src->element_size(), pitch, rows,
                                           cudaMemcpyDeviceToDevice, runtime.stream());
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
        part[entry.first] = dst;
    }
    return part;
}

void append_output(Runtime &runtime, const Tensor &output, std::vector<char> &bytes) {
    const size_t offset = bytes.size();
    bytes.resize(offset + output->nbytes());
    runtime.memcpyD2H(bytes.data() + offset, output->data(), output->nbytes());
}

Tensor pack_gate_up(Runtime &runtime, const Tensor &gate, const Tensor &up) {
    const auto shape = gate->shape();
    if (shape != up->shape() || gate->dtype() != DataType::kBFloat16 ||
        up->dtype() != DataType::kBFloat16 || !gate->is_contiguous() || !up->is_contiguous()) {
        throw std::runtime_error("invalid separate gate/up outputs");
    }
    const size_t rows = shape[0];
    const size_t half_pitch = kIntermediate * sizeof(uint16_t);
    const size_t full_pitch = 2 * half_pitch;
    auto packed = Tensor::empty(runtime, {rows, 2 * kIntermediate}, DataType::kBFloat16);
    auto copy = [&](void *dst, const Tensor &src) {
        const auto err = cudaMemcpy2DAsync(dst, full_pitch, src->data(), half_pitch, half_pitch,
                                           rows, cudaMemcpyDeviceToDevice, runtime.stream());
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    copy(packed->data(), gate);
    copy(packed->data() + half_pitch, up);
    return packed;
}

Tensor separate_forward(Runtime &runtime, const W4Execution &gate, const W4Execution &up,
                        const W4Execution &down, const Tensor &inputs, size_t rows) {
    auto input = inputs->narrow({{0, 0, rows}});
    auto packed = pack_gate_up(runtime, gate.forward(runtime, input, false),
                               up.forward(runtime, input, false));
    auto intermediate = Tensor::empty(runtime, {rows, kIntermediate}, DataType::kBFloat16);
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, packed);
    return down.forward(runtime, intermediate, false);
}

Tensor packed_forward(Runtime &runtime, const W4Execution &gate_up, const W4Execution &down,
                      const Tensor &inputs, size_t rows) {
    auto input = inputs->narrow({{0, 0, rows}});
    auto packed = gate_up.forward(runtime, input, false);
    auto intermediate = Tensor::empty(runtime, {rows, kIntermediate}, DataType::kBFloat16);
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, packed);
    return down.forward(runtime, intermediate, false);
}

void check_output(const Tensor &output, size_t rows) {
    if (output->shape() != Shape{rows, kHidden} || output->dtype() != DataType::kBFloat16 ||
        !output->is_contiguous()) {
        throw std::runtime_error("unexpected MLP output layout");
    }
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

int main(int argc, char **argv) try {
    if (argc != 3 || std::filesystem::exists(argv[2])) {
        throw std::invalid_argument("usage: test_w4_mlp_pair FIXTURE.bin NEW_OUTPUT.bin");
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
    if (in.peek() != EOF) throw std::runtime_error("unexpected trailing MLP fixture bytes");

    const auto gate_raw = slice_weights(*runtime, gate_up_raw, 0, kIntermediate);
    const auto up_raw = slice_weights(*runtime, gate_up_raw, kIntermediate, kIntermediate);
    const nlohmann::json config{
        {"quant_method", "awq"}, {"bits", 4}, {"group_size", kGroup}, {"version", "gemm"}};
    auto gate = W4Execution::prepare(*runtime, gate_raw, config, -1);
    auto up = W4Execution::prepare(*runtime, up_raw, config, -1);
    auto gate_up = W4Execution::prepare(*runtime, gate_up_raw, config, -1);
    auto down = W4Execution::prepare(*runtime, down_raw, config, -1);

    std::vector<char> outputs;
    nlohmann::json timing;
    for (size_t rows : {size_t{1}, size_t{16}, kRows}) {
        auto separate = separate_forward(*runtime, *gate, *up, *down, inputs, rows);
        auto packed = packed_forward(*runtime, *gate_up, *down, inputs, rows);
        check_output(separate, rows);
        check_output(packed, rows);
        append_output(*runtime, separate, outputs);
        append_output(*runtime, packed, outputs);
        auto run_separate = [&] { return separate_forward(*runtime, *gate, *up, *down, inputs, rows); };
        auto run_packed = [&] { return packed_forward(*runtime, *gate_up, *down, inputs, rows); };
        for (int i = 0; i < 10; ++i) {
            (void)run_separate();
            (void)run_packed();
        }
        runtime->syncStream();
        for (int round = 0; round < 9; ++round) {
            const auto key = std::to_string(rows);
            if (round % 2) {
                timing["packed_us"][key].push_back(measure(*runtime, run_packed));
                timing["separate_us"][key].push_back(measure(*runtime, run_separate));
            } else {
                timing["separate_us"][key].push_back(measure(*runtime, run_separate));
                timing["packed_us"][key].push_back(measure(*runtime, run_packed));
            }
        }
    }
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(outputs.data(), static_cast<std::streamsize>(outputs.size()));
    out.close();
    std::puts(timing.dump().c_str());
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "W4 MLP paired test failed: %s\n", error.what());
    return 1;
}
