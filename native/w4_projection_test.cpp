// Qwen3.8 W4 projections. Fixtures and numerical checks: agent_mvp/edge_w4_probe.py.
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

struct Binding {
    size_t k, n;
    std::shared_ptr<const infinilm::quantization::W4Execution> op;
};

static const std::vector<std::pair<size_t, size_t>> widths{
    {5120, 2048}, {5120, 2048}, {5120, 6144}, {5120, 6144},
    {6144, 5120}, {5120, 17408}, {5120, 17408}, {17408, 5120}};

static Binding load_slot(infinilm::runtime::Runtime &rt, const nlohmann::json &config, size_t id,
                         std::vector<char> *reuse);

// Little-endian uint16 rows + uint16 projection slot, then BF16 input.
// Slot zero preserves the original single-projection uint32 row header.
static void stream_projection(infinilm::runtime::Runtime &rt,
                              const std::vector<Binding> &bindings, const nlohmann::json *stack = nullptr,
                              bool tune = false) {
    using namespace infinilm::runtime;
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0)
        throw std::runtime_error("cannot set binary pipe mode");
#endif
    Binding current{};
    std::vector<Binding> pinned(9 * 8);
    std::vector<char> scratch;
    size_t mode = 0;
    for (;;) {
        uint32_t header = 0;
        if (!std::cin.read(reinterpret_cast<char *>(&header), sizeof(header))) {
            if (std::cin.eof() && std::cin.gcount() == 0) return;
            throw std::runtime_error("short row count");
        }
        const size_t m = header & 0xffff;
        if (tune && (header >> 16) == 0xffff && m <= 3) {
            // Keep the same warmed weights allocated during both sides of a timing pair.
            mode = m;
            current = {};
            if (!std::cout.put(static_cast<char>(mode)).flush()) throw std::runtime_error("mode ack failed");
            continue;
        }
        if (m == 0 || m > 128) throw std::invalid_argument("invalid row count");
        const size_t id = header >> 16;
        if (stack) {
            current = {};
            const size_t keep = mode == 1 ? 4 : mode == 2 ? 8 : 0;
            if (keep && id / 8 <= keep) {
                auto &slot = pinned.at(id);
                if (!slot.op) {
                    size_t free = 0, total = 0;
                    if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < (size_t(1536) << 20))
                        throw std::runtime_error("insufficient free GPU memory to pin weights");
                    slot = load_slot(rt, *stack, id, nullptr);
                }
                current = slot;
            } else {
                current = load_slot(rt, *stack, id, mode == 3 ? &scratch : nullptr);
            }
        }
        const auto &[k, n, op] = stack ? current : bindings.at(id);
        auto x = Tensor::empty(rt, {m, k}, DataType::kBFloat16);
        std::vector<char> buf(x->nbytes());
        if (!std::cin.read(buf.data(), buf.size())) throw std::runtime_error("short BF16 input");
        rt.memcpyH2D(x->data(), buf.data(), buf.size(), false);
        auto y = op->forward(rt, x, false);
        if (y->shape() != Shape{m, n} || y->dtype() != DataType::kBFloat16 || !y->is_contiguous())
            throw std::runtime_error("invalid BF16 output");
        buf.resize(y->nbytes());
        rt.memcpyD2H(buf.data(), y->data(), buf.size());
        if (!std::cout.write(buf.data(), buf.size()).flush()) throw std::runtime_error("pipe write failed");
    }
}

// Measure the mixed AWQ route (QKV + Z) against one packed projection.
// Both return two contiguous tensors, as required by the downstream operators.
static void compare_qkvz(infinilm::runtime::Runtime &rt, const infinilm::quantization::ParamsMap &raw,
                         const infinilm::runtime::Tensor &x, const nlohmann::json &config, const char *path) {
    using namespace infinilm::runtime;
    using namespace infinilm::quantization;
    constexpr size_t qkv = 10240, z = 6144;
    auto slice = [&](const Tensor &src, size_t start, size_t width) {
        auto shape = src->shape();
        auto view = src->narrow({{shape.size()-1, start, width}});
        const auto rows = src->numel() / shape.back();
        if (rows == 1) {
            return view->view({width})->view(view->shape());
        }
        auto dst = Tensor::empty(rt, view->shape(), src->dtype());
        const auto pitch = width * src->element_size();
        auto err = cudaMemcpy2DAsync(dst->data(), pitch, view->data(), shape.back() * src->element_size(),
                                     pitch, rows, cudaMemcpyDeviceToDevice, rt.stream());
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
        return dst;
    };
    auto prepare = [&](size_t start, size_t width) {
        ParamsMap part;
        for (auto &entry : raw) {
            const size_t pack = entry.first == "scales" ? 1 : 8;
            part[entry.first] = slice(entry.second, start/pack, width/pack);
        }
        return W4Execution::prepare(rt, part, config, -1);
    };
    auto first = prepare(0, qkv);
    auto second = prepare(qkv, z);
    auto joint = W4Execution::prepare(rt, raw, config, -1);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    nlohmann::json timing;
    for (size_t m : {1, 16, 128}) {
        auto input = x->narrow({{0, 0, m}})->view({1, m, 5120});
        auto run = [&](bool fused) -> std::pair<Tensor, Tensor> {
            if (!fused) {
                return {first->forward(rt, input, false), second->forward(rt, input, false)};
            }
            auto y = joint->forward(rt, input, false);
            return {slice(y, 0, qkv), slice(y, qkv, z)};
        };
        for (bool fused : {false, true}) {
            auto pair = run(fused);
            auto save = [&](const Tensor &y, size_t width) {
                if (y->shape() != Shape{1, m, width} || y->dtype() != DataType::kBFloat16 || !y->is_contiguous()) {
                    throw std::runtime_error("incorrect QKV/Z output layout");
                }
                std::vector<char> bytes(y->nbytes());
                rt.memcpyD2H(bytes.data(), y->data(), bytes.size());
                out.write(bytes.data(), bytes.size());
            };
            save(pair.first, qkv);
            save(pair.second, z);
        }
        for (int i = 0; i < 10; ++i) {
            run(false);
            run(true);
        }
        rt.syncStream();
        constexpr int repeats = 20;
        for (int round = 0; round < 9; ++round) {
            for (int side : {0, 1}) {
                const bool fused = (round + side) % 2;
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) {
                    run(fused);
                }
                rt.syncStream();
                auto elapsed = std::chrono::steady_clock::now() - start;
                timing[fused ? "candidate_us" : "baseline_us"][std::to_string(m)].push_back(
                    std::chrono::duration<double, std::micro>(elapsed).count() / repeats);
            }
        }
    }
    out.close();
    std::puts(timing.dump().c_str());
}

static auto read_fixture(infinilm::runtime::Runtime &rt, const char *path, size_t k, size_t n,
                         bool weights_only = false, std::vector<char> *reuse = nullptr) {
    using namespace infinilm::runtime;
    using namespace infinilm::quantization;
    constexpr size_t group = 128;
    if (std::filesystem::file_size(path) != k*n/2 + (k/group)*n*5/2 + (weights_only ? 0 : 128*k*2)) {
        throw std::invalid_argument("incorrect fixture size for K,N");
    }
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto read = [&](Shape shape, DataType dtype) {
        auto tensor = Tensor::empty(rt, shape, dtype);
        std::vector<char> local;
        auto &bytes = reuse ? *reuse : local;
        if (bytes.size() < tensor->nbytes()) bytes.resize(tensor->nbytes());
        in.read(bytes.data(), tensor->nbytes());
        rt.memcpyH2D(tensor->data(), bytes.data(), tensor->nbytes(), false);
        return tensor;
    };
    ParamsMap raw;
    raw["qweight"] = read({k, n / 8}, DataType::kInt32);
    raw["qzeros"] = read({k / group, n / 8}, DataType::kInt32);
    raw["scales"] = read({k / group, n}, DataType::kBFloat16);
    auto x = weights_only ? Tensor{} : read({128, k}, DataType::kBFloat16);
    if (in.peek() != EOF) {
        throw std::runtime_error("unexpected trailing fixture bytes");
    }
    return std::make_pair(std::move(raw), std::move(x));
}

// Layer 0 is dense. Every fourth layer has dense Q/K/V and starts at output slot 4.
static Binding load_slot(infinilm::runtime::Runtime &rt, const nlohmann::json &config, size_t id,
                         std::vector<char> *reuse) {
    const size_t layer = id / 8, slot = id % 8;
    if (layer == 0 || layer >= 64 || (layer % 4 == 3 && slot < 4))
        throw std::invalid_argument("invalid Qwen W4 slot");
    const auto [k, n] = widths.at(slot);
    auto fixture = read_fixture(rt, (std::to_string(id) + ".awq").c_str(), k, n, true, reuse);
    return {k, n, infinilm::quantization::W4Execution::prepare(rt, fixture.first, config, -1)};
}

int main(int argc, char **argv) try {
    using namespace infinilm::runtime;
    using namespace infinilm::quantization;
    const nlohmann::json config{{"quant_method", "awq"}, {"bits", 4}, {"group_size", 128}, {"version", "gemm"}};
    if (argc == 2 && (std::string(argv[1]) == "--stack" || std::string(argv[1]) == "--tune")) {
        auto rt = Runtime::create({Device::Type::kNvidia, 0});
        stream_projection(*rt, {}, &config, std::string(argv[1]) == "--tune");
        return 0;
    }
    if (argc == 10 && std::string(argv[1]) == "--layer") {
        // Q, K, V, Z, attention output, gate, up, down. One Runtime owns all eight.
        auto rt = Runtime::create({Device::Type::kNvidia, 0});
        std::vector<Binding> bindings;
        for (auto [k, n] : widths) {
            auto fixture = read_fixture(*rt, argv[2 + bindings.size()], k, n);
            bindings.push_back({k, n, W4Execution::prepare(*rt, fixture.first, config, -1)});
        }
        stream_projection(*rt, bindings);
        return 0;
    }
    const bool pipe_mode = argc == 5 && std::string(argv[2]) == "--stream";
    if ((argc != 3 && argc != 5) || (!pipe_mode && std::filesystem::exists(argv[2]))) {
        throw std::invalid_argument("usage: test_w4_projection fixture.bin NEW_OUTPUT.bf16 [K N] | fixture.bin --stream K N | --layer Q K V Z O GATE UP DOWN");
    }
    const size_t k = argc == 5 ? std::stoul(argv[3]) : 5120;
    const size_t n = argc == 5 ? std::stoul(argv[4]) : 2048;
    if (!((k == 5120 && (n == 2048 || n == 6144 || n == 16384 || n == 17408)) ||
          (n == 5120 && (k == 6144 || k == 17408)))) {
        throw std::invalid_argument("unsupported Qwen3.8 W4 shape");
    }
    auto rt = Runtime::create({Device::Type::kNvidia, 0});
    auto [raw, x] = read_fixture(*rt, argv[1], k, n);
    if (pipe_mode) {
        auto projection = W4Execution::prepare(*rt, raw, config, -1);
        stream_projection(*rt, {{k, n, projection}});
        return 0;
    }
    if (n == 16384) {
        compare_qkvz(*rt, raw, x, config, argv[2]);
        return 0;
    }
    auto projection = W4Execution::prepare(*rt, raw, config, -1);
    std::vector<char> results;
    nlohmann::json timing;
    for (size_t m : {1, 16, 128}) {
        auto input = x->narrow({{0, 0, m}});
        auto y = projection->forward(*rt, input, false);
        if (y->shape() != Shape{m, n} || y->dtype() != DataType::kBFloat16 || !y->is_contiguous()) {
            throw std::runtime_error("unexpected W4 output layout");
        }
        const auto offset = results.size();
        results.resize(offset + y->nbytes());
        rt->memcpyD2H(results.data() + offset, y->data(), y->nbytes());
        if (argc == 5) {
            constexpr int repeats = 20;
            for (int i = 0; i < 10; ++i) {
                projection->forward(*rt, input, false);
            }
            rt->syncStream();
            for (int round = 0; round < 9; ++round) {
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) {
                    projection->forward(*rt, input, false);
                }
                rt->syncStream();
                auto elapsed = std::chrono::steady_clock::now() - start;
                timing[std::to_string(m)].push_back(std::chrono::duration<double, std::micro>(elapsed).count() / repeats);
            }
        }
    }
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(results.data(), results.size());
    out.close();
    std::puts("InfiniLM W4Execution NVIDIA AWQ: M=1,16,128 written; run the numerical checker.");
    if (argc == 5) {
        std::puts(timing.dump().c_str());
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "W4 projection failed: %s\n", e.what());
    return 1;
}
