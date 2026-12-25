// Built against an isolated copy with a second forward method, sharing one binding.
#include "w4_fixture.hpp"
#include "layers/mlp/fused_activation.hpp"
#include <cstdio>
#include <filesystem>

int main(int argc, char **argv) try {
    if (argc != 5 || std::filesystem::exists(argv[2]))
        throw std::invalid_argument("usage: paired FIXTURE NEW_OUTPUT K N (N=34816: full MLP)");
    const size_t k = std::stoul(argv[3]), n = std::stoul(argv[4]);
    const bool mlp = n == 2 * kIntermediate;
    if (!((k == kHidden && (n == 2048 || n == 6144 || n == kIntermediate || mlp)) ||
          (n == kHidden && (k == 6144 || k == kIntermediate))))
        throw std::invalid_argument("unsupported projection");
    const size_t expected = weight_bytes(k, n) + kRows * k * 2 + (mlp ? weight_bytes(kIntermediate, kHidden) : 0);
    if (std::filesystem::file_size(argv[1]) != expected) throw std::invalid_argument("wrong fixture size");
    auto rt = Runtime::create({Device::Type::kNvidia, 0});
    std::ifstream in(argv[1], std::ios::binary);
    const nlohmann::json config{{"quant_method","awq"}, {"bits",4}, {"group_size",kGroup}, {"version","gemm"}};
    auto first = W4Execution::prepare(*rt, read_weights(*rt, in, k, n), config, -1);
    std::shared_ptr<const W4Execution> down;
    if (mlp) down = W4Execution::prepare(*rt, read_weights(*rt, in, kIntermediate, kHidden), config, -1);
    auto x = read_tensor(*rt, in, {kRows, k}, DataType::kBFloat16);
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    nlohmann::json timing;
    for (size_t m : {size_t{1}, size_t{16}, kRows}) {
        auto input = x->narrow({{0, 0, m}});
        auto activate = [&](const Tensor &packed) {
            auto y = Tensor::empty(*rt, {m, kIntermediate}, DataType::kBFloat16);
            infinilm::layers::mlp::packed_activation_into(*rt, y, packed);
            return y;
        };
        auto run = [&](int side) {
            auto op = side == 2 ? &W4Execution::forward_trial : &W4Execution::forward;
            auto y = ((*first).*op)(*rt, input, false, 1.f);
            if (!mlp) return y;
            return ((*down).*op)(*rt, activate(y), false, 1.f);
        };
        auto readback = [&](int side) {
            auto y = run(side);
            if (y->shape() != Shape{m, mlp ? kHidden : n} || y->dtype() != DataType::kBFloat16 || !y->is_contiguous())
                throw std::runtime_error("unexpected output layout");
            std::vector<char> data(y->nbytes());
            rt->memcpyD2H(data.data(), y->data(), data.size());
            return data;
        };
        const auto base = readback(0);
        if (base != readback(2)) throw std::runtime_error("candidate mismatch before timing");
        for (int i = 0; i < 10; ++i) for (int side = 0; side < 3; ++side) run(side);
        rt->syncStream();
        const auto key = std::to_string(m);
        // Each of the three slots runs first, second and last exactly three times.
        const char *names[] = {"baseline", "control", "candidate"};
        for (int round = 0; round < 9; ++round) {
            for (int j = 0; j < 3; ++j) {
                int side = (round + (round / 3 == 1 ? 2 : 1) * j) % 3;
                timing[names[side]][key].push_back(measure(*rt, [&] { return run(side); }));
            }
        }
        if (base != readback(0) || base != readback(2)) throw std::runtime_error("output drift after timing");
        out.write(base.data(), base.size());
        if (!mlp) continue;
        // Independent stage timings; these have separate fences and are not an end-to-end sum.
        auto packed = first->forward(*rt, input, false);
        auto hidden = activate(packed);
        rt->syncStream();
        for (int round = 0; round < 9; ++round) {
            timing["gate_up"][key].push_back(measure(*rt, [&] { return first->forward(*rt, input, false); }));
            timing["activation"][key].push_back(measure(*rt, [&] { return activate(packed); }));
            timing["down"][key].push_back(measure(*rt, [&] { return down->forward(*rt, hidden, false); }));
        }
    }
    out.close();
    std::puts(timing.dump().c_str());
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "W4 paired trial: %s\n", e.what());
    return 1;
}
