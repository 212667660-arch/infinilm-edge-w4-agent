// CPU-only test for the pinned InfiniLM AWQ descriptors and fused tensor views.
#include "layers/quantization/awq.hpp"
#include "layers/quantization/w4_execution.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>

using namespace infinilm::runtime;
using namespace infinilm::quantization;
using infinilm::weights::Weight;
using nlohmann::json;

// AWQ's virtual table references two unrelated execution paths. Fail closed
// if either gets called. No W4 device, GEMM or collective runs in this test.
namespace infinilm::quantization {
std::shared_ptr<const W4Execution> W4Execution::prepare(
    Runtime &, const ParamsMap &, const json &, int, bool, std::optional<int64_t>) {
    throw std::logic_error("W4 preparation is outside this test");
}
Tensor BaseQuantization::forward_allreduce(
    Runtime &, const ParamsMap &, const Tensor &, bool, infinicclComm_t, float) const {
    throw std::logic_error("allreduce is outside this test");
}
} // namespace infinilm::quantization

static void require(bool ok, const std::string &name) {
    if (!ok) throw std::runtime_error(name);
}

static std::vector<char> read(const std::string &name, size_t size) {
    std::ifstream f(name + ".bin", std::ios::binary);
    std::vector<char> bytes(size);
    require(f.read(bytes.data(), size) && f.peek() == EOF, "file size: " + name);
    return bytes;
}

int main() try {
    const json config = {{"quant_method", "awq"}, {"group_size", 128}, {"bits", 4},
                         {"zero_point", true}, {"version", "GEMM"}};
    AWQ awq(config);
    json result = {{"matched", json::object()}, {"rejected", json::array()}};
    size_t total = 0;
    auto reject = [&](const char *name, auto call) {
        try {
            call();
        } catch (const std::invalid_argument &error) {
            result["rejected"].push_back({name, error.what()});
            return;
        }
        throw std::runtime_error(std::string("accepted ") + name);
    };
    const DataType bf = DataType::kBFloat16;
    reject("invalid_group", [&] {
        auto bad = config;
        bad["group_size"] = 16;
        AWQ(bad).get_param_layout(5120, 10240, 0, 0, 1, -1, bf, false);
    });
    for (bool fused : {true, false}) {
        const size_t width = fused ? 10240 : 6144;
        const auto layout = awq.get_param_layout(5120, width, 0, 0, 1, -1, bf, false);
        std::map<std::string, std::vector<char>> storage;
        std::unordered_map<std::string, Weight> fields;
        for (const auto &desc : layout) {
            const bool scale = desc.name == "scales";
            const size_t rows = desc.name == "qweight" ? 5120 : 40;
            const size_t cols = scale ? width : width / 8;
            require(desc.shape == Shape{rows, cols} && desc.split_dim == 1
                        && desc.dtype == (scale ? bf : DataType::kInt32)
                        && desc.tp_rank == 0 && desc.tp_size == 1, "layout " + desc.name);
            auto &bytes = storage[desc.name];
            bytes = read((fused ? "qkv." : "z.") + desc.name, rows * cols * (scale ? 2 : 4));
            auto t = Tensor::from_blob(bytes.data(), desc.shape, desc.dtype, Device(Device::Type::kCpu));
            fields.emplace(desc.name, Weight(t, desc.split_dim, 0, 1));
        }
        require(fields.size() == 3, "descriptor count");
        const std::vector<SplitInfo> qkv = {{"q", 0, 2048}, {"k", 2048, 2048}, {"v", 4096, 6144}};
        std::vector<SplitParam> outputs;
        if (fused) {
            reject("misaligned", [&] { awq.split_params(fields, {{"q", 1, 2048}}, 1, 0, 1, -1); });
            reject("out_of_range", [&] { awq.split_params(fields, {{"v", 4096, 6152}}, 1, 0, 1, -1); });
            outputs = awq.split_params(fields, qkv, 1, 0, 1, -1);
        } else {
            for (const auto &kv : fields) outputs.push_back({"z." + kv.first, kv.second});
        }
        const std::map<std::string, SplitInfo> expected = {
            {"q", qkv[0]}, {"k", qkv[1]}, {"v", qkv[2]}, {"z", {"z", 0, 6144}}};
        for (const auto &[name, t] : outputs) {
            const auto &part = expected.at(name.substr(0, name.find('.')));
            const auto field = name.substr(name.find('.') + 1);
            const auto &base = fields.at(field);
            const size_t pack = field == "scales" ? 1 : 8;
            const size_t offset = part.start / pack * base->element_size();
            const size_t row_bytes = part.size / pack * base->element_size();
            require(t->shape() == Shape{base->size(0), part.size / pack}
                        && t->strides() == base->strides() && t->dtype() == base->dtype()
                        && t->data() == base->data() + offset, "view " + name);
            const auto ref = read("ref." + name, t->nbytes());
            for (size_t i = 0; i < t->size(0); ++i) {
                require(std::memcmp(t->data() + i * t->stride(0) * t->element_size(),
                                    ref.data() + i * row_bytes, row_bytes) == 0, "bytes " + name);
            }
            result["matched"][name] = {{"shape", t->shape()}, {"strides", t->strides()},
                                       {"offset_bytes", offset}, {"bytes", ref.size()}};
            total += ref.size();
        }
    }
    require(result["matched"].size() == 12, "incomplete projection coverage");
    result["total_bytes"] = total;
    std::cout << result.dump() << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
