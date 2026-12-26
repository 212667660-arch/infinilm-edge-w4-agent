// Synthetic projection through the patched InfiniLM binding. No model files.
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <mcr/mc_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace infinilm::runtime;
using namespace infinilm::quantization;

static uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16); // Test values are exactly representable.
}

int main(int argc, char **argv) try {
    if (argc == 1) {
        std::puts("LINK_ONLY: InfiniLM MetaX AWQ; use --run on one C500");
        return 0;
    }
    if (argc != 2 || std::strcmp(argv[1], "--run")) return 2;
    int count = 0;
    mcDeviceProp_t props{};
    if (mcGetDeviceCount(&count) != mcSuccess || count != 1 ||
        mcGetDeviceProperties(&props, 0) != mcSuccess || !std::strstr(props.name, "C500"))
        throw std::runtime_error("Requires one C500");
    auto rt = Runtime::create({Device::Type::kMetax, 0});
    constexpr size_t k = 256, n = 64;
    auto upload = [&](Shape shape, DataType dtype, const auto &values) {
        auto t = Tensor::empty(*rt, shape, dtype);
        if (t->nbytes() != values.size() * sizeof(values[0])) throw std::runtime_error("size mismatch");
        rt->memcpyH2D(t->data(), values.data(), t->nbytes(), false);
        return t;
    };
    ParamsMap weights;
    std::vector<uint32_t> zeros(2*n/8, 0x11111111);
    std::fill(zeros.begin()+n/8, zeros.end(), 0x22222222);
    std::vector<uint16_t> scales(2*n, bf16(0.5f));
    std::fill(scales.begin()+n, scales.end(), bf16(1.f));
    weights["qweight"] = upload({k,n/8}, DataType::kInt32, std::vector<uint32_t>(k*n/8, 0x86427531));
    weights["qzeros"] = upload({2,n/8}, DataType::kInt32, zeros);
    weights["scales"] = upload({2,n}, DataType::kBFloat16, scales);
    const nlohmann::json config{{"quant_method","awq"},{"bits",4},{"group_size",128},{"version","gemm"}};
    const auto op = W4Execution::prepare(*rt, weights, config, -1);
    for (size_t rows : {1,16,128}) {
        std::vector<uint16_t> x(rows*k), y(rows*n);
        for (size_t i=0; i<rows; ++i) x[i*k+127+i%2] = bf16(1.f);
        auto input = upload({rows,k}, DataType::kBFloat16, x);
        auto output = op->forward(*rt, input, false);
        if (output->shape() != Shape{rows,n} || output->dtype() != DataType::kBFloat16)
            throw std::runtime_error("output layout");
        rt->memcpyD2H(y.data(), output->data(), output->nbytes());
        rt->syncStream();
        for (size_t i=0; i<rows; ++i)
            for (size_t j=0; j<n; ++j) {
                float v = i%2 ? int(j%8)-1 : (j%8)*0.5f;
                if (y[i*n+j] != bf16(v)) throw std::runtime_error("projection mismatch");
            }
        std::printf("PASS W4Execution M=%zu K=256 N=64\n",rows);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
