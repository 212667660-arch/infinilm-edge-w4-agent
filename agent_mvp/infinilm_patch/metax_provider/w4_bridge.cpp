// Borrow PyTorch buffers only until this synchronous call returns.
#include "layers/quantization/w4_execution.hpp"
#include "runtime/runtime.hpp"
#include <mcr/mc_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace infinilm::runtime;
using namespace infinilm::quantization;

extern "C" int infinilm_awq(void *x, void *w, void *z, void *s, void *y,
                            int rows, int k, int n, char *error, size_t capacity) noexcept {
    if (!error || !capacity) return 1;
    try {
        if (!x || !w || !z || !s || !y || rows <= 0 || k <= 0 || k % 128 || n <= 0 || n % 64)
            throw std::invalid_argument("Expected BF16 AWQ G128 buffers and N divisible by 64");
        int count = 0;
        mcDeviceProp_t props{};
        if (mcGetDeviceCount(&count) != mcSuccess || count != 1 ||
            mcGetDeviceProperties(&props, 0) != mcSuccess || !std::strstr(props.name, "C500"))
            throw std::runtime_error("Requires one C500");
        // ponytail: one runtime per call for correctness. Reuse only after measuring setup cost.
        auto rt = Runtime::create({Device::Type::kMetax, 0});
        const size_t M = rows, K = k, N = n;
        const auto bf = DataType::kBFloat16, i32 = DataType::kInt32;
        const auto device = rt->device();
        ParamsMap weights;
        weights["qweight"] = Tensor::from_blob(w, {K,N/8}, i32, device);
        weights["qzeros"] = Tensor::from_blob(z, {K/128,N/8}, i32, device);
        weights["scales"] = Tensor::from_blob(s, {K/128,N}, bf, device);
        const nlohmann::json config{{"quant_method","awq"},{"bits",4},{"group_size",128},{"version","gemm"}};
        const auto op = W4Execution::prepare(*rt, weights, config, -1);
        auto output = op->forward(*rt, Tensor::from_blob(x, {M,K}, bf, device), false);
        if (output->shape() != Shape{M,N} || output->dtype() != bf || output->nbytes() != 2*M*N)
            throw std::runtime_error("Unexpected W4Execution output");
        rt->memcpyD2D(y, output->data(), output->nbytes(), false);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "Unknown W4Execution error");
    }
    return 1;
}
