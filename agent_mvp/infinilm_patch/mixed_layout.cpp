// TP=1, no parameter storage. The only input is the converted text config.
#include "config/qwen35_w4.hpp"
#include "layers/quantization/awq.hpp"
#include "layers/quantization/none_quantization.hpp"
#include "layers/quantization/w4_execution.hpp"
#include <iostream>

using namespace infinilm::runtime;
using namespace infinilm::quantization;
using infinilm::weights::Weight;
using nlohmann::json;

// Fail closed on the unused virtual methods; no allocator or device is linked.
namespace infinilm::quantization {
std::shared_ptr<const W4Execution> W4Execution::prepare(
    Runtime &, const ParamsMap &, const json &, int, bool, std::optional<int64_t>) {
    throw std::logic_error("W4 preparation outside layout probe");
}
Tensor BaseQuantization::forward_allreduce(
    Runtime &, const ParamsMap &, const Tensor &, bool, infinicclComm_t, float) const {
    throw std::logic_error("allreduce outside layout probe");
}
Tensor NoneQuantization::forward(Runtime &, const ParamsMap &, const Tensor &, bool, float) const {
    throw std::logic_error("forward outside layout probe");
}
std::shared_ptr<BaseQuantization> NoneQuantization::process_weights_after_loading(
    Runtime &, ParamsMap &, bool, int) const {
    throw std::logic_error("postload outside layout probe");
}
} // namespace infinilm::quantization

static void check(bool ok, const std::string &key) {
    if (!ok) throw std::runtime_error(key);
}

// TensorImpl::narrow only requires metadata and an initialized byte offset.
// Access the same TensorData member on its returned (base TensorImpl) view.
struct Meta final : TensorImpl {
    Meta(const Shape &shape, DataType dtype) : TensorImpl(shape, dtype) {
        data_.offset = 0;
    }
    static Size offset(const TensorImpl &view) {
        const auto &storage = view.*(&Meta::data_);
        check(!storage.memory, "unexpected allocation");
        return storage.offset;
    }
};

static Tensor meta(const Shape &shape, DataType dtype = DataType::kBFloat16) {
    Tensor t;
    t.reset(std::make_shared<Meta>(shape, dtype));
    return t;
}

struct Node : infinilm::weights::ModelWeights {
    Node &child(const std::string &key) {
        check(!child_weights_.count(key), "duplicate node: " + key);
        return *bind_child(key, std::make_shared<Node>());
    }
    void add(const std::string &key, Weight w) {
        check(!local_weights_.count(key), "duplicate weight: " + key);
        bind_weight(key, w);
    }
    void plain(const std::string &key, const Shape &shape) {
        add(key, Weight(meta(shape)));
    }
};

struct Probe {
    AWQ awq;
    NoneQuantization dense;
    Size awq_keys = 0, dense_keys = 0, awq_views = 0, dense_views = 0;
    explicit Probe(const json &q) : awq(q) {}

    // For fused projections register the named slices on the parent, just as
    // the pinned GateUp, QKV and gated Qwen35 QKV constructors do.
    void linear(Node &owner, const std::string &name, bool w4, Size k, Size n, int axis,
                const std::vector<SplitInfo> &splits = {}, int heads = -1) {
        const BaseQuantization &method = w4 ? static_cast<BaseQuantization &>(awq) : dense;
        std::unordered_map<std::string, Weight> fields;
        for (const auto &d : method.get_param_layout(k, n, axis, 0, 1, -1, DataType::kBFloat16, false)) {
            check(d.tp_size == 1 && !d.tp_rank && d.split_dim == (w4 ? 1 - axis : std::max(0, axis)),
                  "descriptor: " + name + "." + d.name);
            check(fields.emplace(d.name, Weight(meta(d.shape, d.dtype), d.split_dim)).second, d.name);
        }
        check(fields.size() == (w4 ? 3 : 1), name);
        auto &keys = w4 ? awq_keys : dense_keys;
        if (splits.empty()) {
            auto &child = owner.child(name);
            for (const auto &[field, weight] : fields) child.add(field, weight);
            keys += fields.size();
            return;
        }
        const int dim = method.get_fused_split_dim();
        const auto &primary = fields.at(w4 ? "qweight" : "weight");
        check(axis == 0 && dim == int(w4) && method.get_logical_dim_size(primary->size(dim)) == n, name);
        auto outputs = method.split_params(fields, splits, axis, 0, 1, heads);
        check(outputs.size() == fields.size() * splits.size(), name);
        for (const auto &[key, view] : outputs) {
            const auto part = std::find_if(splits.begin(), splits.end(), [&](const SplitInfo &s) {
                return key.rfind(s.prefix + ".", 0) == 0;
            });
            check(part != splits.end(), key);
            auto field = key.substr(part->prefix.size() + 1);
            auto &base = fields.at(field);
            const Size pack = w4 && field != "scales" ? 8 : 1;
            const Size offset = part->start / pack * base->stride(dim) * base->element_size();
            check(view->dtype() == base->dtype() && view->strides() == base->strides()
                      && view->size(dim) == part->size / pack && view->size(1 - dim) == base->size(1 - dim)
                      && Meta::offset(*view.operator->()) == offset, "split: " + key);
            owner.add(key, view);
        }
        keys += outputs.size();
        (w4 ? awq_views : dense_views) += outputs.size();
    }
};

int main() try {
    json cfg;
    std::cin >> cfg;
    const auto &text = cfg.at("text_config");
    const auto size = [&](const char *key) { return text.at(key).get<Size>(); };
    const auto types = text.at("layer_types").get<std::vector<std::string>>();
    const infinilm::config::Qwen35W4Routes routes(cfg, types);
    check(routes.active() && types.size() == size("num_hidden_layers") && text.at("dtype") == "bfloat16"
              && !text.at("attention_bias").get<bool>() && !text.value("attention_output_bias", false)
              && !text.value("mlp_bias", false) && !text.at("tie_word_embeddings").get<bool>()
              && !cfg.contains("vision_config"), "unsupported text config");
    const Size h = size("hidden_size"), mid = size("intermediate_size"), vocab = size("vocab_size");
    const Size nk = size("linear_num_key_heads"), nv = size("linear_num_value_heads");
    const Size kd = nk * size("linear_key_head_dim"), vd = nv * size("linear_value_head_dim");
    const Size d = size("head_dim"), q = size("num_attention_heads") * d;
    const Size nkv = size("num_key_value_heads"), kv = nkv * d;

    // This is a config-derived binding tree, not a Qwen35ForCausalLM instance.
    Node root;
    Probe p(cfg.at("quantization_config"));
    auto &model = root.child("model").child("language_model");
    auto &layers = model.child("layers");
    model.child("embed_tokens").plain("weight", {vocab, h});
    model.child("norm").plain("weight", {h});
    p.linear(root, "lm_head", false, h, vocab, -1);
    for (Size i = 0; i < types.size(); ++i) {
        auto w4 = [&](const char *name) { return routes.use_global(i, name); };
        auto &layer = layers.child(std::to_string(i));
        layer.child("input_layernorm").plain("weight", {h});
        layer.child("post_attention_layernorm").plain("weight", {h});
        auto &mlp = layer.child("mlp");
        p.linear(mlp, "gate_up", w4("mlp.gate_proj"), h, mid * 2, 0,
                 {{"gate_proj", 0, mid}, {"up_proj", mid, mid}});
        p.linear(mlp, "down_proj", w4("mlp.down_proj"), mid, h, 1);
        if (types[i] == "linear_attention") {
            auto &a = layer.child("linear_attn");
            p.linear(a, "in_proj_qkv", w4("linear_attn.in_proj_qkv"), h, kd * 2 + vd, 0,
                     {{"in_proj_q", 0, kd}, {"in_proj_k", kd, kd, nk}, {"in_proj_v", kd * 2, vd, nv}}, int(nk));
            p.linear(a, "in_proj_z", routes.use_global(i, "linear_attn.in_proj_z", false), h, vd, 0);
            p.linear(a, "in_proj_a", false, h, nv, 0);
            p.linear(a, "in_proj_b", false, h, nv, 0);
            p.linear(a, "out_proj", w4("linear_attn.out_proj"), vd, h, 1);
            a.plain("A_log", {nv});
            a.plain("dt_bias", {nv});
            a.child("conv1d").plain("weight", {2 * kd + vd, 1, size("linear_conv_kernel_dim")});
            a.child("norm").plain("weight", {size("linear_value_head_dim")});
        } else {
            auto &a = layer.child("self_attn");
            p.linear(a, "qkv", w4("self_attn.q_proj"), h, q * 2 + kv * 2, 0,
                     {{"q_proj", 0, q * 2}, {"k_proj", q * 2, kv, nkv}, {"v_proj", q * 2 + kv, kv, nkv}}, int(nkv));
            p.linear(a, "o_proj", w4("self_attn.o_proj"), q, h, 1);
            a.child("q_norm").plain("weight", {d});
            a.child("k_norm").plain("weight", {d});
        }
    }
    const auto state = root.state_dict();
    const auto required = root.state_required_keys();
    check(required.size() == state.size(), "non-required parameter");
    json outputs = json::object();
    for (const auto &key : required) {
        const auto &w = state.at(key);
        check(!outputs.contains(key) && (w->dtype() == DataType::kBFloat16 || w->dtype() == DataType::kInt32), key);
        outputs[key] = {{"dtype", w->dtype() == DataType::kBFloat16 ? "BF16" : "I32"},
                        {"shape", w->shape()}, {"strides", w->strides()}, {"bytes", w->nbytes()},
                        {"offset_bytes", Meta::offset(*w.operator->())}};
    }
    json result = {{"state", outputs}, {"awq_keys", p.awq_keys}, {"dense_linear_keys", p.dense_keys},
                   {"awq_split_views", p.awq_views}, {"dense_split_views", p.dense_views},
                   {"config_derived_non_linear_keys", state.size() - p.awq_keys - p.dense_keys}};
    std::cout << result.dump() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
