// Instrument the pinned llama-completion binary without modifying its graph or sampler.
#include "llama.h"

#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
template <class Fn> Fn next(const char * name) {
    auto symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        std::abort();
    }
    return reinterpret_cast<Fn>(symbol);
}

std::string directory() {
    const char * dir = std::getenv("INKLING_CAPTURE_DIR");
    if (!dir) {
        std::abort();
    }
    return dir;
}

bool sampled = false;

bool capture_tensor(ggml_tensor * tensor, bool ask, void *) {
    const std::string_view name = ggml_get_name(tensor);
    const auto dash = name.rfind('-');
    const auto base = name.substr(0, dash);
    const auto slot = dash == name.npos ? std::string_view{} : name.substr(dash + 1);
    const bool visit = !slot.empty() && slot.find_first_not_of("0123456789") == slot.npos;
    const bool stage = base == "Qcur" || base == "Kcur" || base == "Vcur" || base == "Rcur" ||
        base == "kqv_out" || base == "attn_out" || base == "l_out" || base == "ffn_out" || base == "ffn_moe_logits";
    const bool detail = slot == "0" && (base == "ffn_moe_gate_up" || base == "ffn_moe_situ" ||
        base == "ffn_moe_down" || base == "ffn_moe_weights_scaled");
    const bool selected = !sampled && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
        ((visit && stage) || detail || name == "result_norm");
    if (ask) {
        return selected;
    }
    if (selected) {
        std::vector<char> data(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, data.data(), 0, data.size());
        std::ofstream file(directory() + "/" + std::string(name) + ".f32", std::ios::binary);
        file.write(data.data(), data.size());
        if (!file) {
            std::abort();
        }
    }
    return true;
}
}

llama_context * llama_init_from_model(llama_model * model, llama_context_params params) {
    static const auto original = next<decltype(&llama_init_from_model)>("llama_init_from_model");
    if (std::getenv("INKLING_CAPTURE_TENSORS")) {
        params.cb_eval = capture_tensor;
        params.cb_eval_user_data = nullptr;
    }
    return original(model, params);
}

int32_t llama_batch_ext_add_token(llama_batch_ext * batch, llama_seq_id seq, llama_token id) {
    static const auto original = next<decltype(&llama_batch_ext_add_token)>("llama_batch_ext_add_token");
    auto index = original(batch, seq, id);
    if (!sampled && index >= 0) {
        std::ofstream(directory() + "/prompt.ids", std::ios::app) << id << '\n';
    }
    return index;
}

struct common_sampler;
llama_token common_sampler_sample(common_sampler * sampler, llama_context * ctx, int index, bool grammar_first) {
    static const auto original = next<decltype(&common_sampler_sample)>(
        "_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    if (!sampled) {
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        const auto * logits = llama_get_logits_ith(ctx, index);
        std::ofstream file(directory() + "/logits.f32", std::ios::binary);
        file.write(reinterpret_cast<const char *>(logits), llama_vocab_n_tokens(vocab) * sizeof(float));
        if (!file) {
            std::abort();
        }
        sampled = true;
    }
    auto id = original(sampler, ctx, index, grammar_first);
    std::ofstream(directory() + "/greedy.ids", std::ios::app) << id << '\n';
    return id;
}
