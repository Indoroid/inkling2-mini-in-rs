// Extend the llama.cpp sampler capture with the actual image rows fed to the decoder.
#include "llama-capture.cpp"

namespace {
llama_batch_ext * image_batch = nullptr;
int32_t image_index = -1;
llama_seq_id image_sequence = -1;
}

int32_t llama_batch_ext_add_embd(llama_batch_ext * batch, llama_seq_id seq, llama_embd embd) {
    static const auto original = next<decltype(&llama_batch_ext_add_embd)>("llama_batch_ext_add_embd");
    const auto index = original(batch, seq, embd);
    if (!sampled && index >= 0) {
        if (embd.n_rows != 1 || embd.n_embd != 2304) {
            std::abort();
        }
        std::ofstream file(directory() + "/image.f32", std::ios::binary | std::ios::app);
        file.write(reinterpret_cast<const char *>(embd.data), embd.n_embd * sizeof(float));
        if (!file) {
            std::abort();
        }
        image_batch = batch;
        image_index = index;
        image_sequence = seq;
    }
    return index;
}

bool llama_batch_ext_set_pos(llama_batch_ext * batch, int32_t index, const llama_pos * pos) {
    static const auto original = next<decltype(&llama_batch_ext_set_pos)>("llama_batch_ext_set_pos");
    const bool assigned = original(batch, index, pos);
    if (!sampled && batch == image_batch && index == image_index && assigned) {
        std::ofstream(directory() + "/image.positions", std::ios::app) << image_sequence << ' ' << *pos << '\n';
        image_batch = nullptr;
    }
    return assigned;
}
