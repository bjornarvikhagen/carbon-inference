#pragma once

#include "common.h"
#include "model_config.h"
#include "tokenizer.h"

namespace carbon {

struct LoadOptions {
    WeightDType target_dtype = WeightDType::AUTO;   // AUTO keeps Q4_0 and K blocks, expands mixed fused projections to FP16
    uint32_t max_seq_len_override = 0;              // Optional context limit override
    int num_threads = 8;                            // Parallel weight quantization/packing threads
    bool verbose = true;
};

// Loads real GGUF v2/v3 files OR HuggingFace Safetensors model directories,
// and also provides synthetic realistic model creation + GGUF exporter for instant benchmarking.
class ModelLoader {
public:
    // Auto-detects GGUF file (.gguf) vs HuggingFace directory (config.json + *.safetensors)
    static void load(
        const std::string& model_path,
        ModelWeights& out_weights,
        Tokenizer& out_tokenizer,
        const LoadOptions& opts = {});

    // Load GGUF v2/v3 single file via mmap
    static void load_gguf(
        const std::string& gguf_path,
        ModelWeights& out_weights,
        Tokenizer& out_tokenizer,
        const LoadOptions& opts = {});

    // Load HuggingFace directory (config.json + tokenizer.json + model.safetensors / index)
    static void load_safetensors_dir(
        const std::string& dir_path,
        ModelWeights& out_weights,
        Tokenizer& out_tokenizer,
        const LoadOptions& opts = {});

    // Build an initialized model in memory with realistic Llama-3 / Qwen-2.5 architecture
    // presets ("tiny", "0.5b", "1.5b", "3b", "8b") for unit tests & pure hardware benchmarking
    static void build_synthetic_model(
        const std::string& preset,
        ModelWeights& out_weights,
        Tokenizer& out_tokenizer,
        WeightDType dtype = WeightDType::Q4_G32,
        uint64_t seed = 42);

    // Export an in-memory ModelWeights + Tokenizer to a valid GGUF v3 file on disk
    static void save_gguf(
        const std::string& out_path,
        const ModelWeights& weights,
        const Tokenizer& tokenizer);
};

}  // namespace carbon
