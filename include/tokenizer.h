#pragma once

#include "common.h"
#include "model_config.h"

namespace carbon {

struct ChatMessage {
    std::string role;     // "system", "user", "assistant"
    std::string content;
};

// Fast byte-level BPE & SentencePiece compatible tokenizer
// Supports loading directly from GGUF metadata OR HuggingFace tokenizer.json
class Tokenizer {
public:
    Tokenizer() = default;

    // Load from HuggingFace tokenizer.json
    bool load_hf_json(const std::string& path);

    // Initialize from GGUF vocabulary arrays
    void init_from_vocab(
        std::vector<std::string> id_to_token,
        std::vector<float> scores,
        std::vector<std::string> merges,
        int32_t bos_id,
        int32_t eos_id,
        bool is_gpt2_byte_bpe,
        const std::string& chat_template_hint = "",
        std::vector<int32_t> token_types = {},
        const std::string& pre_tokenizer = "",
        bool add_bos_token = false);

    // Build deterministic byte-fallback vocab for synthetic / benchmark models
    void init_synthetic(uint32_t vocab_size);

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const;
    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Format OpenAI-style chat messages using model's template (Llama-3 or ChatML/Qwen)
    std::string apply_chat_template(const std::vector<ChatMessage>& messages, bool add_generation_prompt = true) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    bool add_bos_token() const { return add_bos_token_; }
    const std::vector<int32_t>& stop_ids() const { return stop_ids_; }
    bool is_stop_token(int32_t id) const {
        if (id == eos_id_) return true;
        for (int32_t s : stop_ids_) {
            if (s == id) return true;
        }
        return false;
    }

private:
    std::vector<std::string> id_to_token_;
    std::vector<float> scores_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // Sorted longest-first
    std::vector<uint8_t> is_control_token_;
    bool special_first_byte_[256]{};

    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    std::vector<int32_t> stop_ids_;
    bool byte_level_bpe_ = true;  // GPT-2 / Llama-3 / Qwen2.5 unicode-byte mapping
    bool add_bos_token_ = false;
    bool normalize_nfc_ = false;
    std::string pre_tokenizer_ = "qwen2";  // "qwen2", "llama3", "gpt2"
    std::string template_style_ = "chatml"; // "llama3" or "chatml"
    std::string default_system_prompt_;

    uint8_t unicode_to_byte_[512]{};
    bool valid_unicode_byte_[512]{};
    std::string byte_to_unicode_[256];
    void init_byte_tables();
    std::vector<int32_t> encode_segment(std::string_view text) const;
};

}  // namespace carbon
