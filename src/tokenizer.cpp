#include <fstream>
#include <limits>
#include <sstream>

#include "tokenizer.h"

namespace carbon {

namespace {

void cp_to_utf8(uint32_t cp, std::string& s) {
    if (cp <= 0x7F) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    unsigned char c0 = static_cast<unsigned char>(s[pos++]);
    if (c0 < 0x80) return c0;
    if ((c0 & 0xE0) == 0xC0 && pos < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos++]);
        return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 1 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos++]);
        unsigned char c2 = static_cast<unsigned char>(s[pos++]);
        return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos++]);
        unsigned char c2 = static_cast<unsigned char>(s[pos++]);
        unsigned char c3 = static_cast<unsigned char>(s[pos++]);
        return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
    }
    return c0;
}

}  // namespace

void Tokenizer::init_byte_tables() {
    std::memset(unicode_to_byte_, 0, sizeof(unicode_to_byte_));
    bool direct[256]{};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        byte_to_unicode_[b].clear();
        cp_to_utf8(cp, byte_to_unicode_[b]);
        if (cp < 512) {
            unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }
}

void Tokenizer::init_from_vocab(
    std::vector<std::string> id_to_token,
    std::vector<float> scores,
    std::vector<std::string> merges,
    int32_t bos_id,
    int32_t eos_id,
    bool is_gpt2_byte_bpe,
    const std::string& chat_template_hint) {
    init_byte_tables();
    id_to_token_ = std::move(id_to_token);
    scores_ = std::move(scores);
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    byte_level_bpe_ = is_gpt2_byte_bpe;

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    special_tokens_.clear();
    stop_ids_.clear();
    if (eos_id_ >= 0) stop_ids_.push_back(eos_id_);

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto& tok = id_to_token_[i];
        token_to_id_[tok] = static_cast<int32_t>(i);

        if (tok.size() >= 4 && tok.front() == '<' && tok.back() == '>' &&
            (tok[1] == '|' || tok == "</s>" || tok == "<s>" || tok == "<think>" || tok == "</think>")) {
            special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
            if (tok == "<|eot_id|>" || tok == "<|end_of_text|>" || tok == "<|im_end|>" || tok == "<|endoftext|>") {
                stop_ids_.push_back(static_cast<int32_t>(i));
            }
        }
    }

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i]] = static_cast<int32_t>(i);
    }

    if (chat_template_hint.find("start_header_id") != std::string::npos ||
        token_to_id_.count("<|start_header_id|>") > 0) {
        template_style_ = "llama3";
    } else {
        template_style_ = "chatml";
    }
}

bool Tokenizer::load_hf_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    JsonValue root = parse_json(ss.str());

    const JsonValue& model = root["model"];
    const JsonValue& vocab = model["vocab"];
    if (!vocab.is_object()) return false;

    int64_t max_id = -1;
    for (const auto& [tok, id_val] : vocab.obj_val) {
        max_id = std::max(max_id, id_val.as_int(-1));
    }
    const JsonValue& added = root["added_tokens"];
    if (added.is_array()) {
        for (size_t i = 0; i < added.size(); ++i) {
            max_id = std::max(max_id, added[i]["id"].as_int(-1));
        }
    }
    if (max_id < 0) return false;

    std::vector<std::string> id_to_tok(static_cast<size_t>(max_id + 1));
    for (const auto& [tok, id_val] : vocab.obj_val) {
        int64_t id = id_val.as_int(-1);
        if (id >= 0 && static_cast<size_t>(id) < id_to_tok.size()) {
            id_to_tok[static_cast<size_t>(id)] = tok;
        }
    }
    int32_t bos = 1;
    int32_t eos = 2;
    if (added.is_array()) {
        for (size_t i = 0; i < added.size(); ++i) {
            int64_t id = added[i]["id"].as_int(-1);
            std::string content = added[i]["content"].as_string();
            if (id >= 0 && static_cast<size_t>(id) < id_to_tok.size()) {
                id_to_tok[static_cast<size_t>(id)] = content;
                if (content == "<|begin_of_text|>" || content == "<s>") bos = static_cast<int32_t>(id);
                if (content == "<|eot_id|>" || content == "<|im_end|>" || content == "</s>" ||
                    content == "<|endoftext|>") {
                    eos = static_cast<int32_t>(id);
                }
            }
        }
    }

    std::vector<std::string> merges;
    const JsonValue& merges_val = model["merges"];
    if (merges_val.is_array()) {
        merges.reserve(merges_val.size());
        for (size_t i = 0; i < merges_val.size(); ++i) {
            if (merges_val[i].is_string()) {
                merges.push_back(merges_val[i].as_string());
            } else if (merges_val[i].is_array() && merges_val[i].size() == 2) {
                merges.push_back(merges_val[i][0].as_string() + " " + merges_val[i][1].as_string());
            }
        }
    }

    bool is_byte_bpe = true;
    if (model["type"].as_string() == "Unigram" || (id_to_tok.size() > 3 && id_to_tok[3] == "<0x00>")) {
        is_byte_bpe = false;
    }

    init_from_vocab(std::move(id_to_tok), {}, std::move(merges), bos, eos, is_byte_bpe);
    return true;
}

void Tokenizer::init_synthetic(uint32_t vocab_size) {
    init_byte_tables();
    vocab_size = std::max(vocab_size, 512u);
    std::vector<std::string> vocab(vocab_size);
    vocab[0] = "<unk>";
    vocab[1] = "<|begin_of_text|>";
    vocab[2] = "<|im_end|>";
    vocab[3] = "<|im_start|>";
    for (int b = 0; b < 256; ++b) {
        vocab[4 + b] = byte_to_unicode_[b];
    }
    // Common subwords for realistic synthetic tokenization
    static const char* kCommon[] = {
        "Ġthe", "Ġand", "Ġto", "Ġof", "Ġin", "Ġis", "Ġthat", "Ġfor",
        "Ġwith", "Ġas", "Ġon", "Ġare", "ing", "tion", "er", "ed",
        "es", "en", "al", "st", "or", "an", "te", "re",
        "user", "assistant", "system", "Hello", "Ġworld", "Ġfast", "ĠMetal", "ĠGPU"
    };
    size_t idx = 260;
    std::vector<std::string> merges;
    for (const char* w : kCommon) {
        if (idx < vocab_size) vocab[idx++] = w;
    }
    while (idx < vocab_size) {
        vocab[idx] = "tok_" + std::to_string(idx);
        ++idx;
    }
    init_from_vocab(std::move(vocab), {}, std::move(merges), 1, 2, true, "chatml");
}

std::vector<int32_t> Tokenizer::encode_segment(std::string_view text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    // Pre-tokenize into word-like chunks so BPE merges run fast O(word_len^2) instead of O(doc_len^2)
    std::vector<std::string> chunks;
    size_t i = 0;
    while (i < text.size()) {
        size_t start = i;
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == ' ') {
            ++i;
            while (i < text.size() && std::isalnum(static_cast<unsigned char>(text[i]))) ++i;
        } else if (std::isalnum(c)) {
            while (i < text.size() && std::isalnum(static_cast<unsigned char>(text[i]))) ++i;
        } else if (c == '\n' || c == '\r') {
            while (i < text.size() && (text[i] == '\n' || text[i] == '\r')) ++i;
        } else {
            // Single UTF-8 character or punctuation
            size_t tmp = i;
            next_utf8_cp(text, tmp);
            i = tmp;
        }
        chunks.emplace_back(text.substr(start, i - start));
    }

    for (const auto& chunk : chunks) {
        std::vector<std::string> symbols;
        if (byte_level_bpe_) {
            symbols.reserve(chunk.size());
            for (unsigned char b : chunk) {
                symbols.push_back(byte_to_unicode_[b]);
            }
        } else {
            // SentencePiece style: replace space with ▁ and split UTF-8 codepoints
            std::string sp_chunk;
            for (char ch : chunk) {
                if (ch == ' ') sp_chunk += "\xE2\x96\x81";
                else sp_chunk.push_back(ch);
            }
            size_t p = 0;
            while (p < sp_chunk.size()) {
                size_t s0 = p;
                next_utf8_cp(sp_chunk, p);
                symbols.emplace_back(sp_chunk.substr(s0, p - s0));
            }
        }

        // Fast exact match check for whole chunk first!
        if (symbols.size() > 1) {
            std::string whole;
            for (const auto& sym : symbols) whole += sym;
            auto it_whole = token_to_id_.find(whole);
            if (it_whole != token_to_id_.end() && merge_ranks_.empty() && scores_.empty()) {
                out.push_back(it_whole->second);
                continue;
            }
        }

        // Standard iterative BPE merge
        while (symbols.size() > 1) {
            int best_idx = -1;
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            float best_score = -std::numeric_limits<float>::infinity();

            for (size_t j = 0; j + 1 < symbols.size(); ++j) {
                if (!merge_ranks_.empty()) {
                    std::string pair = symbols[j] + " " + symbols[j + 1];
                    auto it = merge_ranks_.find(pair);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = static_cast<int>(j);
                    }
                } else if (!scores_.empty()) {
                    std::string merged = symbols[j] + symbols[j + 1];
                    auto it = token_to_id_.find(merged);
                    if (it != token_to_id_.end() && static_cast<size_t>(it->second) < scores_.size()) {
                        float sc = scores_[static_cast<size_t>(it->second)];
                        if (sc > best_score) {
                            best_score = sc;
                            best_idx = static_cast<int>(j);
                        }
                    }
                }
            }

            if (best_idx < 0) break;
            symbols[static_cast<size_t>(best_idx)] += symbols[static_cast<size_t>(best_idx + 1)];
            symbols.erase(symbols.begin() + best_idx + 1);
        }

        for (const auto& sym : symbols) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback (<0xXX> or raw byte tokens)
                for (unsigned char b : sym) {
                    char hex_tok[8];
                    std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<unsigned>(b));
                    auto bit = token_to_id_.find(hex_tok);
                    if (bit != token_to_id_.end()) {
                        out.push_back(bit->second);
                    } else {
                        auto ubit = token_to_id_.find(byte_to_unicode_[b]);
                        out.push_back(ubit != token_to_id_.end() ? ubit->second : 0);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos && bos_id_ >= 0) {
        ids.push_back(bos_id_);
    }

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        bool matched_special = false;
        if (text[pos] == '<') {
            for (const auto& [stok, sid] : special_tokens_) {
                if (pos + stok.size() <= text.size() && text.substr(pos, stok.size()) == stok) {
                    if (pos > seg_start) {
                        auto sub = encode_segment(text.substr(seg_start, pos - seg_start));
                        ids.insert(ids.end(), sub.begin(), sub.end());
                    }
                    ids.push_back(sid);
                    pos += stok.size();
                    seg_start = pos;
                    matched_special = true;
                    break;
                }
            }
        }
        if (!matched_special) ++pos;
    }

    if (seg_start < text.size()) {
        auto sub = encode_segment(text.substr(seg_start));
        ids.insert(ids.end(), sub.begin(), sub.end());
    }
    return ids;
}

std::string Tokenizer::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) return "";
    const std::string& raw = id_to_token_[static_cast<size_t>(token_id)];

    // Skip special control tokens when streaming user-visible text? Keep non-stop tokens clean,
    // handle <0xXX> byte fallback tokens:
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(raw.c_str(), "<0x%02X>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val));
        }
    }

    // Do not byte-unmap special tokens like <|im_end|>
    for (const auto& [stok, sid] : special_tokens_) {
        if (sid == token_id) return "";
    }

    if (byte_level_bpe_) {
        std::string out;
        out.reserve(raw.size());
        size_t p = 0;
        while (p < raw.size()) {
            size_t prev = p;
            uint32_t cp = next_utf8_cp(raw, p);
            if (cp < 512 && (cp >= 256 || byte_to_unicode_[cp] == raw.substr(prev, p - prev))) {
                out.push_back(static_cast<char>(unicode_to_byte_[cp]));
            } else {
                out.append(raw.substr(prev, p - prev));
            }
        }
        return out;
    }

    // SentencePiece: replace ▁ (\xE2\x96\x81) with space
    std::string out;
    for (size_t i = 0; i < raw.size();) {
        if (i + 3 <= raw.size() &&
            static_cast<unsigned char>(raw[i]) == 0xE2 &&
            static_cast<unsigned char>(raw[i + 1]) == 0x96 &&
            static_cast<unsigned char>(raw[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const {
    std::string prompt;
    if (template_style_ == "llama3") {
        prompt += "<|begin_of_text|>";
        for (const auto& m : messages) {
            prompt += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        if (add_generation_prompt) {
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
    } else {
        for (const auto& m : messages) {
            prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            prompt += "<|im_start|>assistant\n";
        }
    }
    return prompt;
}

}  // namespace carbon
