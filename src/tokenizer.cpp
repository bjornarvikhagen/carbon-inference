#include <CoreFoundation/CFString.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <type_traits>

#include "tokenizer.h"

namespace carbon {

namespace {

// Preserve byte fallback for invalid UTF-8. Only checkpoints declaring NFC
// request this normalization, and special tokens are split off beforehand.
std::string normalize_nfc(std::string_view text) {
    auto input = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(text.data()),
                                         text.size(), kCFStringEncodingUTF8, false);
    if (!input) return std::string(text);
    auto normalized = CFStringCreateMutableCopy(nullptr, 0, input);
    CFRelease(input);
    if (!normalized) throw std::bad_alloc();
    std::unique_ptr<std::remove_pointer_t<CFMutableStringRef>, decltype(&CFRelease)> owned(normalized, CFRelease);
    CFStringNormalize(normalized, kCFStringNormalizationFormC);
    const auto range = CFRangeMake(0, CFStringGetLength(normalized));
    CFIndex bytes = 0;
    CFStringGetBytes(normalized, range, kCFStringEncodingUTF8, 0, false, nullptr, 0, &bytes);
    std::string out(bytes, '\0');
    CFStringGetBytes(normalized, range, kCFStringEncodingUTF8, 0, false,
                     reinterpret_cast<UInt8*>(out.data()), bytes, nullptr);
    return out;
}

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

struct Utf8Cp {
    uint32_t cp = 0;
    size_t next = 0;
};

inline Utf8Cp peek_utf8_cp(std::string_view s, size_t pos) {
    size_t p = pos;
    uint32_t cp = next_utf8_cp(s, p);
    return {cp, p};
}

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp >= 0x00C0 && cp <= 0x024F) return (cp != 0x00D7 && cp != 0x00F7);
    if (cp >= 0x0250 && cp <= 0x02AF) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 && cp <= 0x2FEF) return true;
    if (cp >= 0x3040 && cp <= 0x30FF) return true;  // Hiragana, Katakana
    if (cp >= 0x3100 && cp <= 0x9FFF) return true;  // Bopomofo, Hangul compat, CJK Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul Syllables
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;  // CJK Compatibility Ideographs
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true; // CJK Ext B-F
    return false;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

inline bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x200B) || cp == 0x3000;
}

inline bool is_newline_cp(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

inline bool is_contraction_at(std::string_view s, size_t i, size_t& out_len) {
    if (i >= s.size() || s[i] != '\'') return false;
    auto eq_ci = [](char a, char b) {
        return (a == b) || (a >= 'A' && a <= 'Z' && (a - 'A' + 'a') == b);
    };
    if (i + 2 < s.size()) {
        char c1 = s[i + 1];
        char c2 = s[i + 2];
        if ((eq_ci(c1, 'r') && eq_ci(c2, 'e')) ||
            (eq_ci(c1, 'v') && eq_ci(c2, 'e')) ||
            (eq_ci(c1, 'l') && eq_ci(c2, 'l'))) {
            out_len = 3;
            return true;
        }
    }
    if (i + 1 < s.size()) {
        char c1 = s[i + 1];
        if (eq_ci(c1, 's') || eq_ci(c1, 't') || eq_ci(c1, 'm') || eq_ci(c1, 'd')) {
            out_len = 2;
            return true;
        }
    }
    return false;
}

}  // namespace

void Tokenizer::init_byte_tables() {
    std::memset(unicode_to_byte_, 0, sizeof(unicode_to_byte_));
    std::memset(valid_unicode_byte_, 0, sizeof(valid_unicode_byte_));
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
            valid_unicode_byte_[cp] = true;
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
    const std::string& chat_template_hint,
    std::vector<int32_t> token_types,
    const std::string& pre_tokenizer,
    bool add_bos_token) {
    init_byte_tables();
    id_to_token_ = std::move(id_to_token);
    scores_ = std::move(scores);
    token_types_ = std::move(token_types);
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    byte_level_bpe_ = is_gpt2_byte_bpe;
    add_bos_token_ = add_bos_token;
    normalize_nfc_ = false;

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    special_tokens_.clear();
    is_control_token_.assign(id_to_token_.size(), 0);
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    stop_ids_.clear();
    if (eos_id_ >= 0) stop_ids_.push_back(eos_id_);

    const bool has_types = (token_types_.size() == id_to_token_.size());
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto& tok = id_to_token_[i];
        if (!tok.empty()) {
            token_to_id_[tok] = static_cast<int32_t>(i);
        }

        bool is_special = false;
        bool is_ctrl = false;
        if (has_types) {
            int32_t tt = token_types_[i];
            if (tt == 3) {  // CONTROL
                is_special = true;
                is_ctrl = true;
            } else if (tt == 4) {  // USER_DEFINED (e.g. <tool_call>)
                is_special = true;
                is_ctrl = false;
            }
        } else {
            if (tok.size() >= 4 && tok.front() == '<' && tok.back() == '>' &&
                (tok[1] == '|' || tok == "</s>" || tok == "<s>" || tok == "<think>" || tok == "</think>")) {
                is_special = true;
                is_ctrl = true;
            }
        }

        if (is_special && !tok.empty()) {
            special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
            special_first_byte_[static_cast<unsigned char>(tok[0])] = true;
            if (is_ctrl) {
                is_control_token_[i] = 1;
            }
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

    default_system_prompt_.clear();
    if (chat_template_hint.find("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.") !=
        std::string::npos) {
        default_system_prompt_ = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    }

    if (!pre_tokenizer.empty()) {
        pre_tokenizer_ = pre_tokenizer;
    } else if (template_style_ == "llama3") {
        pre_tokenizer_ = "llama3";
    } else {
        pre_tokenizer_ = "qwen2";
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
    std::vector<int32_t> tok_types(id_to_tok.size(), 1);
    if (added.is_array()) {
        for (size_t i = 0; i < added.size(); ++i) {
            int64_t id = added[i]["id"].as_int(-1);
            std::string content = added[i]["content"].as_string();
            bool is_special = added[i]["special"].as_bool(false);
            if (id >= 0 && static_cast<size_t>(id) < id_to_tok.size()) {
                id_to_tok[static_cast<size_t>(id)] = content;
                tok_types[static_cast<size_t>(id)] = is_special ? 3 : 4;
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

    // Safetensors checkpoints keep the chat template alongside tokenizer.json.
    // Recognize the same templates as the GGUF loader, without executing Jinja.
    std::string chat_template;
    std::ifstream config(std::filesystem::path(path).parent_path() / "tokenizer_config.json");
    if (config) {
        std::ostringstream text;
        text << config.rdbuf();
        chat_template = parse_json(text.str())["chat_template"].as_string();
    }
    init_from_vocab(std::move(id_to_tok), {}, std::move(merges), bos, eos, is_byte_bpe,
                    chat_template, std::move(tok_types));
    normalize_nfc_ = root["normalizer"]["type"].as_string() == "NFC";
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
    std::string normalized;
    if (normalize_nfc_ && std::any_of(text.begin(), text.end(), [](unsigned char b) { return b >= 128; })) {
        normalized = normalize_nfc(text);
        text = normalized;
    }
    std::vector<int32_t> out;
    if (text.empty()) return out;

    // Exact GPT-2 / Qwen2 / Llama-3 regex pre-tokenizer:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    const uint32_t max_num_digits = (pre_tokenizer_ == "qwen2") ? 1u : (pre_tokenizer_ == "llama3" ? 3u : 1000000u);
    std::vector<std::string_view> chunks;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        size_t start = i;
        size_t clen = 0;
        if (is_contraction_at(text, i, clen)) {
            i += clen;
            chunks.emplace_back(text.substr(start, i - start));
            continue;
        }

        Utf8Cp c0 = peek_utf8_cp(text, i);
        if (is_unicode_letter(c0.cp)) {
            i = c0.next;
            while (i < n) {
                Utf8Cp cn = peek_utf8_cp(text, i);
                if (!is_unicode_letter(cn.cp)) break;
                i = cn.next;
            }
        } else if (!is_newline_cp(c0.cp) && !is_unicode_number(c0.cp) && c0.next < n &&
                   is_unicode_letter(peek_utf8_cp(text, c0.next).cp)) {
            i = c0.next;
            while (i < n) {
                Utf8Cp cn = peek_utf8_cp(text, i);
                if (!is_unicode_letter(cn.cp)) break;
                i = cn.next;
            }
        } else if (is_unicode_number(c0.cp)) {
            i = c0.next;
            uint32_t dcnt = 1;
            while (i < n && dcnt < max_num_digits) {
                Utf8Cp cn = peek_utf8_cp(text, i);
                if (!is_unicode_number(cn.cp)) break;
                i = cn.next;
                ++dcnt;
            }
        } else if ((c0.cp == ' ' && c0.next < n && !is_unicode_ws(peek_utf8_cp(text, c0.next).cp) &&
                    !is_unicode_letter(peek_utf8_cp(text, c0.next).cp) &&
                    !is_unicode_number(peek_utf8_cp(text, c0.next).cp)) ||
                   (!is_unicode_ws(c0.cp) && !is_unicode_letter(c0.cp) && !is_unicode_number(c0.cp))) {
            if (c0.cp == ' ') i = c0.next;
            while (i < n) {
                Utf8Cp cn = peek_utf8_cp(text, i);
                if (is_unicode_ws(cn.cp) || is_unicode_letter(cn.cp) || is_unicode_number(cn.cp)) break;
                i = cn.next;
            }
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
        } else {
            // Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+
            size_t ws_end = i;
            size_t last_nl_end = 0;
            size_t prev_ws_start = i;
            size_t ws_count = 0;
            while (ws_end < n) {
                Utf8Cp cw = peek_utf8_cp(text, ws_end);
                if (!is_unicode_ws(cw.cp)) break;
                prev_ws_start = ws_end;
                ws_end = cw.next;
                ++ws_count;
                if (is_newline_cp(cw.cp)) last_nl_end = ws_end;
            }
            if (last_nl_end > i) {
                i = last_nl_end;
            } else if (ws_end == n) {
                i = ws_end;
            } else if (ws_count > 1) {
                i = prev_ws_start;
            } else {
                i = ws_end;
            }
        }
        chunks.emplace_back(text.substr(start, i - start));
    }

    std::string pair_buf;
    for (std::string_view chunk : chunks) {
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
                    pair_buf.assign(symbols[j]);
                    pair_buf.push_back(' ');
                    pair_buf.append(symbols[j + 1]);
                    auto it = merge_ranks_.find(pair_buf);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = static_cast<int>(j);
                    }
                } else if (!scores_.empty()) {
                    pair_buf.assign(symbols[j]);
                    pair_buf.append(symbols[j + 1]);
                    auto it = token_to_id_.find(pair_buf);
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
        if (special_first_byte_[static_cast<unsigned char>(text[pos])]) {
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

    // Handle <0xXX> byte fallback tokens:
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(raw.c_str(), "<0x%02X>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val));
        }
    }

    // Do not emit control tokens like <|im_end|> or <|endoftext|>
    if (static_cast<size_t>(token_id) < is_control_token_.size() && is_control_token_[static_cast<size_t>(token_id)]) {
        return "";
    }

    if (byte_level_bpe_) {
        std::string out;
        out.reserve(raw.size());
        size_t p = 0;
        while (p < raw.size()) {
            size_t prev = p;
            uint32_t cp = next_utf8_cp(raw, p);
            if (cp < 512 && valid_unicode_byte_[cp]) {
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
        if (!default_system_prompt_.empty() && (messages.empty() || messages[0].role != "system")) {
            prompt += "<|im_start|>system\n" + default_system_prompt_ + "<|im_end|>\n";
        }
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
