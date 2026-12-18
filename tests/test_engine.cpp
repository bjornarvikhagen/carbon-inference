#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <numeric>
#include <vector>

#include "backend.h"
#include "common.h"
#include "engine.h"
#include "kv_cache.h"
#include "loader.h"
#include "server.h"
#include "tokenizer.h"

#define ASSERT_TRUE(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

std::string raw_http_request(uint16_t port, const std::string& method, const std::string& path, const std::string& body = "") {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_TRUE(fd >= 0, "socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        int err = errno;
        ::close(fd);
        if (err == EPERM || err == EACCES) {
            return "__SANDBOX_NET_BLOCKED__";
        }
        ASSERT_TRUE(false, "connect() failed");
    }

    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;

    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        ASSERT_TRUE(n > 0, "send() failed");
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

void test_quantization_and_json() {
    float src[32];
    for (int i = 0; i < 32; ++i) {
        src[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.25f;
    }
    uint8_t qs[16];
    uint16_t scale_h = 0;
    carbon::quantize_block_q4_32(src, qs, &scale_h);

    float recon[32];
    carbon::dequantize_block_q4_32(qs, scale_h, recon);
    float max_err = 0.0f;
    float mse = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float diff = std::fabs(src[i] - recon[i]);
        max_err = std::max(max_err, diff);
        mse += diff * diff;
    }
    float rmse = std::sqrt(mse / 32.0f);
    ASSERT_TRUE(max_err <= 0.165f && rmse < 0.07f, "Q4_32 quantization error too high");

    // JSON parser with UTF-16 escape (\u0120 == 'Ġ')
    auto j = carbon::parse_json("{\"tok\":\"\\u0120hello\",\"n\":128256,\"flag\":true,\"arr\":[1,2,3]}");
    ASSERT_TRUE(j["tok"].as_string() == "\xC4\xA0hello", "JSON \\u0120 decode mismatch");
    ASSERT_TRUE(j["n"].as_int() == 128256, "JSON int mismatch");
    ASSERT_TRUE(j["flag"].as_bool() == true, "JSON bool mismatch");
    ASSERT_TRUE(j["arr"].size() == 3, "JSON array size mismatch");
    std::printf("[PASS] Quantization & JSON parser\n");
}

void test_tokenizer() {
    carbon::Tokenizer tok;
    tok.init_synthetic(1024);
    std::string text = "Hello world fast Metal GPU!";
    auto ids = tok.encode(text, false);
    ASSERT_TRUE(!ids.empty(), "Tokenizer returned empty ids");
    std::string decoded = tok.decode(ids);
    ASSERT_TRUE(decoded == text, "Tokenizer encode->decode roundtrip mismatch");

    std::vector<carbon::ChatMessage> msgs = {
        {"system", "You are helpful."},
        {"user", "Hi!"}
    };
    std::string chat = tok.apply_chat_template(msgs, true);
    auto chat_ids = tok.encode(chat, false);
    ASSERT_TRUE(chat_ids.size() > 4, "Chat template tokenization too short");
    char path[] = "/tmp/carbon-template-XXXXXX";
    ASSERT_TRUE(mkdtemp(path), "Tokenizer temp directory");
    const std::filesystem::path dir(path);
    std::ofstream(dir / "tokenizer.json")
        << R"({"normalizer":{"type":"NFC"},"model":{"vocab":{"e":0,"Ã":1,"©":2}}})";
    std::ofstream(dir / "tokenizer_config.json")
        << R"({"chat_template":"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."})";
    ASSERT_TRUE(tok.load_hf_json((dir / "tokenizer.json").string()), "Cannot load HF tokenizer");
    ASSERT_TRUE(tok.encode("e\u0301") == tok.encode("é") && tok.decode(tok.encode("é")) == "é",
                "HF tokenizer ignored NFC normalization");
    ASSERT_TRUE(tok.apply_chat_template({{"user", "Hi!"}}).starts_with("<|im_start|>system\nYou are Qwen,"),
                "Missing HF default system message");
    ASSERT_TRUE(tok.apply_chat_template(msgs) == chat, "Explicit system message was overridden");
    std::filesystem::remove_all(dir);
    std::printf("[PASS] Byte-level BPE Tokenizer & Chat Template\n");
}

void test_paged_kv_prefix_cache_and_lru() {
    carbon::PagedKVCacheManager kv(6); // 6 physical blocks = 96 tokens capacity
    std::vector<int32_t> prompt(40);   // 2 full blocks (32 tokens) + 8 tail tokens
    for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 100 + i;

    auto m0 = kv.match_and_pin_prefix(prompt);
    ASSERT_TRUE(m0.matched_tokens == 0, "Cold cache should match 0 tokens");

    std::vector<int32_t> b0;
    ASSERT_TRUE(kv.allocate_blocks(3, b0), "Failed initial block allocation");
    uint64_t h0 = kv.register_full_block(b0[0], 0, prompt.data());
    kv.register_full_block(b0[1], h0, prompt.data() + 16);
    kv.release_blocks(b0);

    // Warm lookup should match 2 full blocks (32 tokens)!
    auto m1 = kv.match_and_pin_prefix(prompt);
    ASSERT_TRUE(m1.matched_tokens == 32 && m1.matched_blocks.size() == 2,
                "Warm prefix cache should match 32 tokens (2 blocks)");

    // While m1's 2 blocks are pinned, we can allocate at most 4 more blocks (evicting unpinned cached blocks if needed)
    std::vector<int32_t> b_extra;
    ASSERT_TRUE(kv.allocate_blocks(4, b_extra), "Should allocate remaining 4 blocks");
    std::vector<int32_t> b_fail;
    ASSERT_TRUE(!kv.allocate_blocks(1, b_fail), "Should fail when all 6 blocks are pinned");

    kv.release_blocks(m1.matched_blocks);
    kv.release_blocks(b_extra);
    ASSERT_TRUE(kv.available_blocks() == 6, "All 6 blocks should be available after release");
    // Pin an additional page on each iteration to force one eviction.
    // Prefix lookup must still reach every surviving full page.
    constexpr uint32_t pages = 6;
    std::vector<int32_t> long_prompt(pages * carbon::KV_BLOCK_SIZE + 1);
    std::iota(long_prompt.begin(), long_prompt.end(), 1000);
    std::vector<int32_t> cached, pressure;
    ASSERT_TRUE(kv.allocate_blocks(pages, cached), "Failed to fill the cache");
    uint64_t parent = 0;
    for (uint32_t i = 0; i < pages; ++i)
        parent = kv.register_full_block(cached[i], parent, long_prompt.data() + i * carbon::KV_BLOCK_SIZE);
    kv.release_blocks(cached);
    for (uint32_t i = 1; i <= pages; ++i) {
        ASSERT_TRUE(kv.allocate_blocks(1, pressure), "Failed to evict an unpinned page");
        auto hit = kv.match_and_pin_prefix(long_prompt);
        ASSERT_TRUE(hit.matched_tokens == (pages - i) * carbon::KV_BLOCK_SIZE,
                    "LRU evicted a prefix page before its tail");
        kv.release_blocks(hit.matched_blocks);
    }
    kv.release_blocks(pressure);
    ASSERT_TRUE(kv.available_blocks() == pages, "Leaked blocks under eviction pressure");
    std::printf("[PASS] Paged KV Allocator, Prefix Cache & LRU Eviction\n");
}

void test_gguf_roundtrip_and_continuous_batching() {
    carbon::ModelWeights w1;
    carbon::Tokenizer t1;
    carbon::ModelLoader::build_synthetic_model("tiny", w1, t1, carbon::WeightDType::Q4_G32, 12345);

    const std::string tmp_gguf = "/tmp/carbon_unit_test_tiny.gguf";
    carbon::ModelLoader::save_gguf(tmp_gguf, w1, t1);

    carbon::ModelWeights w2;
    carbon::Tokenizer t2;
    carbon::LoadOptions lopts;
    lopts.target_dtype = carbon::WeightDType::Q4_G32;
    lopts.verbose = false;
    carbon::ModelLoader::load_gguf(tmp_gguf, w2, t2, lopts);
    ::unlink(tmp_gguf.c_str());

    carbon::EngineConfig ecfg;
    ecfg.max_batch_tokens = 32; // Force chunked prefill on prompts > 32 tokens!
    ecfg.max_concurrent_seqs = 16;
    ecfg.num_kv_blocks = 128;
    ecfg.enable_prefix_cache = true;

    carbon::InferenceEngine eng1(std::move(w1), std::move(t1), carbon::create_neon_backend(4), ecfg);
    carbon::InferenceEngine eng2(std::move(w2), std::move(t2), carbon::create_neon_backend(4), ecfg);

    std::vector<int32_t> test_prompt(38); // Crosses 2 KV blocks + triggers chunked prefill (38 > 32)!
    for (size_t i = 0; i < test_prompt.size(); ++i) test_prompt[i] = static_cast<int32_t>(10 + i);

    carbon::SamplingParams sp;
    sp.max_tokens = 16;
    sp.temperature = 0.0f;
    sp.ignore_eos = true;

    auto r1 = eng1.generate_from_tokens(test_prompt, sp);
    auto r2 = eng2.generate_from_tokens(test_prompt, sp);
    ASSERT_TRUE(r1.token_ids == r2.token_ids, "GGUF save->load greedy output mismatch!");

    // Warm prefix cache run on eng2 must match cold output bit-for-bit while reusing 32 prefix tokens!
    auto r2_warm = eng2.generate_from_tokens(test_prompt, sp);
    ASSERT_TRUE(r2_warm.cached_prefix_tokens == 32, "Expected 32 cached prefix tokens on warm query");
    ASSERT_TRUE(r2_warm.token_ids == r1.token_ids, "Warm prefix-cached generation diverged from cold generation!");

    // Concurrent continuous-batching equivalence test across 6 heterogeneous requests
    std::vector<std::vector<int32_t>> prompts(6);
    std::vector<std::vector<int32_t>> sequential_expected(6);
    for (int i = 0; i < 6; ++i) {
        size_t plen = 7 + static_cast<size_t>(i) * 9; // Lengths: 7, 16, 25, 34, 43, 52
        prompts[static_cast<size_t>(i)].resize(plen);
        for (size_t j = 0; j < plen; ++j) {
            prompts[static_cast<size_t>(i)][j] = static_cast<int32_t>(20 + i * 13 + (j % 50));
        }
        sequential_expected[static_cast<size_t>(i)] =
            eng1.generate_from_tokens(prompts[static_cast<size_t>(i)], sp).token_ids;
    }

    std::vector<std::future<carbon::GenerationResult>> futs;
    for (int i = 0; i < 6; ++i) {
        futs.push_back(std::async(std::launch::async, [&eng2, p = prompts[static_cast<size_t>(i)], sp]() mutable {
            return eng2.generate_from_tokens(std::move(p), sp);
        }));
    }
    for (int i = 0; i < 6; ++i) {
        auto concurrent_res = futs[static_cast<size_t>(i)].get();
        ASSERT_TRUE(concurrent_res.token_ids == sequential_expected[static_cast<size_t>(i)],
                    "Continuous batching output diverged from isolated single-stream output!");
    }

    eng1.stop();
    eng2.stop();
    std::printf("[PASS] GGUF v3 Round-Trip, Chunked Prefill, Prefix Cache & Continuous Batching Equivalence\n");
}

// Fill whole GGML blocks, including the high scale bits and signed Q6_K scales.
// Tiny uses dimensions divisible by 256 and a tied LM head.
void make_mixed_model(carbon::ModelWeights& w, carbon::Tokenizer& tok) {
    using carbon::WeightDType;
    std::mt19937 rng(897);
    auto fill = [&](carbon::QuantMatrix& m, WeightDType type) {
        m.dtype = type;
        m.scales.reset();
        m.data.allocate(m.memory_bytes());
        bool q4 = type == WeightDType::Q4_K;
        unsigned stride = q4 ? 144 : 210;
        for (size_t i = 0; i < m.memory_bytes(); i += stride) {
            auto b = m.data.ptr + i;
            for (unsigned j = 0; j < stride; ++j) b[j] = rng() & 255;
            const uint16_t d = carbon::fp32_to_fp16(q4 ? 0.000075f : 0.000016f);
            std::memcpy(b + (q4 ? 0 : 208), &d, sizeof(d));
            if (q4) {
                const uint16_t minimum = carbon::fp32_to_fp16(0.00056f);
                std::memcpy(b + 2, &minimum, sizeof(minimum));
            }
        }
    };
    fill(w.tok_embeddings, WeightDType::Q6_K);
    for (auto& l : w.layers) {
        if (&l == &w.layers.front()) {
            l.w_qkv.rows -= w.config.kv_dim();
            l.w_v.rows = w.config.kv_dim();
            l.w_v.cols = w.config.hidden_dim;
            fill(l.w_v, WeightDType::Q6_K);
        }
        fill(l.w_qkv, WeightDType::Q4_K);
        fill(l.w_gate_up, WeightDType::Q4_K);
        fill(l.w_down, WeightDType::Q6_K);
    }
    auto path = "/tmp/carbon_mixed_" + std::to_string(getpid()) + ".gguf";
    carbon::ModelLoader::save_gguf(path, w, tok);
    carbon::ModelWeights copy;
    carbon::Tokenizer loaded_tok;
    carbon::ModelLoader::load(path, copy, loaded_tok, {});
    ::unlink(path.c_str());
    auto check = [](const carbon::QuantMatrix& a, const carbon::QuantMatrix& b) {
        ASSERT_TRUE(a.dtype == b.dtype && a.memory_bytes() == b.memory_bytes(), "Wrong K type or stride");
        ASSERT_TRUE(!std::memcmp(a.data.ptr, b.data.ptr, a.memory_bytes()), "K block changed on round trip");
    };
    check(w.tok_embeddings, copy.tok_embeddings);
    for (size_t i=0; i<w.layers.size(); ++i) {
        check(w.layers[i].w_qkv, copy.layers[i].w_qkv);
        if (w.layers[i].w_v.rows) check(w.layers[i].w_v, copy.layers[i].w_v);
        check(w.layers[i].w_gate_up, copy.layers[i].w_gate_up);
        check(w.layers[i].w_down, copy.layers[i].w_down);
    }
    w = std::move(copy);
}

// Generate a real-format, intentionally unaligned Safetensors file so
// CPU/GPU parity also covers loading, transposition and projection fusion.
void load_affine_fixture(carbon::ModelWeights& w, carbon::Tokenizer& tok) {
    char path[] = "/tmp/carbon-mlx-XXXXXX";
    ASSERT_TRUE(mkdtemp(path), "Cannot create fixture directory");
    const std::filesystem::path dir(path);
    std::ofstream(dir / "config.json") << R"({
        "model_type":"qwen2", "num_hidden_layers":1, "hidden_size":256,
        "vocab_size":1024, "num_attention_heads":2, "num_key_value_heads":1,
        "intermediate_size":512, "quantization":{"bits":4,"group_size":64}
    })";
    std::mt19937 rng(72);
    std::ostringstream header;
    std::vector<uint32_t> words;
    header << "{";
    auto tensor = [&](std::string name, bool packed, unsigned rows, unsigned cols, float val) {
        size_t start = words.size() * 4;
        if (start) header << ",";
        header << "\"" << name << "\":{\"dtype\":\"" << (packed ? "U32" : "F16") << "\",\"shape\":[" << rows;
        if (cols) header << "," << cols;
        unsigned count = rows * std::max(1u, cols);
        for (unsigned i = 0; i < count; i += packed ? 1 : 2) {
            uint32_t v = carbon::fp32_to_fp16(val);
            words.push_back(packed ? rng() : (v | (v << 16)));
        }
        header << "],\"data_offsets\":[" << start << "," << words.size() * 4 << "]}";
    };
    auto matrix = [&](std::string name, unsigned rows, unsigned cols) {
        tensor(name + ".weight", true, rows, cols / 8, 0);
        tensor(name + ".scales", false, rows, cols / 64, 0.0078125f);
        tensor(name + ".biases", false, rows, cols / 64, -0.05859375f);
    };
    matrix("model.embed_tokens", 1024, 256);
    auto first_word = words.front();
    tensor("model.norm.weight", false, 256, 0, 1);
    std::string lp = "model.layers.0.";
    tensor(lp + "input_layernorm.weight", false, 256, 0, 1);
    tensor(lp + "post_attention_layernorm.weight", false, 256, 0, 1);
    matrix(lp + "self_attn.q_proj", 256, 256);
    matrix(lp + "self_attn.k_proj", 128, 256);
    matrix(lp + "self_attn.v_proj", 128, 256);
    matrix(lp + "self_attn.o_proj", 256, 256);
    matrix(lp + "mlp.gate_proj", 512, 256);
    matrix(lp + "mlp.up_proj", 512, 256);
    matrix(lp + "mlp.down_proj", 256, 512);
    header << "}";
    auto json = header.str();
    if (json.size() % 2 == 0) json += ' ';
    uint64_t size = json.size();
    std::ofstream file(dir / "model.safetensors", std::ios::binary);
    file.write(reinterpret_cast<const char*>(&size), 8);
    file.write(json.data(), size);
    file.write(reinterpret_cast<const char*>(words.data()), words.size() * 4);
    file.close();
    carbon::ModelLoader::load(path, w, tok);
    std::filesystem::remove_all(dir);
    ASSERT_TRUE(w.tok_embeddings.dtype == carbon::WeightDType::Q4_A64, "Wrong affine dtype");
    float row[256];
    carbon::unpack_weight_row(w.tok_embeddings, 0, row);
    for (unsigned i = 0; i < 8; ++i) {
        float expected = ((first_word >> (i * 4)) & 15) * 0.0078125f - 0.05859375f;
        ASSERT_TRUE(row[i] == expected, "Affine nibble order changed");
    }
}

// Reference uses the actual Metal logits so this isolates selection from
// small CPU/GPU rounding differences in the preceding transformer layers.
static int32_t reference_sample(const std::vector<float>& scores, carbon::RowSampling p) {
    std::vector<int32_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (p.k == carbon::RowSampling::full_distribution)
        p.k = ids.size();
    else
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    const float peak = *std::max_element(scores.begin(), scores.end());
    std::vector<float> mass(p.k);
    for (unsigned i = 0; i < p.k; ++i)
        mass[i] = std::exp((scores[ids[i]] - peak) * p.inv_temp);
    float total = std::accumulate(mass.begin(), mass.end(), 0.0f);
    float kept = 0;
    unsigned n = 0;
    while (n < p.k && (!n || mass[n] >= p.min_p)) {
        kept += mass[n++];
        if (p.top_p < 0.9999f && kept >= p.top_p * total) break;
    }
    float cdf = 0;
    for (unsigned i = 0; i < n; ++i) {
        cdf += mass[i];
        if (p.uniform * kept <= cdf) return ids[i];
    }
    return ids[n-1];
}

// Use uniform logits to make seeded draws comparable across backends even
// when CPU and Metal transformer arithmetic differ. Include CPU-only rows.
static void test_mixed_sampling(std::unique_ptr<carbon::ComputeBackend> metal) {
    auto generate = [](std::unique_ptr<carbon::ComputeBackend> backend) {
        carbon::ModelWeights w;
        carbon::Tokenizer tok;
        carbon::ModelLoader::build_synthetic_model("tiny", w, tok, carbon::WeightDType::FP16, 42);
        std::memset(w.final_norm.ptr, 0, w.final_norm.size_bytes);
        carbon::EngineConfig cfg;
        cfg.num_kv_blocks = 16;
        cfg.max_batch_tokens = 32;
        cfg.max_concurrent_seqs = 8;
        carbon::InferenceEngine engine(std::move(w), std::move(tok), std::move(backend), cfg);
        std::vector<std::vector<int32_t>> tokens(5);
        for (int i = 0; i < 5; ++i) {
            carbon::SamplingParams sp;
            sp.ignore_eos = true;
            sp.max_tokens = 6;
            sp.seed = 123 + i;
            sp.temperature = i == 0 ? 0 : 0.7f;
            sp.top_k = i == 1 ? 0 : i == 2 ? 80 : 40;
            if (i == 3) sp.top_p = 0.75f;
            if (i == 4) sp.repetition_penalty = 1.1f;
            engine.submit_request({10, 11+i}, sp, [&, i](const carbon::StreamChunk& ch) {
                if (ch.token_id >= 0) tokens[i].push_back(ch.token_id);
                return true;
            });
        }
        for (int i = 0; i < 6; ++i) engine.step_once();

        // Stop after a single-token prompt while the next slot is queued.
        // Another request may immediately reuse the released page.
        carbon::SamplingParams greedy;
        greedy.max_tokens = 4;
        greedy.ignore_eos = true;
        unsigned emitted = 0;
        engine.submit_request({33}, greedy, [&](const carbon::StreamChunk&) {
            ++emitted;
            return false;
        });
        engine.step_once();
        engine.submit_request({44}, greedy, [&](const carbon::StreamChunk& chunk) {
            ASSERT_TRUE(chunk.token_id == 0, "Cancelled request leaked into next decode");
            ++emitted;
            return true;
        });
        for (int i = 0; i < 4; ++i) engine.step_once();
        ASSERT_TRUE(emitted == 5, "Wrong callback count after cancellation");
        return tokens;
    };
    auto gpu = generate(std::move(metal));
    auto cpu = generate(carbon::create_neon_backend(4));
    for (const auto& seq : gpu) ASSERT_TRUE(seq.size() == 6, "Missing sampled tokens");
    ASSERT_TRUE(gpu == cpu, "Seeded mixed sampling diverged between Metal and CPU");
    std::printf("[PASS] Seeded mixed greedy, temperature, top-k and CPU fallback sampling\n");
}

void test_prompt_lookup_and_scheduling() {
    using namespace carbon;
    ModelWeights w;
    Tokenizer tok;
    ModelLoader::build_synthetic_model("tiny", w, tok, WeightDType::FP16, 58);
    // Force tied logits. Greedy NEON emits 0, including after a rejected draft.
    std::memset(w.final_norm.ptr, 0, w.final_norm.size_bytes);
    EngineConfig cfg;
    cfg.draft_tokens = 7;
    cfg.mixed_prefill = 2;
    cfg.num_kv_blocks = 16;
    cfg.max_batch_tokens = 16;
    cfg.max_concurrent_seqs = 2;
    InferenceEngine engine(std::move(w), std::move(tok), create_neon_backend(2), cfg);
    SamplingParams sp;
    sp.max_tokens = 38;
    sp.ignore_eos = true;
    // A 12-token match after the first emitted zero, two correct proposals
    // and then a deliberate mismatch. Position 26 has room before page end.
    const std::vector<int32_t> prompt{1,2,3,4,5,6,7,8,9,10,11,0,0,0,7,
                                      1,2,3,4,5,6,7,8,9,10,11};
    int calls = 0;
    engine.submit_request(prompt, sp, [&](const StreamChunk& ch) {
        ASSERT_TRUE(ch.token_id == 0, "Rejected draft escaped");
        ++calls;
        ASSERT_TRUE(ch.finished == (calls == 38), "Draft generation limit");
        return true;
    });
    int steps = 0;
    while (engine.step_once()) ++steps;
    auto m = engine.metrics();
    ASSERT_TRUE(calls == 38 && steps < calls && m.total_generated_tokens == 38, "Prompt lookup acceleration");
    ASSERT_TRUE(m.draft_proposed > m.draft_accepted && m.draft_accepted > 0, "Draft acceptance and rejection");
    ASSERT_TRUE(!m.kv_used_blocks, "Leaked draft pages");

    calls = 0;
    engine.submit_request(prompt, sp, [&](const StreamChunk&) { return ++calls < 3; });
    while (engine.step_once()) {}
    ASSERT_TRUE(calls == 3 && !engine.metrics().kv_used_blocks, "Cancellation during verification");
    calls = 0;
    sp.stop_strings = {"<unk><unk><unk>"};
    engine.submit_request(prompt, sp, [&](const StreamChunk& ch) {
        ++calls;
        ASSERT_TRUE(ch.text_delta.empty(), "Part of a stop string leaked to the client");
        if (ch.finished) ASSERT_TRUE(ch.finish_reason == "stop", "Missed stop string");
        return true;
    });
    while (engine.step_once()) {}
    ASSERT_TRUE(calls == 3, "Emitted past a stop string in a draft");
    sp.stop_strings.clear();
    auto proposed = engine.metrics().draft_proposed;
    engine.submit_request({1,2,3,0,0,0,7,1,2,3}, sp, nullptr);
    while (engine.step_once()) {}
    ASSERT_TRUE(engine.metrics().draft_proposed == proposed, "Drafted from a short phrase");
    sp.max_tokens = 26;
    engine.submit_request({10,11,12,13,14,15}, sp, nullptr);
    while (engine.step_once()) {}
    ASSERT_TRUE(engine.metrics().draft_proposed == proposed, "Drafted from the answer itself");
    sp.repetition_penalty = 1.2f;
    sp.max_tokens = 5;
    engine.submit_request(prompt, sp, nullptr);
    while (engine.step_once()) {}
    ASSERT_TRUE(engine.metrics().draft_proposed == proposed, "Penalty must disable drafting");

    // The first request streams throughout a competing 10-token prefill.
    sp.repetition_penalty = 1;
    int first = 0, second = 0;
    engine.submit_request({7}, sp, [&](const StreamChunk&) { ++first; return true; });
    engine.step_once();
    engine.submit_request(std::vector<int32_t>(10, 9), sp, [&](const StreamChunk&) { ++second; return true; });
    for (int i = 2; i <= 5; ++i) {
        engine.step_once();
        ASSERT_TRUE(first == i && second == 0, "Mixed prefill exceeded budget or stalled decode");
    }
    while (engine.step_once()) {}
    ASSERT_TRUE(second == 5, "Competing prompt did not finish");
    sp.stop_strings = {"unk><u", "nk>"};
    auto partial = engine.generate_from_tokens({9}, sp);
    ASSERT_TRUE(partial.text == "<u" && partial.finish_reason == "stop", "Mid-token stop handling");
    sp.stop_strings = {"<unk><unk>!"};
    sp.max_tokens = 2;
    ASSERT_TRUE(engine.generate_from_tokens({9}, sp).text == "<unk><unk>", "Length dropped stop prefix");
    sp.stop_strings.clear();
    sp.max_tokens = 5;
    auto cancelled = engine.generate_from_tokens(prompt, sp,
        [](const StreamChunk& ch) { return ch.completion_tokens < 3; });
    ASSERT_TRUE(cancelled.finish_reason == "cancelled" && cancelled.completion_tokens == 3,
                "Synchronous stream cancellation");
    engine.stop();
    std::printf("[PASS] Draft verification, cancellation, page boundaries and mixed scheduling\n");
}

// Deterministic byte fallback tokens, including incomplete characters at EOS.
void test_stream_pieces() {
    using namespace carbon;
    class Script : public ComputeBackend {
        size_t offset = 0;
    public:
        std::vector<int32_t> tokens;
        BackendInfo info() const override { return {}; }
        void init(const ModelWeights&, uint32_t, uint32_t, uint32_t) override {}
        void read_logits_row_fp32(uint32_t, float*) const override {}
        size_t kv_cache_bytes() const override { return 0; }
        void forward(const RaggedBatchInput& batch, int32_t* out) override {
            ASSERT_TRUE(batch.num_logit_tokens == 1 && batch.greedy_only, "Expected one greedy row");
            *out = tokens.at(offset++);
        }
    };
    auto script = std::make_unique<Script>();
    for (unsigned char byte : std::string("Hi 🐧!END")) script->tokens.push_back(4 + byte);
    script->tokens.insert(script->tokens.end(), {2, 4 + 0xf0, 4 + 0x9f, 2});
    ModelWeights w;
    Tokenizer tok;
    ModelLoader::build_synthetic_model("tiny", w, tok, WeightDType::FP16);
    EngineConfig cfg;
    cfg.num_kv_blocks = 4;
    InferenceEngine engine(std::move(w), std::move(tok), std::move(script), cfg);
    SamplingParams sp;
    sp.stop_strings = {"END!"};
    std::string streamed;
    auto result = engine.generate_from_tokens({5}, sp, [&](const StreamChunk& ch) {
        if (ch.text_delta.find_first_of("🐧") != std::string::npos)
            ASSERT_TRUE(ch.text_delta == "🐧", "Partial UTF-8 in a stream event");
        streamed += ch.text_delta;
        return true;
    });
    ASSERT_TRUE(result.text == "Hi 🐧!END" && result.text == streamed, "UTF-8 or pending stop lost at EOS");
    ASSERT_TRUE(engine.generate_from_tokens({5}, sp).text == "\xef\xbf\xbd", "Incomplete UTF-8 at EOS");
    std::printf("[PASS] Streaming UTF-8, stop prefix and EOS flushing\n");
}

void test_prefix_snapshot() {
    using namespace carbon;
    char dir[] = "/tmp/carbon-prefix-XXXXXX";
    ASSERT_TRUE(mkdtemp(dir), "Prefix temp directory");
    EngineConfig cfg;
    cfg.num_kv_blocks = 16;
    cfg.max_batch_tokens = 13;
    cfg.prefix_file = std::string(dir) + "/prefix";
    cfg.prefix_snapshot = std::string(dir) + "/test.carbon-kv";
    std::string prompt(48, 'x');
    std::ofstream(cfg.prefix_file) << prompt;
    auto run = [&](int seed, bool q8) {
        ModelWeights w;
        Tokenizer tok;
        ModelLoader::build_synthetic_model("tiny", w, tok, WeightDType::FP16, seed);
        InferenceEngine eng(std::move(w), std::move(tok), create_metal_backend("", q8), cfg);
        SamplingParams sp;
        sp.max_tokens = 5;
        sp.ignore_eos = true;
        auto r = eng.generate(prompt + "y", sp);
        ASSERT_TRUE(r.cached_prefix_tokens == 48, "Snapshot prefix miss");
        return r.token_ids;
    };
    for (bool q8 : {false, true}) {
        auto ids = run(11, q8);
        ASSERT_TRUE(ids == run(11, q8), "Restored prefix changed generation");
        auto rejected = [&](int seed) {
            try { run(seed, q8); }
            catch (const std::runtime_error& e) {
                return std::string(e.what()).find("Invalid prefix snapshot") != std::string::npos;
            }
            return false;
        };
        ASSERT_TRUE(rejected(12), "Accepted snapshot from different model");
        std::fstream file(cfg.prefix_snapshot, std::ios::in | std::ios::out | std::ios::binary);
        file.seekg(-1, std::ios::end);
        int byte = file.get();
        file.seekp(-1, std::ios::end);
        file.put(char(byte ^ 1));
        file.close();
        ASSERT_TRUE(rejected(11), "Accepted malformed snapshot");
        std::filesystem::remove(cfg.prefix_snapshot);
    }
    std::filesystem::remove(cfg.prefix_file);
    std::filesystem::remove(dir);
    std::printf("[PASS] FP16 and Q8 prefix snapshots, stale model and invalid payload rejection\n");
}

void test_metal_vs_neon_parity_if_available() {
    auto metal = carbon::create_metal_backend();
    if (!metal) {
        std::printf(
            "[SKIP] Metal GPU device unavailable in sandbox; run outside sandbox to verify Metal parity\n");
        return;
    }

    std::printf("[INFO] Testing Metal GPU (%s) vs ARM NEON numerical parity...\n",
                metal->info().device_name.c_str());

    // Test both Q4_G32 and FP16, including Qwen2.5 QKV bias + Qwen3 QK-Norm + M=1, M=4, M=37, and Split-K
    // (kv_len=160)!
    for (carbon::WeightDType dt : {carbon::WeightDType::Q4_G32, carbon::WeightDType::FP16,
                                   carbon::WeightDType::AUTO, carbon::WeightDType::Q4_A64}) {
        carbon::ModelWeights w;
        carbon::Tokenizer tok;
        if (dt == carbon::WeightDType::Q4_A64) {
            load_affine_fixture(w, tok);
        } else {
            carbon::ModelLoader::build_synthetic_model(
                "tiny", w, tok, dt == carbon::WeightDType::AUTO ? carbon::WeightDType::FP16 : dt, 777);
            if (dt == carbon::WeightDType::AUTO) make_mixed_model(w, tok);
        }

        // Enable both Qwen2.5 QKV bias and Qwen3 QK-Norm to exercise every fused shader branch!
        w.config.has_qkv_bias = true;
        w.config.has_qk_norm = true;
        for (auto& l : w.layers) {
            l.b_qkv.allocate(static_cast<size_t>(w.config.qkv_dim()) * sizeof(float));
            for (uint32_t i = 0; i < w.config.qkv_dim(); ++i) {
                l.b_qkv.as<float>()[i] = 0.01f * std::sin(static_cast<float>(i));
            }
            l.q_norm.allocate(static_cast<size_t>(w.config.head_dim) * sizeof(float));
            l.k_norm.allocate(static_cast<size_t>(w.config.head_dim) * sizeof(float));
            for (uint32_t i = 0; i < w.config.head_dim; ++i) {
                l.q_norm.as<float>()[i] = 1.0f + 0.05f * std::cos(static_cast<float>(i));
                l.k_norm.as<float>()[i] = 1.0f - 0.05f * std::sin(static_cast<float>(i));
            }
        }

        auto m_back = carbon::create_metal_backend();
        auto q8 = carbon::create_metal_backend("", true, true);
        q8->init(w, 64, 256, 16);
        auto n_back = carbon::create_neon_backend(4);
        m_back->init(w, 64, 256, 16);
        n_back->init(w, 64, 256, 16);

        ASSERT_TRUE(q8->kv_cache_bytes()*16 == m_back->kv_cache_bytes()*9, "Q8 KV footprint");
        auto check_q8 = [&](const carbon::RaggedBatchInput& batch) {
            std::vector<int32_t> ids(batch.num_logit_tokens);
            q8->forward(batch, ids.data());
            std::vector<float> ref(w.config.vocab_size), got(w.config.vocab_size);
            for (uint32_t row = 0; row < ids.size(); ++row) {
                m_back->read_logits_row_fp32(row, ref.data());
                q8->read_logits_row_fp32(row, got.data());
                for (size_t i = 0; i < got.size(); ++i)
                    ASSERT_TRUE(std::fabs(ref[i] - got[i]) < 0.1f, "Q8 KV logit parity");
            }
        };
        // Step A: Prefill M = 159 tokens (tests simdgroup_matrix GEMM with non-multiple-of-32 M=159!)
        std::vector<int32_t> toks(159), pos(159), slots(159), btable(11);
        for (int b = 0; b < 11; ++b) btable[static_cast<size_t>(b)] = b * 2; // Non-contiguous paged blocks!
        for (int i = 0; i < 159; ++i) {
            toks[static_cast<size_t>(i)] = 5 + (i * 7) % 500;
            pos[static_cast<size_t>(i)] = i;
            slots[static_cast<size_t>(i)] = btable[static_cast<size_t>(i / 16)] * 16 + (i % 16);
        }
        carbon::SequenceAttnMeta sm{0, 159, 159, 0};
        int32_t logit_idx = 158;
        int32_t g_metal = -1, g_neon = -2;

        carbon::RaggedBatchInput inp{};
        inp.token_ids = toks.data();
        inp.positions = pos.data();
        inp.kv_slots = slots.data();
        inp.total_tokens = 159;
        inp.seq_meta = &sm;
        inp.num_seqs = 1;
        inp.block_tables = btable.data();
        inp.total_block_table_entries = static_cast<uint32_t>(btable.size());
        inp.logit_token_indices = &logit_idx;
        inp.num_logit_tokens = 1;
        inp.greedy_only = true;

        m_back->forward(inp, &g_metal);
        n_back->forward(inp, &g_neon);
        check_q8(inp);

        std::vector<float> lm(w.config.vocab_size), ln(w.config.vocab_size);
        m_back->read_logits_row_fp32(0, lm.data());
        n_back->read_logits_row_fp32(0, ln.data());

        float max_diff_prefill = 0.0f;
        for (uint32_t v = 0; v < w.config.vocab_size; ++v) {
            max_diff_prefill = std::max(max_diff_prefill, std::fabs(lm[v] - ln[v]));
        }
        ASSERT_TRUE(max_diff_prefill < 0.05f, "Metal vs NEON prefill (M=159 simdgroup_matrix) logit diff > 0.05");
        ASSERT_TRUE(g_metal == g_neon, "Metal vs NEON prefill greedy argmax mismatch");

        if (dt == carbon::WeightDType::Q4_A64 || dt == carbon::WeightDType::AUTO) {
            // Tail rows in the 16- and 32-row tiles and a partially filled KV page.
            for (int len : {13, 25}) {
                sm.q_len = sm.kv_len = inp.total_tokens = len;
                logit_idx = len - 1;
                m_back->forward(inp, &g_metal);
                n_back->forward(inp, &g_neon);
                check_q8(inp);
                m_back->read_logits_row_fp32(0, lm.data());
                n_back->read_logits_row_fp32(0, ln.data());
                for (uint32_t v = 0; v < w.config.vocab_size; ++v)
                    ASSERT_TRUE(std::fabs(lm[v] - ln[v]) < 0.05f, "Quantized partial-tile parity");
            }
        }

        // Step B: Decode M = 1 at kv_len = 160 (triggers Split-K FlashDecoding + q4_gemv_m1!)
        int32_t d_tok = g_metal;
        int32_t d_pos = 159;
        int32_t d_slot = btable[159 / 16] * 16 + (159 % 16);
        carbon::SequenceAttnMeta d_sm{0, 1, 160, 0};
        int32_t d_lidx = 0;

        inp.token_ids = &d_tok;
        inp.positions = &d_pos;
        inp.kv_slots = &d_slot;
        inp.total_tokens = 1;
        inp.seq_meta = &d_sm;
        inp.logit_token_indices = &d_lidx;

        m_back->forward(inp, &g_metal);
        n_back->forward(inp, &g_neon);
        check_q8(inp);
        m_back->read_logits_row_fp32(0, lm.data());
        n_back->read_logits_row_fp32(0, ln.data());

        float max_diff_decode = 0.0f;
        for (uint32_t v = 0; v < w.config.vocab_size; ++v) {
            max_diff_decode = std::max(max_diff_decode, std::fabs(lm[v] - ln[v]));
        }
        ASSERT_TRUE(max_diff_decode < 0.05f, "Metal vs NEON Split-K decode (M=1) logit diff > 0.05");
        ASSERT_TRUE(g_metal == g_neon, "Metal vs NEON Split-K decode greedy argmax mismatch");

        // Compare the same trajectory with and without Metal feedback.
        // Cross a noncontiguous page boundary, override a predicted input,
        // then abandon the last in-flight step for a different batch.
        auto decode = [&](bool pipeline) {
            auto one = inp;
            std::vector<int32_t> ids;
            int32_t id = g_metal;
            one.stream_id = pipeline ? 7 : 0;
            one.more_decode_steps = pipeline;
            for (d_pos = 159; d_pos < 174; ++d_pos) {
                d_slot = btable[d_pos / 16] * 16 + d_pos % 16;
                d_sm.kv_len = d_pos + 1;
                d_tok = d_pos == 165 ? (id + 1) % w.config.vocab_size : id;
                m_back->forward(one, &id);
                ids.push_back(id);
                if (pipeline)
                    ASSERT_TRUE((m_back->logits_fp16_ptr() == nullptr) == (d_pos % 16 != 15),
                                "Lookahead must stop at the page boundary");
            }
            return ids;
        };
        auto synchronous = decode(false);
        auto pipelined = decode(true);
        ASSERT_TRUE(synchronous == pipelined, "Metal feedback changed greedy IDs");

        // Step C: Batched Decode M = 4 (exercises q4_gemv_batched / fp16_gemv_batched!)
        int32_t b_toks[4] = {11, 22, 33, 44};
        int32_t b_pos[4] = {0, 0, 0, 0};
        int32_t b_slots[4] = {20 * 16, 21 * 16, 22 * 16, 23 * 16};
        int32_t b_tables[4] = {20, 21, 22, 23};
        carbon::SequenceAttnMeta b_sm[4] = {{0, 1, 1, 0}, {1, 1, 1, 1}, {2, 1, 1, 2}, {3, 1, 1, 3}};
        int32_t b_lidx[4] = {0, 1, 2, 3};
        int32_t bg_m[4]{}, bg_n[4]{};

        inp.token_ids = b_toks;
        inp.positions = b_pos;
        inp.kv_slots = b_slots;
        inp.total_tokens = 4;
        inp.seq_meta = b_sm;
        inp.num_seqs = 4;
        inp.block_tables = b_tables;
        inp.total_block_table_entries = 4;
        inp.logit_token_indices = b_lidx;
        inp.num_logit_tokens = 4;

        m_back->forward(inp, bg_m);
        n_back->forward(inp, bg_n);
        check_q8(inp);
        for (int s = 0; s < 4; ++s) {
            m_back->read_logits_row_fp32(s, lm.data());
            n_back->read_logits_row_fp32(s, ln.data());
            for (uint32_t v = 0; v < w.config.vocab_size; ++v)
                ASSERT_TRUE(std::fabs(lm[v] - ln[v]) < 0.05f, "Batched decode logit parity");
            ASSERT_TRUE(bg_m[s] == bg_n[s], "Metal vs NEON M=4 batched GEMV argmax mismatch");
        }

        carbon::RowSampling rows[] = {{1}, {40, 1.4f, 0.82f, 0, 0.73f},
                                      {64, 3.0f, 1, 0.4f, 0.91f}, {0}};
        inp.greedy_only = false;
        inp.sampling = rows;
        m_back->forward(inp, bg_m);
        for (int s = 0; s < 4; ++s) {
            m_back->read_logits_row_fp32(s, lm.data());
            if (rows[s].k)
                ASSERT_TRUE(bg_m[s] == reference_sample(lm, rows[s]), "Mixed Metal top-k selection");
            else
                ASSERT_TRUE(std::max_element(lm.begin(), lm.end()) - lm.begin() == bg_n[s],
                            "CPU fallback row logits unavailable");
        }
        for (int s = 0; s < 4; ++s)
            rows[s] = {carbon::RowSampling::full_distribution, 1.2f, 1, 0, 0.12f + 0.25f*s};
        m_back->forward(inp, bg_m);
        for (int s = 0; s < 4; ++s) {
            m_back->read_logits_row_fp32(s, lm.data());
            ASSERT_TRUE(bg_m[s] == reference_sample(lm, rows[s]), "Full Metal temperature sampling");
        }

        if (dt == carbon::WeightDType::FP16) {
            // Equal logits put all 64 winners in the same 256-token block.
            auto& head = w.lm_head_tied ? w.tok_embeddings : w.lm_head;
            std::memset(head.data.ptr, 0, head.data.size_bytes);
            m_back->init(w, 64, 256, 16);
            rows[0] = {1};
            rows[2] = {64, 1, 1, 0, 0.999f};
            m_back->forward(inp, bg_m);
            ASSERT_TRUE(bg_m[0] == 0 && bg_m[2] == 63, "Top-k ties must use ascending token IDs");
        }

        std::printf("[PASS] Metal 3 GPU vs ARM NEON Parity (%s): prefill_max_diff=%.5f, splitk_decode_max_diff=%.5f\n",
                    dt == carbon::WeightDType::AUTO ? "Q4_K/Q6_K/FP16" : carbon::weight_dtype_name(dt),
                    max_diff_prefill, max_diff_decode);
    }
    test_mixed_sampling(std::move(metal));
    test_prefix_snapshot();
}

void test_http_and_sse_server() {
    carbon::ModelWeights w;
    carbon::Tokenizer tok;
    carbon::ModelLoader::build_synthetic_model("tiny", w, tok, carbon::WeightDType::Q4_G32);

    std::unique_ptr<carbon::ComputeBackend> backend = carbon::create_metal_backend();
    if (!backend) backend = carbon::create_neon_backend(4);

    carbon::EngineConfig ecfg;
    ecfg.num_kv_blocks = 64;
    carbon::InferenceEngine engine(std::move(w), std::move(tok), std::move(backend), ecfg);

    carbon::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.http_workers = 8;
    carbon::HttpServer server(engine, scfg);
    uint16_t port = 0;
    try {
        port = server.start_async();
    } catch (const std::exception& e) {
        std::printf("[SKIP] Localhost socket bind blocked by sandbox (%s)\n", e.what());
        engine.stop();
        return;
    }

    auto health = raw_http_request(port, "GET", "/health");
    if (health == "__SANDBOX_NET_BLOCKED__") {
        std::printf("[SKIP] Localhost TCP connect blocked by sandbox; run outside sandbox to verify HTTP/SSE\n");
        server.stop();
        engine.stop();
        return;
    }
    ASSERT_TRUE(health.find("200 OK") != std::string::npos && health.find("\"status\":\"ok\"") != std::string::npos,
                "GET /health failed");

    auto models = raw_http_request(port, "GET", "/v1/models");
    ASSERT_TRUE(models.find("carbon-tiny") != std::string::npos, "GET /v1/models missing model");

    // One more token than the pool can hold must not block later requests.
    std::string large = "{\"prompt\":[4";
    for (size_t i = 0; i < engine.kv_token_capacity(); ++i) large += ",4";
    auto rejected = raw_http_request(port, "POST", "/v1/completions", large + "]}");
    ASSERT_TRUE(rejected.find("400 Bad Request") != std::string::npos &&
                rejected.find("KV cache capacity") != std::string::npos, "Oversized prompt was not rejected");

    // Non-streaming /v1/chat/completions
    auto chat_resp = raw_http_request(
        port, "POST", "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello Metal!\"}],\"max_tokens\":6,\"ignore_eos\":true}");
    ASSERT_TRUE(chat_resp.find("\"object\":\"chat.completion\"") != std::string::npos &&
                chat_resp.find("\"completion_tokens\":6") != std::string::npos,
                "POST /v1/chat/completions non-streaming failed");

    // Streaming SSE /v1/chat/completions
    auto sse_resp = raw_http_request(
        port, "POST", "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Stream fast!\"}],\"max_tokens\":5,\"ignore_eos\":true,\"stream\":true}");
    ASSERT_TRUE(sse_resp.find("Content-Type: text/event-stream") != std::string::npos &&
                sse_resp.find("chat.completion.chunk") != std::string::npos &&
                sse_resp.find("data: [DONE]") != std::string::npos,
                "POST /v1/chat/completions SSE streaming failed");

    auto metrics = raw_http_request(port, "GET", "/metrics");
    ASSERT_TRUE(metrics.find("\"peak_rss_mib\":") != std::string::npos, "Missing peak RSS");
    ASSERT_TRUE(metrics.find("\"completed_requests\":2") != std::string::npos, "GET /metrics inaccurate");

    server.stop();
    engine.stop();
    std::printf("[PASS] OpenAI HTTP/1.1 & SSE Streaming Server (/health, /v1/models, /v1/chat/completions, /metrics)\n");
}

}  // namespace

int main() {
    std::printf("=== Running Carbon Inference Engine Test Suite ===\n");
    test_quantization_and_json();
    test_tokenizer();
    test_paged_kv_prefix_cache_and_lru();
    test_gguf_roundtrip_and_continuous_batching();
    test_prompt_lookup_and_scheduling();
    test_stream_pieces();
    test_metal_vs_neon_parity_if_available();
    test_http_and_sse_server();
    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
