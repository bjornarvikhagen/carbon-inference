// Fixed-batch backend benchmark. No HTTP, scheduling, or prefix reuse.
#include "backend.h"
#include "loader.h"
#include <fstream>
#include <random>
#include <numeric>

using namespace carbon;
using IDs = std::vector<int32_t>;

struct Batch {
    uint32_t count, stride;
    IDs ids, pos, slots, pages, indices, output;
    std::vector<SequenceAttnMeta> meta;
    Batch(uint32_t n, uint32_t length) : count(n), stride((length + 15) / 16), pages(n * stride), meta(n) {
        std::iota(pages.begin(), pages.end(), 0);
    }
    void run(ComputeBackend& gpu, uint32_t start, uint32_t len, bool last, bool score = false, uint32_t remaining = 0) {
        if (!len || ids.size() != size_t(count) * len || start + len > stride * 16)
            throw std::runtime_error("Invalid batch or KV page range");
        pos.resize(ids.size());
        slots.resize(ids.size());
        indices.clear();
        for (uint32_t s = 0; s < count; ++s) {
            meta[s] = {int(s * len), int(len), int(start + len), int(s * stride)};
            for (uint32_t t = 0; t < len; ++t) {
                auto i = s * len + t;
                pos[i] = start + t;
                slots[i] = s * stride * 16 + start + t;
                if (score || (last && t + 1 == len)) indices.push_back(i);
            }
        }
        output.resize(indices.size());
        RaggedBatchInput in{
            ids.data(), pos.data(),   slots.data(),           uint32_t(ids.size()), meta.data(),
            count,      pages.data(), uint32_t(pages.size()), indices.data(),       uint32_t(indices.size()),
            !score};
        if (remaining && count == 1) {
            in.stream_id = 1;
            in.more_decode_steps = remaining > 1;
        }
        gpu.forward(in, output.data());
    }
};

static void evaluate(ComputeBackend& gpu, const ModelConfig& cfg, const Tokenizer& tok, const char* path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open evaluation file");
    std::string text((std::istreambuf_iterator<char>(file)), {});
    auto tokens = tok.encode(text, false);
    if (tokens.size() < 2 || tokens.size() > cfg.max_seq_len)
        throw std::runtime_error("Invalid evaluation text length");
    Batch b(1, cfg.max_seq_len);
    std::vector<float> logits(cfg.vocab_size);
    double nll = 0;
    printf("ids");
    for (int id : tokens)
        printf(" %d", id);
    printf("\ntop");
    for (uint32_t i = 0; i + 1 < tokens.size();) {
        uint32_t len = std::min<uint32_t>(64, tokens.size() - 1 - i);
        b.ids.assign(tokens.begin() + i, tokens.begin() + i + len);
        b.run(gpu, i, len, true, true);
        for (uint32_t j = 0; j < len; ++j) {
            gpu.read_logits_row_fp32(j, logits.data());
            auto best = std::max_element(logits.begin(), logits.end());
            printf(" %td", best - logits.begin());
            double z = 0;
            for (float x : logits)
                z += std::exp(double(x) - *best);
            nll += std::log(z) + *best - logits.at(tokens.at(i + j + 1));
        }
        i += len;
    }
    if (!std::isfinite(nll)) throw std::runtime_error("Non-finite logits");
    printf("\nscored=%zu ppl=%.5f\n", tokens.size() - 1, std::exp(nll / (tokens.size() - 1)));
    b.ids = tok.encode(
        tok.apply_chat_template({{"user", "What is the capital of Norway? Answer with the city name only."}}),
        tok.add_bos_token());
    uint32_t p = 0;
    IDs answer;
    for (int i = 0; i < 16 && p + b.ids.size() <= cfg.max_seq_len; ++i) {
        b.run(gpu, p, b.ids.size(), true);
        p += b.ids.size();
        if (tok.is_stop_token(b.output.front())) break;
        answer.push_back(b.output.front());
        b.ids = b.output;
    }
    printf("answer=%s\n", tok.decode(answer).c_str());
}

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "Usage: carbon-eval MODEL {speed|single|context|TEXT_FILE} [auto|q4|fp16] [trials]\n");
        return 1;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string mode = argv[2], dtype = argc > 3 ? argv[3] : "auto";
    int trials = argc > 4 ? std::stoi(argv[4]) : 3;
    if (trials < 1) throw std::runtime_error("Expected positive trial count");
    ModelWeights weights;
    Tokenizer tok;
    LoadOptions opts;
    if (dtype == "q4")
        opts.target_dtype = WeightDType::Q4_G32;
    else if (dtype == "fp16")
        opts.target_dtype = WeightDType::FP16;
    else if (dtype != "auto")
        throw std::runtime_error("Unknown dtype");
    ModelLoader::load(argv[1], weights, tok, opts);
    auto enabled = [](const char* key) {
        const char* value = std::getenv(key);
        return value && !std::strcmp(value, "1");
    };
    auto gpu = create_metal_backend("", enabled("CARBON_KV_Q8"), enabled("CARBON_TUNE_TILES"));
    if (!gpu) throw std::runtime_error("Metal unavailable");
    auto& cfg = weights.config;
    uint32_t capacity = (mode == "speed" || mode == "single") ? 4096 : std::min(32768u, cfg.max_seq_len);
    if (!cfg.vocab_size || !capacity) throw std::runtime_error("Empty vocabulary or context");
    if (mode == "context" && capacity < 576) throw std::runtime_error("Need 576 context tokens");
    gpu->init(weights, (capacity + 15) / 16, 512, 64);
    printf("device=%s vocab=%u dtype=%s weights_MiB=%.2f kv_MiB=%.2f\n", gpu->info().device_name.c_str(),
           cfg.vocab_size, dtype.c_str(), weights.total_weight_bytes() / 1048576.,
           gpu->kv_cache_bytes() / 1048576.);
    auto measure = [&](uint32_t n, uint32_t prompt, uint32_t gen, int trial) {
        if (prompt + gen > cfg.max_seq_len || n * (prompt + gen) > capacity)
            throw std::runtime_error("Context too small");
        Batch b(n, prompt + gen);
        std::mt19937 rng(42);
        IDs data(n * prompt);
        for (auto& t : data)
            t = rng() % std::min(100000u, cfg.vocab_size);
        const double start = now_ms();
        for (uint32_t i = 0; i < prompt;) {
            uint32_t len = std::min(512 / n, prompt - i);
            b.ids.clear();
            for (uint32_t s = 0; s < n; ++s) {
                auto first = data.begin() + s * prompt + i;
                b.ids.insert(b.ids.end(), first, first + len);
            }
            b.run(*gpu, i, len, i + len == prompt);
            i += len;
        }
        const double mid = now_ms();
        for (uint32_t j = 0; j < gen; j++) {
            b.ids = b.output;
            b.run(*gpu, prompt + j, 1, true, false, gen - j);
        }
        const double end = now_ms();
        auto mem = get_process_memory();
        if (trial)
            printf("trial=%d C=%u pp=%u tg=%u prefill_tps=%.3f decode_tps=%.3f ttft_ms=%.2f rss_MiB=%.1f "
                   "peak_rss_MiB=%.1f\n",
                   trial, n, prompt, gen, 1000. * n * prompt / (mid - start), 1000. * n * gen / (end - mid),
                   mid - start, mem.rss_bytes / 1048576., mem.peak_rss_bytes / 1048576.);
    };
    if (mode == "speed" || mode == "single" || mode == "context") {
        measure(1, 16, 4, 0);
        if (mode == "context") {
            measure(1, 512, 4, 0);
            for (uint32_t depth : {512u, 2048u, 8192u, 32704u})
                if (depth + 64 <= capacity)
                    for (int i = 1; i <= trials; i++)
                        measure(1, depth, 64, i);
        } else {
            for (uint32_t n : {1u, 8u, 32u}) {
                if (mode == "single" && n > 1) break;
                measure(n, n == 1 ? 512 : 64, 4, 0);
                for (int i = 1; i <= trials; ++i)
                    measure(n, n == 1 ? 512 : 64, n == 1 ? 128 : 64, i);
            }
        }
    } else {
        if (cfg.max_seq_len > capacity) cfg.max_seq_len = capacity;
        evaluate(*gpu, cfg, tok, argv[2]);
    }
    auto mem = get_process_memory();
    printf("rss_MiB=%.1f peak_rss_MiB=%.1f\n", mem.rss_bytes / 1048576., mem.peak_rss_bytes / 1048576.);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
