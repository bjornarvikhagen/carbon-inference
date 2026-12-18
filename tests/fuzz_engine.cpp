// Bounded, reproducible differential checks. Run with make fuzz.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

#include "engine.h"

namespace {
using namespace carbon;
using IDs = std::vector<int32_t>;

void require(bool ok, const char* message, int trial) {
    if (!ok) throw std::runtime_error(std::string(message) + " at trial " + std::to_string(trial));
}

// Predictions depend on absolute position so speculative and ordinary runs
// have the same reference output, regardless of page layout or chunking.
class Script final : public ComputeBackend {
public:
    IDs predictions;
    std::vector<float> scores;
    BackendInfo info() const override { return {}; }
    void init(const ModelWeights&, uint32_t, uint32_t, uint32_t) override {}
    size_t kv_cache_bytes() const override { return 0; }
    void forward(const RaggedBatchInput& b, int32_t* out) override {
        if (out) for (uint32_t i = 0; i < b.num_logit_tokens; ++i)
            out[i] = predictions.at(b.positions[b.logit_token_indices[i]]);
    }
    void read_logits_row_fp32(uint32_t, float* out) const override {
        std::copy(scores.begin(), scores.end(), out);
    }
};

struct Fixture {
    Script* script;
    std::unique_ptr<InferenceEngine> engine;

    Fixture(uint32_t pages, uint32_t batch, uint32_t drafts) {
        ModelWeights w;
        w.config.vocab_size = 2048;
        Tokenizer tok;
        tok.init_synthetic(w.config.vocab_size);
        EngineConfig cfg;
        cfg.max_concurrent_seqs = 1;
        cfg.num_kv_blocks = pages;
        cfg.max_batch_tokens = batch;
        cfg.draft_tokens = drafts;
        auto backend = std::make_unique<Script>();
        script = backend.get();
        engine = std::make_unique<InferenceEngine>(std::move(w), std::move(tok), std::move(backend), cfg);
    }

    std::string run(IDs prompt, const SamplingParams& sp, IDs& result, int trial) {
        int finishes = 0;
        std::string text;
        engine->submit_request(std::move(prompt), sp, [&](const StreamChunk& ch) {
            if (ch.token_id >= 0) result.push_back(ch.token_id);
            text += ch.text_delta;
            finishes += ch.finished;
            return true;
        });
        for (int step = 0; step < 256 && !finishes; ++step) engine->step_once();
        require(finishes == 1, "request failed to finish", trial);
        engine->step_once();
        require(!engine->metrics().kv_used_blocks, "pinned pages after completion", trial);
        return text;
    }
};

// Track page contents independently of the cache's cumulative hash table.
// Held requests share prefixes and pin their pages until released out of order.
void verify_cache() {
    constexpr int pages = 12;
    std::mt19937 rng(334462);
    PagedKVCacheManager cache(pages);
    std::vector<IDs> contents(pages), held;
    int refs[pages]{};
    int hits = 0, evicted = 0;
    for (int i = 0; i < 20000; ++i) {
        if (!held.empty() && (held.size() >= 5 || rng()%3 == 0)) {
            size_t k = rng()%held.size();
            cache.release_blocks(held[k]);
            for (auto id : held[k]) --refs[id];
            held.erase(held.begin() + k);
        } else {
            const int blocks = 1 + rng()%6;
            IDs prompt;
            for (int b = 0; b < blocks; ++b)
                prompt.insert(prompt.end(), KV_BLOCK_SIZE, int(10*b + rng()%3));
            prompt.push_back(42); // Leave one uncached token for the LM head.
            IDs expected;
            for (int b = 1; b <= blocks; ++b) {
                IDs prefix(prompt.begin(), prompt.begin() + b*KV_BLOCK_SIZE);
                auto it = std::find(contents.begin(), contents.end(), prefix);
                if (it == contents.end()) break;
                expected.push_back(int(it - contents.begin()));
            }
            auto match = cache.match_and_pin_prefix(prompt);
            require(match.matched_blocks == expected, "incorrect prefix page", i);
            for (auto id : expected) ++refs[id];
            hits += int(expected.size());
            uint64_t parent = match.block_hashes.empty() ? 0 : match.block_hashes.back();
            const size_t missing = blocks - expected.size();
            const size_t free = std::count(refs, refs + pages, 0);
            bool allocated = cache.allocate_blocks(missing, match.matched_blocks);
            require(allocated == (missing <= free), "allocation count mismatch", i);
            if (allocated) {
                for (size_t b = expected.size(); b < size_t(blocks); ++b) {
                    int id = match.matched_blocks[b];
                    require(id >= 0 && id < pages && !refs[id], "reused pinned page", i);
                    ++refs[id];
                    evicted += !contents[id].empty();
                    contents[id].assign(prompt.begin(), prompt.begin() + (b+1)*KV_BLOCK_SIZE);
                    parent = cache.register_full_block(id, parent, prompt.data() + b*KV_BLOCK_SIZE);
                }
            }
            held.push_back(std::move(match.matched_blocks));
        }
        auto free = std::count(refs, refs + pages, 0);
        require(cache.available_blocks() == free && cache.active_pinned_blocks() == pages-free,
                "page reference count mismatch", i);
    }
    for (const auto& ids : held) cache.release_blocks(ids);
    require(cache.available_blocks() == pages && evicted && hits, "cache coverage or leak", 0);
    std::printf("cache: 20000 operations, %d page hits, %d evictions\n", hits, evicted);
}

void verify_generation(std::mt19937& rng) {
    uint64_t accepted = 0, proposed = 0;
    for (unsigned d = 0; d <= 7; ++d) {
        Fixture f(16, 1 + rng()%48, d);
        for (int i = 0; i < 500; ++i) {
            int trial = 500*d + i;
            std::string source;
            for (int j = 0; j < 80; ++j) source += "abcde"[rng()%5];
            std::string answer = source.substr(0, 60);
            if (i%2) answer[12 + rng()%40] = 'z';
            std::string prompt = source + std::string(rng()%32, 'x');
            auto bytes = [](const std::string& s) {
                IDs ids;
                for (unsigned char c : s) ids.push_back(c + 4);
                return ids;
            };
            auto expected = bytes(answer);
            f.script->predictions.assign(prompt.size()-1, 0);
            f.script->predictions.insert(f.script->predictions.end(), expected.begin(), expected.end());
            f.script->predictions.insert(f.script->predictions.end(), 8, 2); // EOS
            SamplingParams sp;
            sp.max_tokens = 1 + rng()%70;
            if (i%3) sp.stop_strings = {answer.substr(rng()%55, 1 + rng()%5), "abca", "bcab"};
            size_t end = std::min<size_t>(sp.max_tokens, answer.size());
            size_t visible = end;
            for (size_t j = 1; j <= end; ++j) {
                for (auto& stop : sp.stop_strings) {
                    if (std::string_view(answer).substr(0,j).ends_with(stop)) {
                        end = j;
                        visible = std::min(visible, j-stop.size());
                    }
                }
            }
            expected.resize(end);
            IDs output;
            auto text = f.run(bytes(prompt), sp, output, trial);
            require(output == expected, "incorrect verified token IDs", trial);
            require(text == answer.substr(0, visible), "stop string or text mismatch", trial);
        }
        auto stats = f.engine->metrics();
        accepted += stats.draft_accepted;
        proposed += stats.draft_proposed;
    }
    require(accepted && proposed > accepted, "missing acceptance or rejection coverage", 0);
    std::printf("generation: 4000 cases, %llu/%llu drafts accepted\n",
                (unsigned long long)accepted, (unsigned long long)proposed);
}

void verify_sampling(std::mt19937& rng) {
    Fixture f(4, 8, 0);
    auto& logits = f.script->scores;
    logits.resize(2048);
    int mismatches = 0;
    for (int trial = 0; trial < 500; ++trial) {
        SamplingParams sp;
        sp.max_tokens = 1;
        sp.ignore_eos = true;
        sp.seed = trial+1;
        sp.temperature = 0.5f + (rng()%100)*0.01f;
        sp.top_k = trial%2 ? 1 + rng()%256 : 0;
        sp.top_p = 0.70f + (rng()%30)*0.01f;
        sp.min_p = (rng()%4)*0.03f;
        for (auto& x : logits) x = trial == 0 ? 0 : float(int(rng()%200)-100)/100;
        IDs order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a,int b){return logits[a]>logits[b];});
        if (sp.top_k) order.resize(sp.top_k);
        // Sum in double so the reference CDF is insensitive to accumulation
        // order on nearly flat distributions with thousands of candidates.
        std::vector<double> masses;
        double total = 0;
        for (auto id : order) {
            float mass = std::exp((logits[id]-logits[order.front()])*(1.0f/sp.temperature));
            masses.push_back(mass);
            total += mass;
        }
        double kept = 0;
        for (double p : masses) {
            if (p < sp.min_p) break;
            kept += p;
            if (kept >= total*sp.top_p) break;
        }
        // The first SplitMix64 draw for this seed.
        uint64_t x = sp.seed + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        const double draw = float((x ^ (x >> 31)) >> 40) / 16777216.f * kept;
        std::partial_sum(masses.begin(), masses.end(), masses.begin());
        auto expected = order[std::lower_bound(masses.begin(), masses.end(), draw)-masses.begin()];
        IDs output;
        f.run({5}, sp, output, trial);
        if (output != IDs{expected}) {
            if (!mismatches) std::fprintf(stderr, "first mismatch at trial %d, expected %d\n", trial, expected);
            ++mismatches;
        }
    }
    std::printf("sampling: %d/500 mismatches\n", mismatches);
    if (mismatches) throw std::runtime_error("sampling differs from full-vocabulary reference");
}
} // namespace

int main() try {
    std::mt19937 rng(70219);
    verify_cache();
    verify_generation(rng);
    Fixture constrained(1, 64, 0);
    constrained.script->predictions.assign(32, 12);
    SamplingParams sp;
    sp.max_tokens = 1;
    IDs result;
    constrained.run(IDs(17, 12), sp, result, 0);
    require(result.empty(), "oversized prompt produced output", 0);
    constrained.run(IDs(16, 12), sp, result, 1);
    require(result == IDs{12}, "exact-capacity prompt failed after oversized request", 1);
    verify_sampling(rng);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
