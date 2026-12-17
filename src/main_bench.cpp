#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "engine.h"
#include "loader.h"
#include "server.h"

namespace {

// Minimal fast HTTP POST client for end-to-end localhost HTTP/SSE throughput benchmarking
bool http_post_sse_count_events(uint16_t port, const std::string& json_payload, uint32_t& out_chunks) {
    out_chunks = 0;
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return false;
    }

    std::string req = "POST /v1/completions HTTP/1.1\r\n"
                      "Host: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\n"
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(json_payload.size()) + "\r\n\r\n" + json_payload;

    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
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

    size_t pos = 0;
    while ((pos = resp.find("data: {", pos)) != std::string::npos) {
        ++out_chunks;
        pos += 7;
    }
    // Final usage chunk is also a `data: {` event, so subtract 1 for token count if >=1
    if (out_chunks > 0) --out_chunks;
    return resp.find("data: [DONE]") != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string preset = "0.5b";
    std::string backend_choice = "auto";
    carbon::WeightDType dtype = carbon::WeightDType::Q4_G32;
    uint32_t prompt_len = 128;
    uint32_t gen_len = 128;
    bool bench_http = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(1);
            return argv[++i];
        };
        if (arg == "--model") {
            model_path = next();
            preset.clear();
        } else if (arg == "--preset") preset = next();
        else if (arg == "--backend") backend_choice = next();
        else if (arg == "--dtype") {
            std::string d = next();
            dtype = (d == "fp16" || d == "f16") ? carbon::WeightDType::FP16 : carbon::WeightDType::Q4_G32;
        } else if (arg == "--prompt-len") prompt_len = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--gen-len") gen_len = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--no-http") bench_http = false;
    }

    carbon::ModelWeights weights;
    carbon::Tokenizer tokenizer;
    if (!model_path.empty()) {
        carbon::LoadOptions opts;
        opts.target_dtype = dtype;
        carbon::ModelLoader::load(model_path, weights, tokenizer, opts);
    } else {
        carbon::ModelLoader::build_synthetic_model(preset, weights, tokenizer, dtype);
    }

    std::unique_ptr<carbon::ComputeBackend> backend;
    if (backend_choice == "auto" || backend_choice == "metal") {
        backend = carbon::create_metal_backend();
        if (!backend && backend_choice == "metal") {
            std::fprintf(stderr, "Metal GPU device unavailable in current environment\n");
            return 1;
        }
    }
    if (!backend) {
        backend = carbon::create_neon_backend(8);
    }

    const auto binfo = backend->info();
    const size_t weight_bytes = weights.total_weight_bytes();

    carbon::EngineConfig ecfg;
    ecfg.max_batch_tokens = 1024;
    ecfg.max_concurrent_seqs = 64;
    ecfg.kv_cache_budget_mb = 1024;
    ecfg.enable_prefix_cache = true;

    carbon::InferenceEngine engine(std::move(weights), std::move(tokenizer), std::move(backend), ecfg);
    engine.start();

    std::printf("================================================================================\n");
    std::printf(" Carbon Inference Engine Benchmark\n");
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf(" Model          : %s (%u layers, hidden=%u, inter=%u, heads=%u/%u, vocab=%u)\n",
                engine.model_config().model_name.c_str(),
                engine.model_config().num_layers,
                engine.model_config().hidden_dim,
                engine.model_config().intermediate_dim,
                engine.model_config().num_q_heads,
                engine.model_config().num_kv_heads,
                engine.model_config().vocab_size);
    std::printf(" Weight Size    : %.2f MB (%s)\n",
                static_cast<double>(weight_bytes) / (1024.0 * 1024.0),
                dtype == carbon::WeightDType::Q4_G32 ? "Q4_G32" : "FP16");
    std::printf(" Compute Device : %s (%s)\n", binfo.device_name.c_str(), binfo.name.c_str());
    std::printf("================================================================================\n\n");

    // Warmup pass
    {
        carbon::SamplingParams sp;
        sp.max_tokens = 8;
        sp.ignore_eos = true;
        engine.generate_from_tokens(std::vector<int32_t>(16, 10), sp);
    }

    // 1. Prompt Prefill Throughput Benchmark (simdgroup_matrix Hardware MMA)
    {
        const uint32_t prefill_tokens = 512;
        std::vector<int32_t> p_ids(prefill_tokens);
        for (uint32_t i = 0; i < prefill_tokens; ++i) p_ids[i] = static_cast<int32_t>(20 + (i % 500));

        carbon::SamplingParams sp;
        sp.max_tokens = 1;
        sp.ignore_eos = true;

        // Use uncached unique prefix by varying leading token
        const int runs = 5;
        double total_ms = 0.0;
        for (int r = 0; r < runs; ++r) {
            p_ids[0] = 100 + r;
            const double t0 = carbon::now_ms();
            engine.generate_from_tokens(p_ids, sp);
            total_ms += (carbon::now_ms() - t0);
        }
        const double avg_ms = total_ms / runs;
        const double prefill_tok_s = static_cast<double>(prefill_tokens) * 1000.0 / avg_ms;
        std::printf("[1] Prompt Prefill (%u tokens)      : %8.1f tok/s  (TTFT: %.2f ms)\n",
                    prefill_tokens, prefill_tok_s, avg_ms);
    }

    // 2. Prefix Cache Speedup Benchmark (Shared 512-token system prompt + 8-token query)
    {
        std::vector<int32_t> shared_prompt(520);
        for (size_t i = 0; i < shared_prompt.size(); ++i) shared_prompt[i] = static_cast<int32_t>(50 + (i % 300));
        carbon::SamplingParams sp;
        sp.max_tokens = 1;
        sp.ignore_eos = true;

        // Cold run populates 32 KV prefix blocks (512 tokens)
        auto cold = engine.generate_from_tokens(shared_prompt, sp);

        // Warm run hits 512 cached tokens, computing only 8 new tokens!
        shared_prompt.back() = 299;
        const double t0 = carbon::now_ms();
        auto warm = engine.generate_from_tokens(shared_prompt, sp);
        const double warm_ms = carbon::now_ms() - t0;

        std::printf("[2] Prefix Cache Hit (512/520 cached): TTFT %.2f ms -> %.2f ms (%.1fx faster, %u tokens reused)\n\n",
                    cold.total_ms, warm_ms, cold.total_ms / std::max(0.05, warm_ms), warm.cached_prefix_tokens);
    }

    // 3. Single-Stream & Continuous Batching Concurrency Scaling (Concurrency = 1, 2, 4, 8, 16, 32)
    std::printf("[3] Continuous Batching Decode Throughput Scaling (prompt=%u, gen=%u tokens/req):\n",
                prompt_len, gen_len);
    std::printf("    %-11s | %-16s | %-16s | %-15s | %-16s\n",
                "Concurrency", "Pure Decode t/s", "End-to-End t/s", "Per-Stream t/s", "Decode BW Equiv.");
    std::printf("    ------------+------------------+------------------+-----------------+-----------------\n");

    const std::vector<int> concurrencies = {1, 2, 4, 8, 16, 32};
    for (int conc : concurrencies) {
        std::vector<std::future<carbon::GenerationResult>> futs;
        futs.reserve(static_cast<size_t>(conc));

        const double t0 = carbon::now_ms();
        for (int c = 0; c < conc; ++c) {
            std::vector<int32_t> p(prompt_len);
            p[0] = 300 + conc * 50 + c;
            for (uint32_t i = 1; i < prompt_len; ++i) p[i] = static_cast<int32_t>(10 + ((i + c) % 400));

            carbon::SamplingParams sp;
            sp.max_tokens = gen_len;
            sp.temperature = 0.0f;
            sp.ignore_eos = true;

            futs.push_back(std::async(std::launch::async, [&engine, p = std::move(p), sp]() mutable {
                return engine.generate_from_tokens(std::move(p), sp);
            }));
        }

        uint64_t total_gen = 0;
        double max_ttft_ms = 0.0;
        for (auto& f : futs) {
            auto r = f.get();
            total_gen += r.completion_tokens;
            max_ttft_ms = std::max(max_ttft_ms, r.ttft_ms);
        }
        const double elapsed_ms = carbon::now_ms() - t0;
        // Pure decode phase excludes initial prefill TTFT (and 1st prefill token per stream)
        const double decode_ms = std::max(1.0, elapsed_ms - max_ttft_ms);
        const uint64_t decode_only_tokens = (total_gen > static_cast<uint64_t>(conc))
                                                ? (total_gen - static_cast<uint64_t>(conc))
                                                : total_gen;
        const double pure_decode_tok_s = static_cast<double>(decode_only_tokens) * 1000.0 / decode_ms;
        const double e2e_tok_s = static_cast<double>(total_gen) * 1000.0 / elapsed_ms;
        const double per_stream_decode_s = pure_decode_tok_s / static_cast<double>(conc);
        const double decode_bw_gbs = (pure_decode_tok_s * static_cast<double>(weight_bytes)) / 1e9;

        std::printf("    C = %-7d | %12.1f t/s | %12.1f t/s | %11.1f t/s | %10.1f GB/s\n",
                    conc, pure_decode_tok_s, e2e_tok_s, per_stream_decode_s, decode_bw_gbs);
    }

    // 4. End-to-End OpenAI HTTP/1.1 + SSE Streaming Server Load Test
    if (bench_http) {
        try {
            carbon::ServerConfig scfg;
            scfg.host = "127.0.0.1";
            scfg.port = 0;  // Ephemeral port
            scfg.http_workers = 24;
            carbon::HttpServer server(engine, scfg);
            const uint16_t port = server.start_async();

            const int http_conc = 8;
            const uint32_t http_gen = 64;
            std::vector<std::future<uint32_t>> hfuts;
            const double ht0 = carbon::now_ms();

            for (int c = 0; c < http_conc; ++c) {
                std::string payload =
                    "{\"prompt\":[15," + std::to_string(400 + c) +
                    ",22,33,44,55,66,77],\"max_tokens\":" + std::to_string(http_gen) +
                    ",\"temperature\":0.0,\"ignore_eos\":true,\"stream\":true}";
                hfuts.push_back(std::async(std::launch::async, [port, payload]() -> uint32_t {
                    uint32_t cnt = 0;
                    http_post_sse_count_events(port, payload, cnt);
                    return cnt;
                }));
            }

            uint64_t streamed_tokens = 0;
            for (auto& f : hfuts) streamed_tokens += f.get();
            const double helapsed = carbon::now_ms() - ht0;
            server.stop();

            std::printf("\n[4] End-to-End HTTP/1.1 SSE Streaming (%d concurrent TCP clients): %.1f tok/s (%llu SSE chunks in %.1f ms)\n",
                        http_conc,
                        static_cast<double>(streamed_tokens) * 1000.0 / helapsed,
                        static_cast<unsigned long long>(streamed_tokens),
                        helapsed);
        } catch (const std::exception& e) {
            std::printf("\n[4] End-to-End HTTP/1.1 SSE Test skipped (%s)\n", e.what());
        }
    }

    engine.stop();
    return 0;
}
