#include <charconv>
#include <csignal>
#include <iostream>

#include "engine.h"
#include "loader.h"
#include "server.h"

namespace {
carbon::HttpServer* g_server = nullptr;
void handle_sigint(int) {
    if (g_server) g_server->stop();
}
}  // namespace

static void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Carbon Inference Engine — High-Throughput Apple Silicon Metal LLM Server\n\n"
        "Usage:\n"
        "  %s --model <path.gguf | hf_safetensors_dir> [options]\n"
        "  %s --synthetic <tiny|0.5b|1.5b|3b|8b> [options]\n\n"
        "Options:\n"
        "  --host <ip>              Bind address (default: 0.0.0.0)\n"
        "  --port <port>            HTTP port (default: 8080)\n"
        "  --dtype <auto|q4|fp16>   Weight precision (default auto, synthetic q4)\n"
        "  --backend <auto|metal|neon> Compute backend (default: auto -> Metal GPU)\n"
        "  --kv-mb <mb>             Paged KV cache memory pool in MB (default: 2048)\n"
        "  --max-batch-tokens <n>   Max ragged tokens per forward step (default: 512)\n"
        "  --max-seqs <n>           Max concurrent active sequences (default: 64)\n"
        "  --draft-tokens <0..7>    Verify greedy prompt continuations (default off)\n"
        "  --mixed-prefill <n>      Cap prefill tokens per step during decode (0 = unlimited)\n"
        "  --kv-q8                  Store Metal KV pages in signed 8-bit groups\n"
        "  --tune-tiles             Benchmark Metal short-batch tile splits on first use\n"
        "  --prefix-file <text>     Warm a fixed raw completion prefix on Metal\n"
        "  --prefix-snapshot <file> Restore or create a private KV file for that prefix\n"
        "  --no-prefix-cache        Disable cumulative block prefix caching\n"
        "  --export-gguf <out.gguf> Save loaded/synthetic model to GGUF v3 and exit\n"
        "  --threads <n>            CPU worker threads for loader/NEON (default: 8)\n",
        prog, prog);
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string synthetic_preset;
    std::string export_gguf_path;
    std::string backend_choice = "auto";
    carbon::WeightDType dtype = carbon::WeightDType::AUTO;
    carbon::ServerConfig scfg;
    carbon::EngineConfig ecfg;
    int num_threads = 8;
    bool kv_q8 = false, tune_tiles = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        auto number = [&] {
            std::string input = next();
            uint32_t value = 0;
            auto end = input.data() + input.size();
            auto result = std::from_chars(input.data(), end, value);
            if (result.ec != std::errc{} || result.ptr != end) {
                std::fprintf(stderr, "Invalid unsigned integer for %s\n", arg.c_str());
                std::exit(1);
            }
            return value;
        };
        if (arg == "--model" || arg == "-m") model_path = next();
        else if (arg == "--synthetic") synthetic_preset = next();
        else if (arg == "--export-gguf") export_gguf_path = next();
        else if (arg == "--host") scfg.host = next();
        else if (arg == "--port" || arg == "-p") scfg.port = static_cast<uint16_t>(std::stoi(next()));
        else if (arg == "--dtype") {
            std::string d = next();
            if (d == "auto") dtype = carbon::WeightDType::AUTO;
            else if (d == "fp16" || d == "f16") dtype = carbon::WeightDType::FP16;
            else if (d == "q4") dtype = carbon::WeightDType::Q4_G32;
            else { std::fprintf(stderr, "Invalid dtype, use auto, q4 or fp16\n"); return 1; }
        } else if (arg == "--backend") backend_choice = next();
        else if (arg == "--kv-mb") ecfg.kv_cache_budget_mb = static_cast<size_t>(std::stoull(next()));
        else if (arg == "--max-batch-tokens") ecfg.max_batch_tokens = number();
        else if (arg == "--max-seqs") ecfg.max_concurrent_seqs = number();
        else if (arg == "--draft-tokens") ecfg.draft_tokens = number();
        else if (arg == "--mixed-prefill") ecfg.mixed_prefill = number();
        else if (arg == "--kv-q8") kv_q8 = true;
        else if (arg == "--tune-tiles") tune_tiles = true;
        else if (arg == "--prefix-file") ecfg.prefix_file = next();
        else if (arg == "--prefix-snapshot") ecfg.prefix_snapshot = next();
        else if (arg == "--no-prefix-cache") ecfg.enable_prefix_cache = false;
        else if (arg == "--threads") num_threads = std::stoi(next());
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() && synthetic_preset.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        carbon::ModelWeights weights;
        carbon::Tokenizer tokenizer;

        if (!synthetic_preset.empty()) {
            const double t0 = carbon::now_ms();
            if (dtype == carbon::WeightDType::AUTO) dtype = carbon::WeightDType::Q4_G32;
            carbon::ModelLoader::build_synthetic_model(synthetic_preset, weights, tokenizer, dtype);
            std::fprintf(stderr,
                         "[Carbon] Built synthetic '%s' model (%u layers, hidden=%u, inter=%u, %.1f MB %s) in %.1f ms\n",
                         synthetic_preset.c_str(), weights.config.num_layers, weights.config.hidden_dim,
                         weights.config.intermediate_dim,
                         static_cast<double>(weights.total_weight_bytes()) / (1024.0 * 1024.0),
                         carbon::weight_dtype_name(dtype),
                         carbon::now_ms() - t0);
        } else {
            carbon::LoadOptions lopts;
            lopts.target_dtype = dtype;
            lopts.num_threads = num_threads;
            carbon::ModelLoader::load(model_path, weights, tokenizer, lopts);
        }

        if (!export_gguf_path.empty()) {
            carbon::ModelLoader::save_gguf(export_gguf_path, weights, tokenizer);
            std::fprintf(stderr, "[Carbon] Exported GGUF v3 model to %s\n", export_gguf_path.c_str());
            return 0;
        }

        std::unique_ptr<carbon::ComputeBackend> backend;
        if (backend_choice == "auto" || backend_choice == "metal") {
            backend = carbon::create_metal_backend("", kv_q8, tune_tiles);
            if (!backend && backend_choice == "metal") {
                throw std::runtime_error("Metal GPU device unavailable in current environment");
            }
        }
        if (!backend && (kv_q8 || tune_tiles)) throw std::runtime_error("KV Q8 and tile tuning require Metal");
        if (!backend) {
            std::fprintf(stderr, "[Carbon] Falling back to multi-threaded ARM NEON backend (%d threads)\n",
                         num_threads);
            backend = carbon::create_neon_backend(num_threads);
        }

        const auto binfo = backend->info();
        carbon::InferenceEngine engine(std::move(weights), std::move(tokenizer), std::move(backend), ecfg);
        auto m = engine.metrics();

        std::fprintf(stderr,
                     "========================================================================\n"
                     " Carbon Inference Serving Engine Ready\n"
                     "------------------------------------------------------------------------\n"
                     "  Model        : %s (%s)\n"
                     "  Backend      : %s (%s)\n"
                     "  Precision    : %s\n"
                     "  Paged KV Pool: %u blocks (%u tokens capacity, block_size=%d)\n"
                     "  Prefix Cache : %s\n"
                     "  Max Batch    : %u tokens/step, %u concurrent sequences\n"
                     "  HTTP / SSE   : http://%s:%u/v1/chat/completions\n"
                     "========================================================================\n",
                     engine.model_config().model_name.c_str(),
                     engine.model_config().arch.c_str(),
                     binfo.name.c_str(),
                     binfo.device_name.c_str(),
                     carbon::weight_dtype_name(dtype),
                     m.kv_total_blocks,
                     m.kv_total_blocks * carbon::KV_BLOCK_SIZE,
                     carbon::KV_BLOCK_SIZE,
                     ecfg.enable_prefix_cache ? "ENABLED (LRU cumulative block hash)" : "DISABLED",
                     ecfg.max_batch_tokens,
                     ecfg.max_concurrent_seqs,
                     scfg.host.c_str(),
                     scfg.port);

        carbon::HttpServer server(engine, scfg);
        g_server = &server;
        std::signal(SIGINT, handle_sigint);
        std::signal(SIGTERM, handle_sigint);
        server.serve_forever();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Carbon Fatal Error] %s\n", e.what());
        return 1;
    }
    return 0;
}
