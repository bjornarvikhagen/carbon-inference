#include <iostream>
#include <unistd.h>

#include "engine.h"
#include "loader.h"

int main(int argc, char** argv) try {
    bool draft = false, kv_q8 = false;
    while (argc > 1) {
        const std::string option(argv[1]);
        if (option == "--draft") draft = true;
        else if (option == "--kv-q8") kv_q8 = true;
        else break;
        ++argv;
        --argc;
    }
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: carbon-chat [--draft] [--kv-q8] MODEL [PROMPT]\n";
        return 1;
    }
    carbon::ModelWeights weights;
    carbon::Tokenizer tokenizer;
    carbon::ModelLoader::load(argv[1], weights, tokenizer, {});
    auto backend = carbon::create_metal_backend("", kv_q8);
    if (!backend) throw std::runtime_error("Metal unavailable");
    carbon::EngineConfig config;
    config.max_concurrent_seqs = 1;
    config.draft_tokens = draft ? 7 : 0;
    config.kv_cache_budget_mb = 1024;
    carbon::InferenceEngine engine(std::move(weights), std::move(tokenizer), std::move(backend), config);
    const auto& tok = engine.tokenizer();
    const auto limit = std::min(engine.model_config().max_seq_len,
                                engine.metrics().kv_total_blocks * carbon::KV_BLOCK_SIZE);
    std::vector<carbon::ChatMessage> history;
    const bool interactive = argc == 2 && isatty(STDIN_FILENO);
    if (interactive) std::cerr << "Enter a message, /reset for a new chat, or /quit to exit.\n";
    for (;;) {
        std::string prompt;
        if (argc == 3) {
            prompt = argv[2];
        } else {
            if (interactive) std::cerr << "\nYou > ";
            if (!std::getline(std::cin, prompt) || prompt == "/quit") break;
            if (prompt.empty()) continue;
            if (prompt == "/reset") {
                history.clear();
                continue;
            }
        }
        history.push_back({"user", prompt});
        auto ids = tok.encode(tok.apply_chat_template(history), tok.add_bos_token());
        if (ids.size() + 8 > limit) {
            history.pop_back();
            std::cerr << "Context full. Use /reset or shorten your prompt.\n";
            if (argc == 3) return 1;
            continue;
        }
        carbon::SamplingParams sampling;
        sampling.max_tokens = std::min<uint32_t>(1024, limit - ids.size());
        if (interactive) std::cerr << "Carbon > ";
        auto answer = engine.generate_from_tokens(std::move(ids), sampling, [](const carbon::StreamChunk& chunk) {
            for (unsigned char c : chunk.text_delta)
                if ((c >= 32 && c != 127) || c == '\n' || c == '\t') std::cout.put(c);
            std::cout.flush();
            return true;
        });
        std::cout << '\n' << std::flush;
        history.push_back({"assistant", std::move(answer.text)});
        if (answer.finish_reason == "length") std::cerr << "[generation limit reached]\n";
        if (argc == 3) break;
    }
    engine.stop();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
