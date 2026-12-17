#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"

namespace carbon {

struct ServerConfig {
    std::string host = "0.0.0.0";
    uint16_t port = 8080;
    int http_workers = 32;  // Concurrent connection workers feeding continuous batcher
};

// High-throughput OpenAI-compatible HTTP/1.1 + SSE Server
// Endpoints:
//   POST /v1/chat/completions  (stream: true/false)
//   POST /v1/completions       (stream: true/false)
//   GET  /v1/models
//   GET  /metrics
//   GET  /health
class HttpServer {
public:
    HttpServer(InferenceEngine& engine, const ServerConfig& cfg = {});
    ~HttpServer();

    // Start listening in background threads (returns actual bound port, useful when cfg.port == 0)
    uint16_t start_async();

    // Blocking serve loop (calls start_async and waits until stop() or signal)
    void serve_forever();

    void stop();
    uint16_t bound_port() const { return bound_port_; }

private:
    InferenceEngine& engine_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};

    std::thread accept_thread_;
    std::vector<std::thread> worker_threads_;

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    std::deque<int> conn_queue_;
    std::condition_variable stop_cv_;

    void accept_loop();
    void worker_loop();
    void handle_client(int client_fd);
};

}  // namespace carbon
