#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <csignal>
#include <ctime>
#include <sstream>

#include "server.h"

namespace carbon {

namespace {

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    bool keep_alive = true;
};

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool read_http_request(int fd, HttpRequest& out) {
    out = HttpRequest{};
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 16 * 1024 * 1024) return false; // 16 MB safety cap
    }

    std::string_view hdr_block(buf.data(), header_end);
    size_t line_end = hdr_block.find("\r\n");
    if (line_end == std::string_view::npos) return false;

    std::string_view req_line = hdr_block.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return false;

    out.method = std::string(req_line.substr(0, sp1));
    std::string_view raw_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qmark = raw_target.find('?');
    out.path = std::string(qmark == std::string_view::npos ? raw_target : raw_target.substr(0, qmark));

    size_t pos = line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next_rn = hdr_block.find("\r\n", pos);
        std::string_view line = (next_rn == std::string_view::npos)
                                    ? hdr_block.substr(pos)
                                    : hdr_block.substr(pos, next_rn - pos);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            size_t vs = colon + 1;
            while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
            out.headers[std::move(k)] = std::string(line.substr(vs));
        }
        if (next_rn == std::string_view::npos) break;
        pos = next_rn + 2;
    }

    if (auto it = out.headers.find("connection"); it != out.headers.end()) {
        if (to_lower_ascii(it->second).find("close") != std::string::npos) {
            out.keep_alive = false;
        }
    }

    size_t content_len = 0;
    if (auto it = out.headers.find("content-length"); it != out.headers.end()) {
        content_len = static_cast<size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
    }

    size_t body_start = header_end + 4;
    out.body = buf.substr(body_start);
    while (out.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - out.body.size()), 0);
        if (n <= 0) return false;
        out.body.append(tmp, static_cast<size_t>(n));
    }
    if (out.body.size() > content_len) {
        out.body.resize(content_len);
    }
    return true;
}

void send_json_response(int fd, int status_code, std::string_view status_text, std::string_view json_body, bool keep_alive) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n";
    std::string pkt = hdr.str();
    pkt.append(json_body);
    send_str(fd, pkt);
}

SamplingParams parse_sampling_params(const JsonValue& j) {
    SamplingParams sp;
    if (j.has("temperature")) sp.temperature = static_cast<float>(j["temperature"].as_double(0.0));
    if (j.has("top_p")) sp.top_p = static_cast<float>(j["top_p"].as_double(1.0));
    if (j.has("top_k")) sp.top_k = static_cast<int32_t>(j["top_k"].as_int(0));
    if (j.has("min_p")) sp.min_p = static_cast<float>(j["min_p"].as_double(0.0));
    if (j.has("repetition_penalty")) sp.repetition_penalty = static_cast<float>(j["repetition_penalty"].as_double(1.0));
    if (j.has("max_tokens")) sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, j["max_tokens"].as_int(256)));
    if (j.has("max_completion_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, j["max_completion_tokens"].as_int(256)));
    }
    if (j.has("seed")) sp.seed = static_cast<uint64_t>(j["seed"].as_int(0));
    if (j.has("ignore_eos")) sp.ignore_eos = j["ignore_eos"].as_bool(false);
    if (j.has("stop")) {
        const auto& s = j["stop"];
        if (s.is_string() && !s.as_string().empty()) {
            sp.stop_strings.push_back(s.as_string());
        } else if (s.is_array()) {
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i].is_string() && !s[i].as_string().empty()) {
                    sp.stop_strings.push_back(s[i].as_string());
                }
            }
        }
    }
    return sp;
}

}  // namespace

HttpServer::HttpServer(InferenceEngine& engine, const ServerConfig& cfg)
    : engine_(engine), cfg_(cfg) {}

HttpServer::~HttpServer() {
    stop();
}

uint16_t HttpServer::start_async() {
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) return bound_port_;

    std::signal(SIGPIPE, SIG_IGN);
    engine_.start();

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        running_.store(false);
        throw std::runtime_error("Failed to create HTTP listening socket");
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_NOSIGPIPE
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_NOSIGPIPE, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        running_.store(false);
        throw std::runtime_error("Failed to bind HTTP server on port " + std::to_string(cfg_.port));
    }

    if (::listen(listen_fd_, 256) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        running_.store(false);
        throw std::runtime_error("Failed to listen on HTTP socket");
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }

    const int nw = std::max(4, cfg_.http_workers);
    worker_threads_.reserve(static_cast<size_t>(nw));
    for (int i = 0; i < nw; ++i) {
        worker_threads_.emplace_back([this]() { worker_loop(); });
    }
    accept_thread_ = std::thread([this]() { accept_loop(); });

    return bound_port_;
}

void HttpServer::serve_forever() {
    start_async();
    std::unique_lock<std::mutex> lk(conn_mu_);
    stop_cv_.wait(lk, [this]() { return !running_.load(std::memory_order_acquire); });
}

void HttpServer::stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) return;

    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    conn_cv_.notify_all();
    stop_cv_.notify_all();

    if (accept_thread_.joinable()) accept_thread_.join();
    for (auto& t : worker_threads_) {
        if (t.joinable()) t.join();
    }
    worker_threads_.clear();

    std::lock_guard<std::mutex> lk(conn_mu_);
    while (!conn_queue_.empty()) {
        ::close(conn_queue_.front());
        conn_queue_.pop_front();
    }
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            conn_queue_.push_back(cfd);
        }
        conn_cv_.notify_one();
    }
}

void HttpServer::worker_loop() {
    while (running_.load(std::memory_order_acquire)) {
        int cfd = -1;
        {
            std::unique_lock<std::mutex> lk(conn_mu_);
            conn_cv_.wait(lk, [this]() {
                return !running_.load(std::memory_order_acquire) || !conn_queue_.empty();
            });
            if (!running_.load(std::memory_order_acquire) && conn_queue_.empty()) return;
            cfd = conn_queue_.front();
            conn_queue_.pop_front();
        }
        if (cfd >= 0) {
            handle_client(cfd);
            ::close(cfd);
        }
    }
}

void HttpServer::handle_client(int client_fd) {
    while (running_.load(std::memory_order_acquire)) {
        HttpRequest req;
        if (!read_http_request(client_fd, req)) break;

        if (req.method == "OPTIONS") {
            send_json_response(client_fd, 200, "OK", "{}", req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/health") {
            auto m = engine_.metrics();
            std::ostringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"" << json_escape(engine_.model_config().model_name)
               << "\",\"backend\":\"" << json_escape(m.backend_name)
               << "\",\"device\":\"" << json_escape(m.device_name) << "\"}";
            send_json_response(client_fd, 200, "OK", ss.str(), req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::ostringstream ss;
            ss << "{\"object\":\"list\",\"data\":[{\"id\":\""
               << json_escape(engine_.model_config().model_name)
               << "\",\"object\":\"model\",\"created\":" << std::time(nullptr)
               << ",\"owned_by\":\"carbon-engine\"}]}";
            send_json_response(client_fd, 200, "OK", ss.str(), req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/metrics") {
            auto m = engine_.metrics();
            double kv_pct = m.kv_total_blocks > 0
                                ? (100.0 * static_cast<double>(m.kv_used_blocks) / static_cast<double>(m.kv_total_blocks))
                                : 0.0;
            std::ostringstream ss;
            ss << "{\"backend\":\"" << json_escape(m.backend_name)
               << "\",\"device\":\"" << json_escape(m.device_name)
               << "\",\"total_requests\":" << m.total_requests
               << ",\"completed_requests\":" << m.completed_requests
               << ",\"active_requests\":" << m.active_requests
               << ",\"queued_requests\":" << m.queued_requests
               << ",\"total_prompt_tokens\":" << m.total_prompt_tokens
               << ",\"total_generated_tokens\":" << m.total_generated_tokens
               << ",\"draft_proposed\":" << m.draft_proposed
               << ",\"draft_accepted\":" << m.draft_accepted
               << ",\"prefix_cached_tokens\":" << m.prefix_cached_tokens
               << ",\"avg_decode_tok_per_s\":" << m.avg_decode_tok_per_s
               << ",\"recent_tok_per_s\":" << m.recent_tok_per_s
               << ",\"kv_total_blocks\":" << m.kv_total_blocks
               << ",\"kv_cache_mib\":" << m.kv_cache_mb
               << ",\"kv_used_blocks\":" << m.kv_used_blocks
               << ",\"rss_mib\":" << m.rss_mb
               << ",\"peak_rss_mib\":" << m.peak_rss_mb
               << ",\"kv_utilization_pct\":" << kv_pct << "}";
            send_json_response(client_fd, 200, "OK", ss.str(), req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/completions")) {
            const bool is_chat = (req.path == "/v1/chat/completions");
            JsonValue jbody;
            try {
                jbody = parse_json(req.body);
            } catch (const std::exception& e) {
                send_json_response(client_fd, 400, "Bad Request",
                                   std::string("{\"error\":{\"message\":\"Invalid JSON: ") +
                                       json_escape(e.what()) + "\"}}",
                                   req.keep_alive);
                if (!req.keep_alive) break;
                continue;
            }

            std::vector<int32_t> prompt_ids;
            if (is_chat) {
                const auto& msgs_val = jbody["messages"];
                if (!msgs_val.is_array() || msgs_val.size() == 0) {
                    send_json_response(client_fd, 400, "Bad Request",
                                       "{\"error\":{\"message\":\"messages array required\"}}",
                                       req.keep_alive);
                    if (!req.keep_alive) break;
                    continue;
                }
                std::vector<ChatMessage> msgs;
                msgs.reserve(msgs_val.size());
                for (size_t i = 0; i < msgs_val.size(); ++i) {
                    msgs.push_back({msgs_val[i]["role"].as_string("user"),
                                    msgs_val[i]["content"].as_string("")});
                }
                std::string formatted = engine_.tokenizer().apply_chat_template(msgs, true);
                prompt_ids = engine_.tokenizer().encode(formatted, false);
            } else {
                const auto& pval = jbody["prompt"];
                if (pval.is_string()) {
                    prompt_ids = engine_.tokenizer().encode(pval.as_string(), engine_.tokenizer().add_bos_token());
                } else if (pval.is_array()) {
                    prompt_ids.reserve(pval.size());
                    for (size_t i = 0; i < pval.size(); ++i) {
                        prompt_ids.push_back(static_cast<int32_t>(pval[i].as_int(0)));
                    }
                } else {
                    send_json_response(client_fd, 400, "Bad Request",
                                       "{\"error\":{\"message\":\"prompt string or token array required\"}}",
                                       req.keep_alive);
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            if (prompt_ids.size() > engine_.kv_token_capacity()) {
                send_json_response(client_fd, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Prompt exceeds KV cache capacity\"}}",
                                   req.keep_alive);
                if (!req.keep_alive) break;
                continue;
            }

            const SamplingParams sp = parse_sampling_params(jbody);
            const bool stream = jbody["stream"].as_bool(false);
            const std::string model_id = engine_.model_config().model_name;
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

            if (!stream) {
                GenerationResult res = engine_.generate_from_tokens(std::move(prompt_ids), sp);
                const double tok_s = (res.total_ms > 0.0)
                                         ? (static_cast<double>(res.completion_tokens) * 1000.0 / res.total_ms)
                                         : 0.0;
                std::ostringstream ss;
                if (is_chat) {
                    ss << "{\"id\":\"chatcmpl-" << now_us()
                       << "\",\"object\":\"chat.completion\",\"created\":" << created_ts
                       << ",\"model\":\"" << json_escape(model_id)
                       << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                       << json_escape(res.text) << "\"},\"finish_reason\":\"" << json_escape(res.finish_reason)
                       << "\"}],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
                       << ",\"completion_tokens\":" << res.completion_tokens
                       << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens)
                       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_prefix_tokens
                       << "}},\"x_carbon_metrics\":{\"ttft_ms\":" << res.ttft_ms
                       << ",\"total_ms\":" << res.total_ms
                       << ",\"tokens_per_second\":" << tok_s << "}}";
                } else {
                    ss << "{\"id\":\"cmpl-" << now_us()
                       << "\",\"object\":\"text_completion\",\"created\":" << created_ts
                       << ",\"model\":\"" << json_escape(model_id)
                       << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(res.text)
                       << "\",\"finish_reason\":\"" << json_escape(res.finish_reason)
                       << "\"}],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
                       << ",\"completion_tokens\":" << res.completion_tokens
                       << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens)
                       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_prefix_tokens
                       << "}},\"x_carbon_metrics\":{\"ttft_ms\":" << res.ttft_ms
                       << ",\"total_ms\":" << res.total_ms
                       << ",\"tokens_per_second\":" << tok_s << "}}";
                }
                send_json_response(client_fd, 200, "OK", ss.str(), req.keep_alive);
                if (!req.keep_alive) break;
                continue;
            }

            // Asynchronous decoupled Server-Sent Events (SSE) streaming!
            // The GPU scheduler pushes chunks into `chunk_q` in <150ns without touching TCP I/O!
            std::ostringstream sse_hdr;
            sse_hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: " << (req.keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
            if (!send_str(client_fd, sse_hdr.str())) break;

            struct StreamState {
                std::mutex mu;
                std::condition_variable cv;
                std::deque<StreamChunk> q;
                std::atomic<bool> disconnected{false};
            };
            auto st = std::make_shared<StreamState>();
            const std::string req_uid = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(now_us());

            uint64_t engine_req_id = engine_.submit_request(
                std::move(prompt_ids),
                sp,
                [st](const StreamChunk& ch) -> bool {
                    if (st->disconnected.load(std::memory_order_relaxed)) return false;
                    {
                        std::lock_guard<std::mutex> lk(st->mu);
                        st->q.push_back(ch);
                    }
                    st->cv.notify_one();
                    return true;
                });

            bool socket_ok = true;
            bool stream_done = false;
            bool sent_role = false;

            while (!stream_done && socket_ok) {
                StreamChunk ch;
                {
                    std::unique_lock<std::mutex> lk(st->mu);
                    st->cv.wait(lk, [&]() { return !st->q.empty() || !running_.load(std::memory_order_acquire); });
                    if (st->q.empty()) break;
                    ch = std::move(st->q.front());
                    st->q.pop_front();
                }

                // Emit delta token if present
                if (ch.token_id >= 0 || !ch.text_delta.empty()) {
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << req_uid
                       << "\",\"object\":\"" << (is_chat ? "chat.completion.chunk" : "text_completion")
                       << "\",\"created\":" << created_ts
                       << ",\"model\":\"" << json_escape(model_id) << "\",\"choices\":[{\"index\":0,";
                    if (is_chat) {
                        ev << "\"delta\":{";
                        if (!sent_role) {
                            ev << "\"role\":\"assistant\",";
                            sent_role = true;
                        }
                        ev << "\"content\":\"" << json_escape(ch.text_delta) << "\"},";
                    } else {
                        ev << "\"text\":\"" << json_escape(ch.text_delta) << "\",";
                    }
                    ev << "\"finish_reason\":null}]}\n\n";
                    if (!send_str(client_fd, ev.str())) {
                        socket_ok = false;
                        break;
                    }
                }

                if (ch.finished) {
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << req_uid
                        << "\",\"object\":\"" << (is_chat ? "chat.completion.chunk" : "text_completion")
                        << "\",\"created\":" << created_ts
                        << ",\"model\":\"" << json_escape(model_id) << "\",\"choices\":[{\"index\":0,"
                        << (is_chat ? "\"delta\":{}," : "\"text\":\"\",")
                        << "\"finish_reason\":\"" << json_escape(ch.finish_reason) << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << ch.prompt_tokens
                        << ",\"completion_tokens\":" << ch.completion_tokens
                        << ",\"total_tokens\":" << (ch.prompt_tokens + ch.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << ch.cached_prefix_tokens
                        << "}}}\n\n"
                        << "data: [DONE]\n\n";
                    socket_ok = send_str(client_fd, fin.str());
                    stream_done = true;
                }
            }

            if (!socket_ok) {
                st->disconnected.store(true, std::memory_order_relaxed);
                engine_.cancel_request(engine_req_id);
                break;
            }
            if (!req.keep_alive) break;
            continue;
        }

        send_json_response(client_fd, 404, "Not Found",
                           "{\"error\":{\"message\":\"Endpoint not found\"}}",
                           req.keep_alive);
        if (!req.keep_alive) break;
    }
}

}  // namespace carbon
