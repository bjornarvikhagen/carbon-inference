#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <numeric>
#include <unistd.h>

#include "engine.h"

namespace carbon {
namespace {

// Fingerprint the loaded representation, including quantization and RoPE.
// Bump the version whenever the cache layout or key/value math changes.
using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
Digest checksum(const ModelWeights& weights, const std::vector<int32_t>& tokens,
                const AlignedBuffer& data, size_t bytes) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto append = [&](const uint8_t* ptr, size_t size) {
        while (size) {
            auto chunk = std::min<size_t>(size, 1u << 30);
            CC_SHA256_Update(&ctx, ptr, CC_LONG(chunk));
            size -= chunk;
            ptr += chunk;
        }
    };
    auto scalar = [&](auto x) { CC_SHA256_Update(&ctx, &x, sizeof(x)); };
    auto buffer = [&](const AlignedBuffer& buf) {
        scalar(buf.size_bytes);
        append(buf.ptr, buf.size_bytes);
    };
    auto matrix = [&](const QuantMatrix& m) {
        scalar(m.dtype);
        scalar(m.rows);
        scalar(m.cols);
        buffer(m.data);
        buffer(m.scales);
    };
    const auto& c = weights.config;
    scalar(1u);
    scalar(KV_BLOCK_SIZE);
    scalar(c.hidden_dim);
    scalar(c.intermediate_dim);
    scalar(c.num_layers);
    scalar(c.num_q_heads);
    scalar(c.num_kv_heads);
    scalar(c.head_dim);
    scalar(c.rms_norm_eps);
    scalar(c.rope_is_neox);
    scalar(c.has_qkv_bias);
    scalar(c.has_qk_norm);
    buffer(weights.rope_inv_freq);
    matrix(weights.tok_embeddings);
    for (const auto& l : weights.layers) {
        buffer(l.attn_norm);
        matrix(l.w_qkv);
        matrix(l.w_v);
        buffer(l.b_qkv);
        buffer(l.q_norm);
        buffer(l.k_norm);
        matrix(l.w_o);
        buffer(l.ffn_norm);
        matrix(l.w_gate_up);
        matrix(l.w_down);
    }
    scalar(weights.lm_head_tied);
    matrix(weights.lm_head);
    buffer(weights.final_norm);
    scalar(tokens.size());
    append(reinterpret_cast<const uint8_t*>(tokens.data()), tokens.size() * sizeof(int32_t));
    scalar(bytes);
    append(data.ptr, bytes);
    Digest digest;
    CC_SHA256_Final(digest.data(), &ctx);
    return digest;
}

// Publish only a complete, owner-only snapshot. Never overwrite an existing file.
void publish(const std::string& path, const Digest& digest, const uint8_t* data, size_t bytes) {
    std::string temp = path + ".XXXXXX";
    int fd = mkstemp(temp.data());
    if (fd < 0) throw std::runtime_error("Cannot create prefix snapshot in requested directory");
    FILE* out = fdopen(fd, "wb");
    bool ok = out && fwrite(digest.data(), 1, digest.size(), out) == digest.size() &&
              fwrite(data, 1, bytes, out) == bytes;
    int status = out ? fclose(out) : close(fd);
    ok = ok && status == 0 && link(temp.c_str(), path.c_str()) == 0;
    unlink(temp.c_str());
    if (!ok) throw std::runtime_error("Cannot publish prefix snapshot");
}

}  // namespace

void InferenceEngine::prepare_prefix() {
    if (!cfg_.enable_prefix_cache || cfg_.prefix_file.empty() || !backend_->info().is_gpu)
        throw std::invalid_argument("Prefix warming requires --prefix-file, Metal and prefix caching");
    const auto start = now_ms();
    std::ifstream text(cfg_.prefix_file, std::ios::binary);
    if (!text) throw std::runtime_error("Cannot open prefix text");
    auto ids = tokenizer_.encode(std::string(std::istreambuf_iterator<char>(text), {}),
                                 tokenizer_.add_bos_token());
    const size_t count = ids.size() / KV_BLOCK_SIZE;
    if (!count || count >= cfg_.num_kv_blocks || ids.size() + 8 > weights_.config.max_seq_len)
        throw std::invalid_argument("Prefix needs at least one complete page and room for a continuation");
    ids.resize(count * KV_BLOCK_SIZE);
    std::vector<int32_t> blocks;
    if (!kv_manager_->allocate_blocks(count, blocks))
        throw std::runtime_error("Cannot allocate prefix pages");
    for (size_t i = 0; i < count; ++i)
        if (blocks[i] != int32_t(i)) throw std::logic_error("Prefix must be initialized on an empty pool");

    const auto& path = cfg_.prefix_snapshot;
    const size_t bytes = count * backend_->kv_page_bytes(weights_.config);
    AlignedBuffer data(path.empty() ? 0 : bytes);
    std::ifstream in;
    if (!path.empty()) in.open(path, std::ios::binary);
    bool restore = in.is_open();
    if (restore) {
        Digest digest;
        if (!in.read(reinterpret_cast<char*>(digest.data()), digest.size()) ||
            !in.read(reinterpret_cast<char*>(data.ptr), bytes) || in.peek() != EOF ||
            checksum(weights_, ids, data, bytes) != digest)
            throw std::runtime_error("Invalid prefix snapshot or incompatible weights, prefix or KV format");
        backend_->transfer_prefix(count, data, true);
    } else {
        std::vector<int32_t> positions(ids.size());
        std::iota(positions.begin(), positions.end(), 0);
        for (uint32_t pos = 0; pos < ids.size();) {
            const uint32_t n = std::min(cfg_.max_batch_tokens, uint32_t(ids.size()) - pos);
            SequenceAttnMeta meta{0, int32_t(n), int32_t(pos + n), 0};
            RaggedBatchInput batch;
            batch.token_ids = ids.data() + pos;
            batch.positions = batch.kv_slots = positions.data() + pos;
            batch.total_tokens = n;
            batch.seq_meta = &meta;
            batch.num_seqs = 1;
            batch.block_tables = blocks.data();
            batch.total_block_table_entries = count;
            backend_->forward(batch, nullptr);
            pos += n;
        }
        if (!path.empty()) {
            backend_->transfer_prefix(count, data, false);
            publish(path, checksum(weights_, ids, data, bytes), data.ptr, bytes);
        }
    }
    uint64_t parent = 0;
    for (size_t i = 0; i < count; ++i)
        parent = kv_manager_->register_full_block(blocks[i], parent, ids.data() + i * KV_BLOCK_SIZE);
    kv_manager_->release_blocks(blocks);
    std::fprintf(stderr, "[Carbon] %s %zu prefix tokens in %.1f ms\n",
                 restore ? "Restored" : "Prefilled", ids.size(), now_ms() - start);
}

}  // namespace carbon
