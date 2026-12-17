# Carbon Inference Engine

A zero-dependency, low-level C++20 / Objective-C++20 / Metal 3 LLM inference serving engine built from scratch for Apple Silicon unified memory. Optimized for both single-stream decode latency and high-concurrency aggregate tokens/sec across **Llama 3**, **Qwen 2.5**, and **Qwen 3** models.

## Architecture Highlights

1. **Custom Metal 3 GPU Kernels (`kernels/kernels.metal`)**
   - **SRAM-Cached 8-Lane Sub-Warp Q4 GEMV (`q4_gemv_m1`)**: Caches input activations and pre-summed group zero-point offsets (`8 * sum(x)`) in fast on-chip threadgroup SRAM (`4.25 KB` tiles for peak GPU core occupancy) with 64-byte coalesced `uint2` weight reads.
   - **Batched Multi-Token GEMV (`q4_gemv_batched`, `M = 2..4`)**: Reads quantized weights from DRAM once and projects multiple concurrent decode streams simultaneously in registers.
   - **Hardware Tensor-Core GEMM (`q4_gemm_simdgroup`, `M >= 5`)**: Uses Apple Silicon `simdgroup_matrix<half, 8, 8>` hardware MMA (`BM=16, BN=64, BK=32`) with bank-conflict-free `half4` shared-memory dequantization and zero-cost `transpose=true` matrix loads.
   - **Aggressive Kernel Fusions**:
     - Fused `[Wq; Wk; Wv]` single-launch QKV projection (with optional Qwen 2.5 bias).
     - Fused Qwen 3 per-head QK-RMSNorm + RoPE (NeoX & Interleaved + Llama-3 smooth scaling) + direct Paged KV Cache scatter (`fused_rope_and_paged_kv_write`).
     - Fused `[Wgate; Wup]` + `SiLU(gate) * up` (`q4_fused_gate_up_swiglu_gemv` / `gemm`), eliminating intermediate `[M, 2 * inter_dim]` DRAM round-trips.
     - Fused in-place residual additions inside `Wo` and `Wdown` stores.
     - Selective `gather_rmsnorm_fp16` before `lm_head` (skips 99%+ of vocab projections during prompt prefill) + on-GPU parallel `argmax_fp16`.
   - **Paged FlashAttention-2 & Split-K FlashDecoding**:
     - `paged_flash_prefill_mma`: Hardware `simdgroup_matrix` causal FlashAttention-2 (`BQ=8, BKV=16`) aligned 1-to-1 with 16-token physical KV pages.
     - `paged_flash_decoding_splitk`: Partitions long KV histories across GPU cores during low-batch decode.

2. **Single-Encoder Zero-Copy Metal Runtime (`src/metal_backend.mm`)**
   - Wraps 16 KB page-aligned weight buffers directly into GPU address space via `newBufferWithBytesNoCopy:` (`MTLResourceStorageModeShared`, zero weight duplication).
   - Encodes all Transformer layers, final norm, LM head, and greedy argmax into **one `MTLCommandBuffer` and one `MTLComputeCommandEncoder`** per step.
   - Includes a multi-threaded ARM64 NEON reference/fallback backend (`src/neon_backend.cpp`) verified within `< 0.002` max logit difference against Metal 3.

3. **Paged KV Cache + Cumulative Block Prefix Cache (`src/kv_cache.cpp`)**
   - Manages 16-token physical KV blocks with cumulative 64-bit block hashing, exact token verification, reference counting, and automatic LRU eviction—delivering **9x–13x faster TTFT** on shared system prompts and multi-turn conversations.

4. **Iteration-Level Continuous Batching + Chunked Prefill (`src/engine.cpp`)**
   - Combines active decode tokens and chunked prompt prefills into a single flat ragged batch every step with zero padding tokens.

5. **Native GGUF v2/v3 & HuggingFace Safetensors Loader (`src/loader.cpp`)**
   - `mmap`-loads `.gguf` files (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) and HuggingFace Safetensors directories (`config.json`, `tokenizer.json`, single or sharded `*.safetensors`) with parallel on-the-fly `Q4_G32` quantization.

6. **Decoupled OpenAI-Compatible HTTP/1.1 + SSE Server (`src/server.cpp`)**
   - GPU scheduler pushes token events into lock-minimal per-client queues in `< 150 ns` without touching TCP socket I/O; worker threads stream SSE chunks with `TCP_NODELAY` and cancel GPU KV allocations immediately on client disconnect.

---

## Measured Apple M3 Pro (Metal 3, `Q4_G32`) Throughput

| Metric | 0.5B Architecture (24L, 896H) | 1.5B Architecture (28L, 1536H) |
| :--- | ---: | ---: |
| **Single-Stream Decode (`C = 1`)** | **250.6 tok/s** | **107.9 tok/s** (82.5 GB/s) |
| **Batched Decode (`C = 4`)** | **485.9 tok/s** | **199.2 tok/s** |
| **Batched Decode (`C = 8`)** | **721.2 tok/s** | **302.8 tok/s** |
| **Batched Decode (`C = 16`)** | **1,326.5 tok/s** | **575.1 tok/s** |
| **Batched Decode (`C = 32`)** | **1,960.6 tok/s** | **813.1 tok/s** |
| **Live HTTP/1.1 SSE (`8` TCP clients)** | **757.7 tok/s** | **302.9 tok/s** |
| **Prompt Prefill (`512` tokens)** | **3,215.7 tok/s** | **978.3 tok/s** |
| **Prefix Cache Hit (`512/520` cached)** | **9.6x faster TTFT** (17.3 ms) | **12.6x faster TTFT** (43.0 ms) |

---

## Build & Quick Start

```bash
# Build server, benchmark, and test suite (zero external dependencies)
make -j8

# Run unit, Metal-vs-NEON parity, GGUF round-trip, continuous batching, and HTTP/SSE tests
./build/carbon-test

# Run Metal GPU throughput benchmarks
./build/carbon-bench --backend metal --preset 0.5b
./build/carbon-bench --backend metal --preset 1.5b
```

### Serving a Real Model (GGUF or HuggingFace Safetensors)

```bash
# Serve a GGUF file (Q4_0, Q4_K_M, Q8_0, F16, etc.)
./build/carbon-serve --model /path/to/Qwen2.5-3B-Instruct-Q4_K_M.gguf --port 8080

# Or serve a HuggingFace Safetensors directory (quantizes to Q4_G32 on load)
./build/carbon-serve --model /path/to/Llama-3.2-3B-Instruct/ --dtype q4 --port 8080

# Or start immediately with a synthetic architecture preset to test API clients
./build/carbon-serve --synthetic 1.5b --port 8080
```

### Querying the OpenAI-Compatible API

```bash
# Streaming Chat Completions (SSE)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "Explain paged attention in two sentences."}
    ],
    "max_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.9,
    "stream": true
  }'

# Live Server & KV Cache Telemetry
curl http://127.0.0.1:8080/metrics
```
