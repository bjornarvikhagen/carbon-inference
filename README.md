# Carbon Inference Engine

A zero-dependency, low-level C++20 / Objective-C++20 / Metal 3 LLM inference serving engine built from scratch for Apple Silicon unified memory. Optimized for both single-stream decode latency and high-concurrency aggregate tokens/sec across **Llama 3**, **Qwen 2.5**, and **Qwen 3** models.

## Local chat

With the Qwen checkpoint below installed, run `make chat`. Type `/reset` for a new conversation or `/quit` to exit. The command builds the Metal client, loads the model once, streams responses and reuses cached history across turns. It also accepts a GGUF path or a single question.

```bash
make chat MODEL=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
build/carbon-chat models/qwen2.5-1.5b-instruct-mlx-4bit "Write a Python function to merge overlapping intervals."
```

The client uses greedy decoding, a 1 GiB KV budget and a limit of 1,024 output tokens per turn.

## Run a 4-bit MLX checkpoint

Carbon can run [Qwen2.5-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677) directly with Metal. Place the complete checkpoint in the directory below, including its configuration and tokenizer.

```bash
make -j6
model=models/qwen2.5-1.5b-instruct-mlx-4bit
build/carbon-eval "$model" tests/sample.txt auto
build/carbon-eval "$model" speed auto 3
build/carbon-serve --model "$model" --dtype auto --port 8080
```

Here “MLX” describes how the checkpoint stores its weights. Carbon loads the Safetensors files directly and runs its own Metal kernels. The server does not need Python or MLX. Use `--dtype auto` for this format. Carbon preserves the original 4-bit codes and FP16 scale and bias per group of 64. Packed matrices need complete 8×64 tiles. Other quantized Safetensors layouts and conversion from affine Q4 to GGUF are unsupported. The Metal backend checks the GPU matrix layout before enabling the optimized kernels. A CPU reference is available via `--backend neon`.

[See the M3 Pro comparisons with MLX and llama.cpp](BENCHMARKS.md) for measured results and rerun instructions.

## Speed options for chat and serving

For editing or copying text, try the following commands with the same `model` variable as above.

```bash
build/carbon-chat --draft "$model" "Repeat this text exactly without any introduction: $(cat tests/sample.txt)"
build/carbon-serve --model "$model" --host 127.0.0.1 --draft-tokens 7 --mixed-prefill 127
```

- **Prompt lookup** looks for a 12-token match in the last 4,096 prompt tokens. Drafts come only from the input, excluding the answer currently being generated. Carbon checks up to seven proposed tokens in a single causal forward pass and stops accepting at the first mismatch. It runs only for one active greedy request without a repetition penalty. The chat flag `--draft` selects seven. Check `draft_accepted` and `draft_proposed` at `/metrics`. Batched arithmetic can change near-tied logits. A prompt with few matches can run slower.
- **Concurrent streams** get decode priority by default. The server option `--mixed-prefill 127` limits how many new prompt tokens can share a step with active streams. With one decoder this fills a 128-row batch. Smaller caps can delay the incoming request. Zero uses the full remaining batch.
- **Long contexts** can use `--kv-q8` in chat or serving. On Metal this saves 43.75% of KV page memory at a fixed token count and adds one layer of temporary storage. With a fixed memory budget Carbon allocates more pages. This lossy mode requires a head dimension divisible by 32 and can change generated text. The default uses FP16 KV.
- **First-use tuning** with `--tune-tiles` times short quantized projections on Metal and caches the chosen split per shape until exit. It adds warmup time and slowed the M3 Pro test. Use `CARBON_TRACE_TUNING=1` to inspect decisions.

### Warm a fixed prefix across server restarts

```bash
build/carbon-serve --model "$model" --host 127.0.0.1 \
  --prefix-file tests/sample.txt --prefix-snapshot build/sample.carbon-kv
```

Send a raw string to `/v1/completions` starting with the same text. The server warms full 16-token pages before accepting requests. Matching token IDs reuse those pages until eviction. A chat template or a different tokenization at the join may reduce reuse. The first launch creates the snapshot. Subsequent launches validate its SHA-256 checksum against the weights, token IDs, KV layout and stored data before loading. Choose a new snapshot path after changing models or prefixes. Omit `--prefix-snapshot` to warm only in memory.

Only the explicit startup prefix is saved. Keep the file private and use a trusted local directory. The file is unencrypted and the checksum detects corruption without authenticating its origin. Snapshot creation and restoration require a temporary buffer the size of the saved KV data.

## Architecture Highlights

1. **Custom Metal 3 GPU Kernels (`kernels/kernels.metal`)**
   - **SRAM-Cached 8-Lane Sub-Warp Q4 GEMV (`q4_gemv_m1`)**: Caches input activations and pre-summed group zero-point offsets (`8 * sum(x)`) in fast on-chip threadgroup SRAM (`4.25 KB` tiles for peak GPU core occupancy) with 64-byte coalesced `uint2` weight reads.
   - **Batched Multi-Token GEMV (`q4_gemv_batched`, `M = 2..8`)**: Reads quantized weights from DRAM once and projects multiple concurrent decode streams simultaneously in registers.
   - **Hardware Tensor-Core GEMM (`q4_gemm_simdgroup`, `BM=16`)**: Uses Apple Silicon `simdgroup_matrix<half, 8, 8>` hardware MMA (`BM=16, BN=64, BK=32`) with bank-conflict-free `half4` shared-memory dequantization and zero-cost `transpose=true` matrix loads.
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
   - Includes a multi-threaded ARM64 NEON reference/fallback backend (`src/neon_backend.cpp`) with Metal parity tests for Q4_G32, mixed Q4_K/Q6_K and FP16.

3. **Paged KV Cache + Cumulative Block Prefix Cache (`src/kv_cache.cpp`)**
   - Manages 16-token physical KV blocks with cumulative 64-bit block hashing, exact token verification, reference counting, and automatic LRU eviction for repeated prompt prefixes.

4. **Iteration-Level Continuous Batching + Chunked Prefill (`src/engine.cpp`)**
   - Combines active decode tokens and chunked prompt prefills into a single flat ragged batch every step with zero padding tokens.

5. **Native GGUF v2/v3 & HuggingFace Safetensors Loader (`src/loader.cpp`)**
   - `mmap`-loads `.gguf` files (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) and HuggingFace Safetensors directories (`config.json`, `tokenizer.json`, single or sharded `*.safetensors`) with optional parallel `Q4_G32` quantization.

6. **Decoupled OpenAI-Compatible HTTP/1.1 + SSE Server (`src/server.cpp`)**
   - GPU scheduler pushes token events into lock-minimal per-client queues without touching TCP socket I/O; worker threads stream SSE chunks with `TCP_NODELAY` and cancel GPU KV allocations immediately on client disconnect.

---

## Real-model measurements

[Qwen2.5-1.5B-Instruct on M3 Pro](BENCHMARKS.md) covers fixed-batch generation, prompt processing, long context, process memory, perplexity and serving. Earlier synthetic preset measurements used a smaller vocabulary. The current Qwen presets use 151,936 entries.

### Choosing weight precision

- `--dtype auto` is the real-model default. It preserves GGUF Q4_K and Q6_K blocks and repacks Q4_0 without changing its values. When Q and K use Q4_K and V uses Q6_K, Carbon projects V separately. Other mixed projections, Q8_0 and floating-point inputs expand to FP16. The synthetic presets default to Q4_G32.
- `--dtype q4` converts weights to symmetric Q4_G32. For this mode, start from a floating-point model when possible. Requantizing Q4_K_M changes both asymmetric scales and higher-precision tensors.
- `--dtype fp16` expands all matrices to FP16. This uses more memory and cannot recover information discarded by a quantized checkpoint.

Affine Q4 and native GGUF Q4_K/Q6_K share register-tiled Metal kernels for multi-row projections when the GPU layout check passes and output widths are multiples of eight. The GGUF kernels read the original blocks directly. Single-row GGUF, fallback shapes and symmetric Q4 use separate kernels. Where multiple candidates are available, the Metal backend times them on first use with separate scratch buffers. It caches the fastest candidate by precision, operation, matrix dimensions and batch-size bucket for the lifetime of the backend. Set `CARBON_TRACE_TUNING=1` to print the choices. First-use latency includes pipeline specialization and timing. The fixed-batch benchmark warms these paths before measuring them.

```bash
model=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
build/carbon-eval "$model" speed auto 3
build/carbon-eval "$model" context auto 1
build/carbon-eval "$model" tests/sample.txt auto
build/carbon-bench --backend metal --model "$model" --prompt-len 64 --gen-len 64
```

### Sampling and mixed batches

On Metal, each request can independently use greedy decoding, unrestricted temperature sampling or explicit top-k sampling with k up to 64. The latter also supports top-p and min-p filtering. The GPU selects candidates in 256-token blocks and revisits only the winning block for each additional ranked token. Unrestricted temperature sampling draws from a cumulative distribution in token-ID order.

Repetition penalties, larger top-k values and top-p/min-p without an explicit top-k use the CPU sampler. Other requests in the same batch keep their GPU path. Models with vocabularies larger than 262,144 use CPU sampling for non-greedy requests. Tied top-k logits now prefer smaller token IDs. Floating-point reductions and this tie rule can change seeded outputs compared with older versions.

Run the in-process sampling benchmark with eight concurrent clients, 8 prompt tokens and 64 generated tokens each.

```bash
build/carbon-bench --backend metal --model models/qwen2.5-1.5b-instruct-mlx-4bit --sampling
```

### Evaluation details

For a single greedy stream, Metal queues the next step directly from the current GPU token ID while the CPU delivers the current result. Lookahead stops at KV page boundaries. Cancellation or a changed batch can waste at most one queued step. Explicit sampling and multi-request batches continue to run one step at a time.

Run `build/carbon-eval "$model" single auto 5` for a 512-token prompt and 128 decode steps. Run `python3 benchmarks/stream.py "$model"` to measure time to first token and decode speed through the local streaming chat API. The latter starts and stops a temporary server and checks that the greedy response repeats.

The context test reserves 64 positions for decoding and skips depths beyond the model limit. The text test prints input token IDs, teacher-forced predictions, perplexity and a greedy chat answer. The server exposes current and peak process RSS in MiB at `/metrics`. The Metal KV allocation is reported separately by `carbon-eval`.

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
