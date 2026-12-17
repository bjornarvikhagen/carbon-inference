# Qwen2.5-1.5B-Instruct on Apple M3 Pro

## Same checkpoint comparison

Carbon ran the MLX affine 4-bit group-64 checkpoint directly. On this 14-core M3 Pro GPU, Carbon led both comparisons on prefill and batches of 8 and 32. For one stream, Carbon led in the synchronized test and MLX-LM had a small lead in the average of its standard benchmark.

| Tokens/s | 512-token prefill | Decode 1 | Decode 8 | Decode 32 |
|---|---:|---:|---:|---:|
| Carbon Metal | 1,428.4 | 105.4 | 797.2 | 1,010.0 |
| MLX fixed batch | 1,316.5 | 96.3 | 653.9 | 900.3 |
| Carbon change vs MLX fixed | +8.5% | +9.5% | +21.9% | +12.2% |
| MLX-LM standard benchmark | 1,265.1 | 107.3 | 703.2 | 840.8 |

These are arithmetic means over two runs of three warmed trials each. Decode figures are aggregate across the batch. MLX-LM standard single-stream means were 104.5 and 110.2 tokens/s. Carbon reached 105.3 and 105.5. Single-stream ordering varied between runs.

### What was measured

The system had 18 GiB of unified memory and macOS 27.3. The test used Carbon ca2738c, MLX 0.32.5, MLX-LM 0.32.2 and [the pinned MLX checkpoint](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677). The model.safetensors SHA-256 was `0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717`.

- Carbon and the MLX fixed-batch script use the same seeded random prompt IDs, greedy feedback, a 512-token total prefill chunk limit and a synchronization after every decode step. Both project the last prompt state. The fixed MLX run includes Python invocation overhead and uses MLX's KV cache. Carbon uses C++ and a preallocated paged cache.
- Batch 1 uses 512 prompt tokens and 128 additional decode steps. Batches 8 and 32 use 64 prompt tokens and 64 decode steps per sequence. Timings exclude model load, prompt tokenization, HTTP serving and prefix reuse.
- The standard MLX-LM CLI uses its own prompts, timing, streaming and batch scheduler. It provides a separate reference for normal MLX-LM usage. The fixed tests compare backends. They do not establish an end-to-end server advantage or apply to every model or Mac.
- The same engine also supports GGUF. A one-trial check with the original Q4_K_M file returned 75.5, 291.9 and 516.1 decode tokens/s at batches 1, 8 and 32. Use the affine checkpoint to reproduce the faster path.

### Text checks

| Text | Targets | Carbon perplexity | MLX perplexity | Matching top predictions |
|---|---:|---:|---:|---:|
| English sample | 249 | 10.98371 | 10.99002 | 249 |
| Technical Markdown | 1,451 | 18.92193 | 18.92107 | 1,447 |

Both tokenizers produced identical input IDs on each passage. These tests compare numerical behavior. They do not show improved model intelligence. The Metal and CPU parity suite also covers unaligned Safetensors, partial tiles, noncontiguous KV pages and mixed precision.

### Reproduce

Use the pinned model directory, including the tokenizer and configuration files. Only the comparison scripts need Python dependencies. Use a Python environment containing MLX, MLX-LM and NumPy.

```bash
model=models/qwen2.5-1.5b-instruct-mlx-4bit
bash benchmarks/compare.sh "$model" /tmp/carbon-run-1
bash benchmarks/compare.sh "$model" /tmp/carbon-run-2
git show f4ff281:README.md | sed '/^## Build & Quick Start/,$d' > /tmp/carbon-technical.txt
build/carbon-eval "$model" /tmp/carbon-technical.txt auto
python3 benchmarks/score.py "$model" /tmp/carbon-technical.txt
```

## Historical GGUF comparison

The remaining tables describe the earlier implementation at 1dd1c9a. Its MLX column used a different checkpoint from Carbon. The context and serving measurements below belong to that version and weight format.

Tested on a 14-core GPU with 18 GiB of unified memory and macOS 27.3. Carbon started from f4ff281 with local edits. The comparison used llama.cpp 2d69dd6, MLX 0.32.5 and MLX-LM 0.32.2. All models used a 151,936-entry vocabulary.

### Throughput in tokens per second

| Engine and weights | Prefill 512 | Decode 1 | Decode 8 | Decode 32 |
|---|---:|---:|---:|---:|
| Carbon before, GGUF requantized | 1,003.2 | 98.3 | 293.7 | 762.0 |
| Carbon after, GGUF requantized | 1,008.1 | 101.2 | 286.2 | 751.6 |
| Carbon after, FP16 quantized once | 990.4 | 98.2 | 289.2 | 761.4 |
| Carbon after, native GGUF | 751.7 | 75.2 | 253.4 | 520.5 |
| llama.cpp, same GGUF | 1,415.8 | 106.9 | 560.3 | 726.1 |
| MLX-LM, 4-bit group 64 | 1,400.0 | 114.8 | 774.4 | 934.0 |

The native GGUF path was closest to llama.cpp on the short text test and slower on all four throughput measures. For higher Carbon throughput, the FP16 source quantized once to Q4_G32 sustained about 98 tokens/s at batch 1 and 761 at batch 32. Its peak process RSS reached 4,392 MiB during the speed test, including model loading. The native GGUF run peaked at 2,226 MiB. Carbon keeps mixed-format fused projections in FP16 and uses untracked Metal resources only for immutable weights. Writable activations and KV pages retain automatic synchronization.

Each rate averages three warmed trials. The decode columns show total throughput at each batch size. Carbon runs greedy generation with fixed batches and seeded random in-vocabulary prompt IDs. It processes up to 512 prompt tokens per step. Its decode timer covers 128 additional one-token forwards after a 512-token prompt at batch 1, or 64 after a 64-token prompt at batches 8 and 32. The timer excludes loading, warmup, tuning and prompt processing.

MLX-LM uses its benchmark scheduler. llama-bench times prefill separately from decode at depth 512. llama-batched-bench runs independent prompts. Each benchmark uses its own input IDs, sampling and timing conventions. Only Carbon and llama.cpp share identical GGUF bytes. MLX uses the same model family in a different 4-bit format. The prior Carbon binary used the initial working tree linked with the evaluation harness.

### Text quality

| Engine and weights | Perplexity | Top prediction matches with llama.cpp |
|---|---:|---:|
| Carbon before, GGUF requantized | 11.6737 | 198/249 |
| Carbon after, GGUF requantized | 11.6737 | 198/249 |
| Carbon after, FP16 quantized once | 10.7926 | 191/249 |
| Carbon after, native GGUF | 10.4927 | 246/249 |
| llama.cpp, same GGUF | 10.4743 | 249/249 |
| MLX-LM, 4-bit group 64 | 10.9900 | 182/249 |
| Carbon FP16 reference | 9.9838 | 225/249 |

All tokenizers returned identical IDs on the included 250-token English sample. Perplexity scores all 249 next-token targets from raw text without BOS or a chat template, using the full vocabulary. Lower is better. This short test checks numerical behavior and gives limited evidence about quality on other tasks. The separate greedy chat check asked for Norway’s capital and Carbon answered “Oslo”.

### Technical text check

The second sample uses 1,452 tokens from the original Carbon README. It includes Markdown, numbers, code and punctuation. Both Carbon builds produced the same token IDs as llama.cpp. All three runs used the same GGUF file.

| Engine | Perplexity | Top prediction matches with llama.cpp |
|---|---:|---:|
| Carbon before | 19.07447 | 1162/1451 |
| Carbon native | 16.92989 | 1443/1451 |
| llama.cpp | 16.93354 | 1451/1451 |

Both samples are local checks. Neither establishes general task accuracy. The Metal and NEON parity tests, GGUF round trip, scheduler, prefix cache, HTTP and streaming tests all passed.

### Context and memory

| Prompt tokens | Prefill tok/s | Time to first token | Decode tok/s | Peak process RSS MiB |
|---:|---:|---:|---:|---:|
| 512 | 705.6 | 0.73 s | 75.0 | 2,226.4 |
| 2,048 | 569.2 | 3.60 s | 69.6 | 2,226.4 |
| 8,192 | 344.2 | 23.80 s | 52.0 | 2,226.4 |
| 32,704 | 151.8 | 215.47 s | 24.5 | 2,226.4 |

One native GGUF run per depth with 64 decode steps. The final run uses 32,704 prompt tokens to stay within 32,768 positions. All depths share a preallocated 896 MiB FP16 KV cache. RSS is the process high-water mark since launch, including loading. It excludes some GPU-private allocations and cannot be directly compared with MLX allocator figures. The context sweep preceded the final extension of autotuning to symmetric Q4 and input validation changes.

### Serving

The following separate scheduler run used the native model. Decode estimates can overlap prefill when requests arrive at different times. The end-to-end rates include prompt processing. The loopback test uses eight concurrent clients with 8-token prompts and 64 output tokens each.

```text
[1] Prompt Prefill (512 tokens)      :    698.6 tok/s  (TTFT: 732.94 ms)
[2] Prefix Cache Hit (512/520 cached): TTFT 743.60 ms -> 83.98 ms (8.9x faster, 512 tokens reused)
[3] Continuous Batching Decode Throughput Scaling (prompt=64, gen=64 tokens/req):
    Concurrency | Est. decode t/s  | End-to-End t/s   | Est. per stream
    C = 1       |         74.5 t/s |         68.1 t/s |        74.5 t/s
    C = 2       |        127.4 t/s |        105.8 t/s |        63.7 t/s
    C = 4       |        193.5 t/s |        148.5 t/s |        48.4 t/s
    C = 8       |        277.9 t/s |        199.7 t/s |        34.7 t/s
    C = 16      |        377.6 t/s |        251.4 t/s |        23.6 t/s
    C = 32      |        515.6 t/s |        303.5 t/s |        16.1 t/s
[4] End-to-End HTTP/1.1 SSE Streaming (8 concurrent TCP clients): 263.6 tok/s (512 completion tokens in 1942.1 ms)
```
