# Qwen2.5-1.5B-Instruct on Apple M3 Pro

## Chat and cache regression checks (2026-12-18)

The final affine Q4 chat run with seven draft tokens returned the same decoded text as standard decoding on all 43 requests. It completed every stream, including eight simultaneous questions sharing a long prefix. In the cargo manifest, the model found a code in the middle of a 6,106-token prompt, followed a change from MARBLE to VIOLET and returned to MARBLE when the original prompt came back. A separate test with this repository's manual and benchmark notes answered all eight factual questions, including two edits in the middle of roughly 10,650 tokens.

The original draft run repeated three paragraphs of a story. The current matcher uses only the input prompt and requires 12 matching tokens. In the final run the story ended normally and the coding prompt produced three distinct examples. An isolated rerun of the 128-token passage-copy task averaged 94.29 tokens/s without drafting and 228.81 with drafting, with identical text across modes. The copy speed table below predates the stricter match and the Qwen template fix.

The checks look for repeated sentences and adjacent loops, expected facts, invalid streaming events, stop-string leakage and response limits. They do not establish general correctness. The model sometimes added words despite a one-word instruction. Both API modes missed the same emoji-only copying request, as did MLX-LM. A separate mixed text and emoji request returned valid UTF-8 in both modes. GGUF repeated a Norwegian sentence under greedy decoding. Three sampled runs avoided the duplicate but still produced poor Norwegian.

**KV eviction.** In a 28 MiB FP16 pool with 64 pages, an 801-token prompt initially reused 800 tokens. An unrelated 385-token prompt needed 25 pages, evicting 11 cached pages. After that request, the original build reused zero tokens. Releasing pages in reverse kept all 39 surviving pages reachable, for 624 reused tokens. The unit test also forces six successive evictions and checks the surviving prefix length at each step.

```bash
make -j6
build/carbon-test
affine=models/qwen2.5-1.5b-instruct-mlx-4bit
python3 -B benchmarks/serving.py "$affine" --pressure
python3 -B benchmarks/chat_behavior.py "$affine" >build/chat-base.jsonl
python3 -B benchmarks/chat_behavior.py "$affine" --draft >build/chat-draft.jsonl
python3 -B benchmarks/chat_behavior.py "$affine" --draft --q8 >build/chat-q8.jsonl
python3 -B benchmarks/chat_behavior.py models/qwen2.5-1.5b-instruct-q4_k_m.gguf --draft >build/chat-gguf.jsonl
```

Each JSON line contains a named case, its answer, token counts and any flags. Compare by name because concurrent responses can arrive in different orders. Transport failures make the script exit unsuccessfully. Review `miss` and `loop` flags separately for model quality.

## Serving and decode checks (2026-12-18)

Carbon's standard single-stream benchmark ran with FP16 KV, GPU token feedback and no draft tokens. All three engines used the same M3 Pro and Qwen2.5-1.5B-Instruct. Each pair shared the same model file or directory. The GGUF and Safetensors rows have different quantization.

| Decode tokens/s | Carbon | Reference | Difference |
|---|---:|---:|---:|
| GGUF Q4_K_M vs llama.cpp | 91.59 | 86.77 | +5.6% |
| Affine Q4 vs MLX-LM | 109.94 | 106.14 | +3.6% |

Each mean covers six warmed trials with 512 prompt tokens and 128 generation steps. We ran three trials per process in the order Carbon GGUF, llama-bench, Carbon affine, MLX-LM, then reversed that order. Use the single-stream commands below with three trials for both pairs. The tools generate their own prompt IDs and differ in timing conventions. The lead over MLX was smaller in the previous run below. These measurements do not establish a general lead across models or hardware.

### Prompt lookup through the chat API

| Carbon workload | Ordinary decode, tokens/s | Seven draft tokens, tokens/s | Accepted / proposed |
|---|---:|---:|---:|
| Copy a passage, affine | 100.15 | 394.72 | 392 / 392 |
| Write a Python interval merger, affine | 111.58 | 112.30 | 8 / 28 |
| Copy a passage, GGUF | 92.11 | 296.08 | 400 / 400 |

Each process ran one warmup and three timed 128-token responses on loopback with prefix caching disabled. Counts include warmup and refer to one process. Affine rates average two processes per setting, reversing order on the second run. The two ordinary affine copy means were 89.56 and 110.73, and the draft means were 399.63 and 389.81. GGUF ran once per setting. We compared the decoded text with and without drafting and it matched for each row. The copy prompt measures a favorable case. New code had few reusable spans. No draft model was loaded.

### Two concurrent requests

A second client submitted a 1,024-token prompt after the first client received five of 64 tokens. The table shows medians of three trials after warmup on affine Q4. A cap applies to the total prompt work per mixed step. With one active decoder, 127 prompt tokens fill 128 rows. The 64-token cap creates 65 rows, requiring another tile for many projections.

| Mixed prefill cap | Longest gap in existing stream | New request time to first token |
|---|---:|---:|
| Uncapped | 412 ms | 826 ms |
| 255 | 206 ms | 818 ms |
| 127 | 105 ms | 830 ms |
| 63 | 60 ms | 943 ms |
| 64 (separate run) | 101 ms | 1,546 ms |

### Prefix reuse after restart

One affine Q4 startup per mode with a 1,507-token completion prompt gave the following times. Startup includes model loading and polling for readiness at 50 ms intervals. Both warm paths reused 1,488 tokens and produced identical 16-token responses. Restoration checks the entire loaded model and snapshot, so short prompts may cost more to restore than to recompute.

| Startup mode | Ready | First token after request | Approximate sum |
|---|---:|---:|---:|
| Cold | 326 ms | 1,247 ms | 1,574 ms |
| Create snapshot | 1,906 ms | 42 ms | 1,947 ms |
| Restore snapshot | 646 ms | 60 ms | 706 ms |

### Cache precision and tuning

For 4,096 tokens, Q8 KV reduced the page pool from 112 to 63 MiB plus 0.5 MiB of staging at 512 batch tokens. Three warmed affine trials averaged 110.01 tokens/s with FP16 KV and 107.75 with Q8. On 249 teacher-forced targets from `tests/sample.txt`, perplexity changed from 10.984 to 11.124 for affine and from 10.493 to 10.479 for GGUF. A larger corpus would be needed to assess quality generally.

The optional short-batch tile tuner tried one, two and four SIMD partitions per projection. Two three-trial processes per setting in off/on/on/off order averaged 107.35 tokens/s with fixed splits and 101.43 with tuning, excluding first-use overhead. Both tuning and Q8 KV remain opt-in.

```bash
make -j6
build/carbon-test
affine=models/qwen2.5-1.5b-instruct-mlx-4bit
gguf=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
for n in 0 7; do
  python3 benchmarks/stream.py "$affine" --draft-tokens "$n"
  for model in "$affine" "$gguf"; do
    python3 benchmarks/stream.py "$model" --draft-tokens "$n" \
      --prompt "Repeat this text exactly without any introduction: $(cat tests/sample.txt)"
  done
done
python3 benchmarks/serving.py "$affine"
for q in 0 1; do
  CARBON_KV_Q8=$q build/carbon-eval "$affine" single auto 3
  for model in "$affine" "$gguf"; do
    CARBON_KV_Q8=$q build/carbon-eval "$model" tests/sample.txt auto
  done
done
for tune in 0 1 1 0; do
  CARBON_TUNE_TILES=$tune CARBON_TRACE_TUNING=1 build/carbon-eval "$affine" single auto 3
done
```

## Single-stream results after GPU token feedback

Carbon now queues one greedy decode step ahead within the current KV page. The GPU feeds the selected token directly into the next step while the CPU streams the previous result. For mixed GGUF projections, storing Q4_K query and key weights separately from Q6_K value weights reduced the resident weight allocation from 1,118.9 to 1,059.9 MiB.

| Same checkpoint, aggregate decode tokens/s | Carbon | Reference | Carbon change |
|---|---:|---:|---:|
| GGUF Q4_K_M vs llama.cpp | 91.45 | 87.52 | +4.5% |
| Affine Q4 Safetensors vs MLX-LM | 112.79 | 111.85 | +0.8% |

Each pair ran in both orders on the M3 Pro with 512 prompt tokens and 128 generation steps. GGUF used two runs of five warmed trials each. Carbon averaged 90.94 and 91.96, llama.cpp 85.78 and 89.26. Safetensors used two runs of three trials each. Carbon averaged 112.76 and 112.82, MLX-LM 112.33 and 111.38. The MLX margin is within normal variation. The results apply to this checkpoint and machine. Carbon uses seeded token IDs. The other tools use their own prompts and timing conventions.

A separate three-trial Carbon speed sweep measured the following aggregate rates. The single-stream numbers differ from the paired runs above. The earlier table below records the preceding implementation.

| Checkpoint | Prefill 512 | Decode 1 | Decode 8 | Decode 32 |
|---|---:|---:|---:|---:|
| GGUF Q4_K_M | 1,276.2 | 90.3 | 476.5 | 823.4 |
| Affine Q4 | 1,342.3 | 107.3 | 782.3 | 960.4 |

**Streaming chat.** For a coding prompt asking for a Python interval merger, the affine model returned the same 128-token prefix through the local SSE API before and after GPU feedback. Decode increased from 101.83 to 112.84 tokens/s. Mean time to first token was 28.6 and 28.5 ms respectively. The test excluded model loading, disabled prefix caching and averaged three trials after warmup. The test measures delivery speed. It does not run the generated code.

**Validation.** GGUF teacher-forced predictions and reported perplexity remained unchanged on both passages below. The tests also compare synchronous and pipelined greedy IDs across noncontiguous KV pages, override an input token and switch batches during lookahead.

```bash
make -j6
gguf=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
affine=models/qwen2.5-1.5b-instruct-mlx-4bit
build/carbon-eval "$gguf" single auto 5
llama-bench -m "$gguf" -p 0 -n 128 -d 512 -fa 1 -r 5
build/carbon-eval "$affine" single auto 3
python3 -m mlx_lm.benchmark --model "$affine" -p 512 -g 128 -b 1 -n 3
# Repeat each pair in reverse order.
python3 benchmarks/stream.py "$affine"
```

## Earlier Metal inference and sampling measurements (2026-12-18)

On this M3 Pro, the biggest gain came from processing several tokens together. With the same Q4_K_M checkpoint, Carbon cut average time to first token for a 512-token prompt from 646 to 397 ms. It also processed 90% more generated tokens per second at batch 8 and 67% more at batch 32. This measurement preceded GPU token feedback and separate V projection.

| Engine and checkpoint | Prefill 512 | Decode 1 | Decode 8 | Decode 32 |
|---|---:|---:|---:|---:|
| Carbon bf493e5, GGUF Q4_K_M | 793.1 | 73.0 | 247.1 | 506.3 |
| Carbon updated, same GGUF | 1,288.5 | 83.4 | 468.9 | 844.6 |
| llama.cpp 7b923e60a, same GGUF | 1,180.1 | 87.6 | 481.2 | 647.6 |
| Carbon updated, MLX affine Q4 | 1,346.1 | 100.0 | 781.3 | 978.2 |
| MLX fixed, same affine Q4 | 1,255.9 | 87.6 | 622.5 | 872.3 |
| MLX-LM standard, same affine Q4 | 1,225.5 | 108.4 | 671.5 | 813.0 |

All rates are tokens/s, averaged over three trials on the same machine, with engines run sequentially. Decode is aggregate across the batch. Single-stream tests use 512 prompt tokens and 128 generation steps. Batches 8 and 32 use 64 prompt tokens and 64 generation steps per sequence. The two weight files differ in quantization. Compare engines within each group.

- Carbon and MLX fixed synchronize every step and use matching prompt IDs and greedy feedback. MLX-LM 0.32.2 with MLX 0.32.5 also ran its own benchmark with its usual scheduler.
- llama-bench measures prompt processing and generation separately, starting generation at depth 512. llama-batched-bench uses independent prompts. Both use Metal flash attention and their own timing and token conventions. A separate earlier llama.cpp run gave 1,183, 87, 478 and 647 tokens/s.
- The new kernels read Q4_K and Q6_K directly into SIMD matrix fragments. They avoid staging unpacked tiles in threadgroup memory and synchronizing on each 32-weight step. Single-row kernels now consume 32 weights per lane, sharing input sums for Q4_K and unpacking the high bits of four groups together for Q6_K. Two additional three-trial single-stream checks averaged 83.8 tokens/s combined. The MLX and llama.cpp reference runs preceded the final Carbon changes. The comparison does not isolate thermal or autotuning variation.

### The 16-request slowdown

A separate test isolated the effect of using a 16-row Metal kernel for 9–16 inputs. The old dispatch used a 32-row tile even when only 16 rows were needed. Both builds in this test already had the multi-row GGUF changes. Using the same speed harness with the batch list in `src/main_eval.cpp` set to `{16u}`, 64 prompt tokens and 64 decode steps per sequence, three trials averaged the following rates.

| Checkpoint | 32-row kernel | 16-row kernel | Change |
|---|---:|---:|---:|
| MLX affine Q4 | 489.0 | 845.9 | +73% |
| GGUF Q4_K_M | 427.3 | 621.9 | +46% |

At 16 concurrent requests in the scheduler, end-to-end throughput on the affine model rose from 367 to 517 tokens/s in a single run per version. This includes prompt processing. The main comparison above uses other tile sizes.

### Correctness and serving

The old and updated GGUF builds agreed on all 249 English and 1,451 technical next-token predictions. Perplexity was unchanged to five decimals (10.49336 and 16.92705). On the affine checkpoint, Carbon and MLX matched 249/249 English predictions with perplexity 10.98371 and 10.99002 respectively. These small checks cover numerical behavior only. The test suite also compares Metal and NEON logits for partial tiles, including 13 and 25 rows, and for each row of a four-request batch.

The scheduler and HTTP tests used the affine model before the sampling changes. A shared prefix of 512 tokens out of 520 reduced time to first token from 414 ms to 15 ms in one run. Eight local SSE clients received 512 completion tokens at 703 tokens/s before the 16-row change and 728 after it, with eight input tokens and 64 generated tokens each.

### Sampling on the affine checkpoint

Eight concurrent in-process requests used eight prompt tokens and 64 outputs each. Sampled requests used temperature 0.7 with seeds 42 through 49. The table averages three trials after warmup. The CPU control ran Metal inference and forced just the sampling step onto the CPU for non-greedy requests. Both versions kept greedy rows on the GPU. The earlier all-or-nothing implementation measured 645 tokens/s for the mixed batch in a separate run.

| Workload | CPU sampling, tokens/s | Metal sampling, tokens/s |
|---|---:|---:|
| Eight greedy requests (control) | 741.2 | 725.1 |
| One top-k 40, seven greedy | 683.1 | 713.6 |
| Eight top-k 40 | 451.2 | 730.4 |
| Eight temperature-only | 597.6 | 729.8 |

The main improvement is for batches of sampled requests. The greedy control varied by about 2% between runs. The sampler tests compare Metal output to CPU draws using the same logits and include tied scores and CPU-only rows.

### Reproduce the two comparisons

Run from the repository root with llama-bench and llama-batched-bench on PATH and MLX-LM installed in the Python environment. Use a fresh output directory for each run.

```bash
python3 -B benchmarks/compare_gguf.py models/qwen2.5-1.5b-instruct-q4_k_m.gguf build/gguf-run
bash benchmarks/compare.sh models/qwen2.5-1.5b-instruct-mlx-4bit build/mlx-run
build/carbon-bench --backend metal --model models/qwen2.5-1.5b-instruct-mlx-4bit --dtype auto --prompt-len 64 --gen-len 64
build/carbon-bench --backend metal --model models/qwen2.5-1.5b-instruct-mlx-4bit --sampling
```

## Earlier same-checkpoint comparison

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
