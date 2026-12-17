"""Synchronous MLX backend comparison for carbon-eval speed. Run on the same checkpoint."""
import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def measure(model, vocab_size, batch, prompt, steps, trial):
    # Match std::mt19937(42) and carbon-eval's in-vocabulary prompt distribution.
    rng = np.random.RandomState(42)
    ids = rng.randint(0, 2**32, size=(batch, prompt), dtype=np.uint32)
    tokens = mx.array(ids % min(vocab_size, 100000))
    cache = make_prompt_cache(model)
    mx.eval(tokens)
    start = time.perf_counter()
    chunk = 512 // batch
    for i in range(0, prompt, chunk):
        # Project only the last state of the final chunk, just like Carbon.
        h = model.model(tokens[:, i : i + chunk], cache=cache)
        if i + chunk >= prompt:
            scores = model.model.embed_tokens.as_linear(h[:, -1:, :])
            nxt = mx.argmax(scores, axis=-1)
            mx.eval(nxt)
        else:
            mx.eval(h)
    mid = time.perf_counter()
    for _ in range(steps):
        nxt = mx.argmax(model(nxt, cache=cache), axis=-1)
        mx.eval(nxt)
    end = time.perf_counter()
    if trial:
        print(f"trial={trial} C={batch} pp={prompt} tg={steps} "
              f"prefill_tps={batch * prompt / (mid-start):.3f} "
              f"decode_tps={batch * steps / (end-mid):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    model, _, config = load(args.model, return_config=True)
    if config["model_type"] != "qwen2" or not config["tie_word_embeddings"]:
        raise ValueError("This benchmark expects Qwen2 with tied embeddings")
    for batch, prompt, steps in [(1, 512, 128), (8, 64, 64), (32, 64, 64)]:
        measure(model, config["vocab_size"], batch, prompt, steps, 0)
        for trial in range(1, args.trials + 1):
            measure(model, config["vocab_size"], batch, prompt, steps, trial)
