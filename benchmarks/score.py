"""Match carbon-eval's raw-text teacher-forced next-token scoring."""
import math
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

model, tokenizer = load(sys.argv[1])
ids = tokenizer.encode(Path(sys.argv[2]).read_text(), add_special_tokens=False)
print("ids", *ids)
x = mx.array(ids)
logits = model(x[None, :-1])[0].astype(mx.float32)
print("top", *mx.argmax(logits, axis=-1).tolist())
loss = mx.logsumexp(logits, axis=-1) - logits[mx.arange(len(ids) - 1), x[1:]]
print(f"scored={len(ids) - 1} ppl={math.exp(loss.mean().item()):.5f}")
