"""Summarize a compare.sh run. Fail if any trial is missing or tokenization differs."""
import re
import sys
from pathlib import Path
from statistics import mean


def fixed(path):
    rows = [dict(field.split("=") for field in line.split())
            for line in path.read_text().splitlines() if line.startswith("trial=")]
    rates = []
    for key, batch in [("prefill_tps", 1), ("decode_tps", 1), ("decode_tps", 8), ("decode_tps", 32)]:
        data = [float(row[key]) for row in rows if int(row["C"]) == batch]
        if len(data) != 3:
            raise ValueError(f"Expected three trials for batch {batch} in {path}")
        rates.append(mean(data))
    return rates


def quality(path):
    rows = path.read_text().splitlines()
    ids = next(row.split()[1:] for row in rows if row.startswith("ids "))
    predictions = next(row.split()[1:] for row in rows if row.startswith("top "))
    ppl = float(next(row.split("ppl=")[1] for row in rows if row.startswith("scored=")))
    if len(ids) < 2 or len(predictions) != len(ids) - 1:
        raise ValueError(f"Incomplete predictions in {path}")
    return ids, predictions, ppl


if __name__ == "__main__":
    root = Path(sys.argv[1])
    standard = []
    for batch in (1, 8, 32):
        log = (root / f"mlx-{batch}.log").read_text()
        result = re.search(r"Averages: prompt_tps=([\d.]+), generation_tps=([\d.]+)", log)
        if batch == 1:
            standard.append(float(result[1]))
        standard.append(float(result[2]))
    carbon = fixed(root / "carbon.log")
    mlx = fixed(root / "mlx-fixed.log")
    print("engine              prefill512  batch1  batch8  batch32")
    for label, rates in (("Carbon", carbon), ("MLX fixed", mlx), ("MLX-LM benchmark", standard)):
        print(f"{label:20s}", " ".join(f"{v:7.1f}" for v in rates))
    ids, top, ppl = quality(root / "carbon-quality.log")
    ref, gold, other = quality(root / "mlx-quality.log")
    if ids != ref:
        raise ValueError("Tokenization differs, cannot compare perplexity")
    matches = sum(a == b for a, b in zip(top, gold))
    print(f"Top-1 agreement {matches}/{len(top)}. Perplexity Carbon {ppl:.5f}, MLX {other:.5f}.")
