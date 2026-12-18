"""Compare Carbon Metal and llama.cpp on one GGUF. Run from the repo root."""
import argparse
import json
import subprocess
from pathlib import Path
from statistics import mean

from summarize import fixed


def llama_rates(root):
    rates = []
    for case, shape in [("pp", (512, 0, 0)), ("tg", (0, 128, 512))]:
        path = root / f"llama-{case}.json"
        row, = json.loads(path.read_text())
        if (row["n_prompt"], row["n_gen"], row["n_depth"]) != shape or len(row["samples_ts"]) != 3:
            raise ValueError(f"Unexpected llama-bench results in {path}")
        rates.append(row["avg_ts"])

    batches = {8: [], 32: []}
    for trial in range(1, 4):
        path = root / f"llama-batch-{trial}.log"
        lines = path.read_text().splitlines()
        # Read TG throughput by header so a new CLI layout can't silently swap columns.
        rows = [[cell.strip() for cell in line.strip("| ").split("|")]
                for line in lines if line.startswith("|")]
        header = next(row for row in rows if "S_TG t/s" in row)
        for batch, values in batches.items():
            result, = [row for row in rows if row[:3] == ["64", "64", str(batch)]]
            values.append(float(result[header.index("S_TG t/s")]))
    return rates + [mean(values) for values in batches.values()]


def run(model, root):
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-j6"], check=True)

    def record(name, *command):
        with (root / name).open("w") as out:
            subprocess.run(command, stdout=out, check=True)

    record("gguf.log", "build/carbon-eval", model, "speed", "auto", "3")
    common = ["llama-bench", "-m", model, "-fa", "1", "-r", "3", "-o", "json"]
    record("llama-pp.json", *common, "-p", "512", "-n", "0")
    record("llama-tg.json", *common, "-p", "0", "-n", "128", "-d", "512")
    for trial in range(1, 4):
        record(f"llama-batch-{trial}.log", "llama-batched-bench", "-m", model, "-c", "4096",
               "-npp", "64", "-ntg", "64", "-npl", "8,32", "-fa", "on")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    run(args.model, args.results)
    print("engine      prefill512   batch1   batch8  batch32")
    for name, rates in [("Carbon", fixed(args.results / "gguf.log")),
                        ("llama.cpp", llama_rates(args.results))]:
        print(f"{name:11s}", " ".join(f"{rate:8.1f}" for rate in rates))
