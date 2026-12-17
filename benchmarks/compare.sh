#!/bin/bash
# Run from the repository root with mlx-lm and numpy installed in PYTHON.
set -eu
model=${1:?usage: bash benchmarks/compare.sh MODEL_DIR [RESULTS_DIR]}
dest=${2:-$(mktemp -d)}
python=${PYTHON:-python3}
mkdir -p "$dest"
echo "Writing results to $dest"
make -j6
build/carbon-test > "$dest/test.log" 2>&1
for shape in "512 128 1" "64 64 8" "64 64 32"; do
    read -r pp tg batch <<< "$shape"
    "$python" -m mlx_lm.benchmark --model "$model" -p "$pp" -g "$tg" -b "$batch" -n 3 \
        > "$dest/mlx-$batch.log" 2>&1
    tail -1 "$dest/mlx-$batch.log"
done
"$python" benchmarks/mlx_fixed.py "$model" > "$dest/mlx-fixed.log"
build/carbon-eval "$model" speed auto 3 > "$dest/carbon.log"
build/carbon-eval "$model" tests/sample.txt auto > "$dest/carbon-quality.log"
"$python" benchmarks/score.py "$model" tests/sample.txt > "$dest/mlx-quality.log"
"$python" benchmarks/summarize.py "$dest"
