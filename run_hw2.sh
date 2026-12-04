#!/usr/bin/env bash
set -euo pipefail

python_bin=${1:-python}
sweeps=nanolm/configs/sweeps
results=outputs/nanolm/sweeps
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/outputs/nanolm/.matplotlib}"

for study in hw2_tokenizers hw2_tokenizer_fix hw2_recipe hw2_scaling hw2_more_tokens; do
    "$python_bin" -m nanolm.sweep --sweep "$sweeps/$study.yaml"
done

"$python_bin" -m nanolm.hw2_report \
    "$results/hw2_tokenizers" "$results/hw2_tokenizer_fix" \
    "$results/hw2_recipe" "$results/hw2_scaling" "$results/hw2_more_tokens"
"$python_bin" -m nanolm.analyze "$results/hw2_recipe" --baseline textbook_gpt --metric val_bpb
