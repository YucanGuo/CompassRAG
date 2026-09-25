#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_NAME="${LLM_NAME:-Llama-3.3-70B-Instruct}"
EMBEDDING_NAME="${EMBEDDING_NAME:-nvidia/NV-Embed-v2}"
WORKERS="${WORKERS:-16}"
FRONTIER_LAMBDA="${FRONTIER_LAMBDA:-2.0}"
LOG_LEVEL="${LOG_LEVEL:-ERROR}"

datasets=(musique 2wikimultihopqa hotpotqa)
folding_levels=(weak medium heavy)

for folding_level in "${folding_levels[@]}"; do
    for dataset in "${datasets[@]}"; do
        "$PYTHON_BIN" compassrag_main.py \
            --dataset "$dataset" \
            --folding-level "$folding_level" \
            --llm-base-url "$LLM_BASE_URL" \
            --llm-name "$LLM_NAME" \
            --embedding-name "$EMBEDDING_NAME" \
            --frontier-lambda "$FRONTIER_LAMBDA" \
            --workers "$WORKERS" \
            --log-level "$LOG_LEVEL"
    done
done
