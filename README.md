# 🧭 CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval

This repository contains the code for the paper "CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval". CompassRAG maintains a Dynamic Evidence Graph (DEG) as an explicit, source-aware working memory, while its query-aware relation graph conditions propagation on the evolving retrieval objective, allowing the retriever to prioritize edges that are relevant to the evidence currently being sought.

## ✨ Highlights

- **Dynamic evidence memory:** Records useful facts as source-linked triples across reasoning turns.
- **Query-aware retrieval:** Adjusts graph propagation to the current information need and reranks passages near the latest evidence.
- **Memory folding:** Compresses previous observations at three levels (`weak`, `medium`, and `heavy`) while retaining evidence in the DEG.

## 🚀 Quick Start

Create a Conda environment and install the dependencies:

```bash
conda create -n compassrag python=3.10 -y
conda activate compassrag
pip install -r requirements.txt
```

### 1️⃣ Test on One Dataset

Start an OpenAI-compatible LLM service separately, then configure the following values according to your local environment:

- `LLM_BASE_URL`: Base URL of the LLM service, for example `http://localhost:8000/v1`.
- `LLM_NAME`: Model name exposed by the service, for example `Llama-3.3-70B-Instruct`.
- `EMBEDDING_NAME`: Local path or Hugging Face identifier of `NV-Embed-v2`.
- `CUDA_VISIBLE_DEVICES`: GPU or GPUs used by the embedding model, for example `0`.
- `WORKERS`: Number of parallel reasoning workers. A larger value may improve throughput but requires more GPU memory and server capacity.
- `FRONTIER_LAMBDA`: DEG-frontier reranking coefficient. The paper configuration uses `2.0`.
- `OPENAI_API_KEY`: API key required by the endpoint. For a local server, `EMPTY` is commonly sufficient.
- `DATASET`: Dataset to evaluate: `musique`, `2wikimultihopqa`, or `hotpotqa`.
- `FOLDING_LEVEL`: Memory folding strategy: `weak`, `medium`, or `heavy`.

Set the values for your environment and dataset, then run:

```bash
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_NAME=Llama-3.3-70B-Instruct
export EMBEDDING_NAME=/path/to/NV-Embed-v2
export CUDA_VISIBLE_DEVICES=0
export WORKERS=16
export FRONTIER_LAMBDA=2.0
export OPENAI_API_KEY=EMPTY
export DATASET="your_dataset"
export FOLDING_LEVEL="your_folding_level"

python compassrag_main.py \
  --dataset "$DATASET" \
  --folding-level "$FOLDING_LEVEL" \
  --frontier-lambda "$FRONTIER_LAMBDA" \
  --llm-base-url "$LLM_BASE_URL" \
  --llm-name "$LLM_NAME" \
  --embedding-name "$EMBEDDING_NAME" \
  --workers "$WORKERS" \
  --log-level "$LOG_LEVEL"
```

Optional command-line parameters:

- `--num-questions`: Evaluate only the first `N` questions for a short check.
- `--data-dir`: Directory containing `<dataset>.json` and `<dataset>_corpus.json`.
- `--work-dir`: Directory for reusable indexes, graph files, embeddings, and LLM cache. It defaults to `artifacts/`.
- `--output-file`: Path for the result JSON file. Otherwise, results are written under `results/`.
- `--disable-cache`: Disable the SQLite LLM response cache; caching is enabled by default.
- `--rebuild-index`: Rebuild graph structures while reusing compatible embeddings.
- `--rebuild-openie`: Re-run OpenIE and rebuild downstream graph structures.

### 2️⃣ Test All Datasets and Folding Strategies

Run the following command to evaluate the three datasets with all three folding strategies:

```bash
bash run_compassrag.sh
```

The script runs all nine combinations of `musique`, `2wikimultihopqa`, and `hotpotqa` with `weak`, `medium`, and `heavy`. Configure its local environment variables before running if the default values do not match your setup.

## 📁 Directory Structure

```text
compassrag/
├── compassrag_main.py              # Indexing, inference, and evaluation
├── run_compassrag.sh               # Three datasets × three folding strategies
├── requirements.txt                # Python dependencies
├── README.md
├── data/
│   ├── musique.json
│   ├── musique_corpus.json
│   ├── 2wikimultihopqa.json
│   ├── 2wikimultihopqa_corpus.json
│   ├── hotpotqa.json
│   └── hotpotqa_corpus.json
└── src/compassrag/
    ├── agent.py                    # Multi-turn CompassRAG loop
    ├── reasoner.py                 # DEG updates, search, and memory folding
    ├── evidence_graph.py           # Source-grounded dynamic evidence memory
    ├── relation_graph.py           # Query-aware relation graph
    ├── retriever.py                # Indexing and graph retrieval
    ├── embedding_model/            # NV-Embed-v2 backend
    ├── information_extraction/     # OpenIE pipeline
    ├── llm/                        # OpenAI-compatible LLM client and cache
    └── prompts/                    # OpenIE and retrieval prompts
```

## 🙏 Acknowledgment

We would like to thank the [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) teams for their open-source work.
