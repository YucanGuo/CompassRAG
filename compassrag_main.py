"""Run CompassRAG on the QA benchmarks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import string
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

COMPASSRAG_SETTINGS = {
    "max_turns": 5,
    "passages_per_retrieval": 5,
    "initial_retrieval": True,
    "dynamic_evidence_graph": True,
    "query_aware_relation_graph": True,
    "adaptive_synonymy_weights": True,
    "frontier_rerank_pool": 10,
    "linking_top_k": 5,
    "ppr_damping": 0.5,
    "passage_node_weight": 0.05,
    "synonymy_edge_threshold": 0.8,
    "observation_openie_triples": False,
}


def normalize_answer(answer: str) -> str:
    """Apply the standard multi-hop QA normalization used for EM and F1."""
    lowered = answer.lower()
    without_punctuation = "".join(
        character for character in lowered if character not in string.punctuation
    )
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CompassRAG on a bundled benchmark."
    )
    parser.add_argument(
        "--dataset",
        choices=("musique", "2wikimultihopqa", "hotpotqa", "sample"),
        default="musique",
        help="Bundled dataset to evaluate.",
    )
    parser.add_argument(
        "--folding-level",
        choices=("weak", "medium", "heavy"),
        default="heavy",
        help="Memory-folding strategy used during multi-turn reasoning.",
    )
    parser.add_argument(
        "--frontier-lambda",
        type=float,
        default=2.0,
        help="DEG-frontier reranking coefficient λ.",
    )
    parser.add_argument(
        "--llm-base-url",
        default=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
        help="OpenAI-compatible reasoning/OpenIE endpoint.",
    )
    parser.add_argument(
        "--llm-name",
        default=os.getenv("LLM_NAME", "Llama-3.3-70B-Instruct"),
        help="Model name served by the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--embedding-name",
        default=os.getenv("EMBEDDING_NAME", "nvidia/NV-Embed-v2"),
        help="Local Hugging Face path or model identifier for NV-Embed-v2.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory containing <dataset>.json and <dataset>_corpus.json.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "artifacts",
        help="Directory for OpenIE, embeddings, graph indexes, and caches.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help=(
            "Result JSON path (default: "
            "results/<dataset>_<folding>_lambda<λ>.json)."
        ),
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=None,
        help="Run only the first N questions; omit for the full benchmark.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel reasoning workers. GPU retrieval remains serialized.",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild graph structures while reusing matching embeddings.",
    )
    parser.add_argument(
        "--rebuild-openie",
        action="store_true",
        help="Rebuild OpenIE output and downstream graph structures.",
    )
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        help="Disable the SQLite LLM cache.",
    )
    parser.add_argument(
        "--log-level",
        type=lambda value: value.upper(),
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default=os.getenv("COMPASSRAG_LOG_LEVEL", "ERROR").upper(),
        help=(
            "Console log level. The default shows only errors so the question "
            "progress bar remains readable."
        ),
    )
    args = parser.parse_args()
    if args.num_questions is not None and args.num_questions < 1:
        parser.error("--num-questions must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.frontier_lambda < 0:
        parser.error("--frontier-lambda must be non-negative")
    return args


def get_gold_docs(samples: list, dataset_name: str) -> List[List[str]]:
    gold_docs: List[List[str]] = []
    for sample in samples:
        if "supporting_facts" in sample:
            gold_titles = {item[0] for item in sample["supporting_facts"]}
            contexts = [item for item in sample["context"] if item[0] in gold_titles]
            separator = "" if dataset_name.startswith("hotpotqa") else " "
            docs = [title + "\n" + separator.join(sentences)
                    for title, sentences in contexts]
        elif "contexts" in sample:
            docs = [item["title"] + "\n" + item["text"]
                    for item in sample["contexts"] if item["is_supporting"]]
        else:
            docs = [p["title"] + "\n" + p.get("text", p.get("paragraph_text", ""))
                    for p in sample.get("paragraphs", [])
                    if p.get("is_supporting", True)]
        gold_docs.append(list(dict.fromkeys(docs)))
    return gold_docs


def get_gold_answers(samples: list) -> List[List[str]]:
    gold_answers: List[List[str]] = []
    for sample in samples:
        answer = (sample.get("answer") or sample.get("gold_ans")
                  or sample.get("reference") or sample.get("obj"))
        if answer is None:
            raise ValueError(f"No answer found in sample fields: {list(sample)}")
        answers = [answer] if isinstance(answer, str) else list(answer)
        answers.extend(sample.get("answer_aliases", []))
        gold_answers.append(list(dict.fromkeys(answers)))
    return gold_answers


def _compute_f1(gold: str, predicted: str) -> float:
    gold_tokens = normalize_answer(gold).split()
    predicted_tokens = normalize_answer(predicted).split()
    overlap = Counter(predicted_tokens) & Counter(gold_tokens)
    shared = sum(overlap.values())
    if shared == 0:
        return 0.0
    precision = shared / len(predicted_tokens)
    recall = shared / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_qa(predictions: List[str], gold_answers: List[List[str]]) -> tuple[Dict, List[Dict]]:
    per_example = []
    for prediction, accepted in zip(predictions, gold_answers):
        em = max(float(normalize_answer(gold) == normalize_answer(prediction))
                 for gold in accepted)
        f1 = max(_compute_f1(gold, prediction) for gold in accepted)
        per_example.append({"ExactMatch": em, "F1": f1})
    count = len(per_example)
    pooled = {
        "ExactMatch": round(sum(item["ExactMatch"] for item in per_example) / count, 4)
        if count else 0.0,
        "F1": round(sum(item["F1"] for item in per_example) / count, 4)
        if count else 0.0,
    }
    return pooled, per_example


def evaluate_recall(retrieved_docs: List[List[str]], gold_docs: List[List[str]]) -> tuple[Dict, List[Dict]]:
    cutoffs = (2, 5, 10, 20)
    per_example = []
    for retrieved, gold in zip(retrieved_docs, gold_docs):
        unique_gold = set(gold)
        per_example.append({
            f"Recall@{cutoff}": (len(set(retrieved[:cutoff]) & unique_gold) / len(unique_gold)
                                  if unique_gold else 0.0)
            for cutoff in cutoffs
        })
    count = len(per_example)
    pooled = {
        f"Recall@{cutoff}": round(
            sum(item[f"Recall@{cutoff}"] for item in per_example) / count, 4
        ) if count else 0.0
        for cutoff in cutoffs
    }
    return pooled, per_example


def load_dataset(data_dir: Path, dataset: str, limit: int | None) -> tuple[list, list]:
    sample_path = data_dir / f"{dataset}.json"
    corpus_path = data_dir / f"{dataset}_corpus.json"
    missing = [path for path in (sample_path, corpus_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing bundled dataset file(s): " + ", ".join(map(str, missing)))
    with sample_path.open(encoding="utf-8") as handle:
        samples = json.load(handle)
    with corpus_path.open(encoding="utf-8") as handle:
        corpus = json.load(handle)
    if limit is not None:
        samples = samples[:limit]
    return samples, corpus


def main() -> None:
    args = parse_args()

    # Import the model stack only for an actual run so --help remains usable
    # before heavyweight CUDA dependencies are installed.
    from compassrag import CompassRAGAgent
    from compassrag.relation_graph import RelationGraph
    from compassrag.retriever import CompassRetriever
    from compassrag.utils.config_utils import BaseConfig

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    logger = logging.getLogger("compassrag")

    samples, corpus = load_dataset(args.data_dir.resolve(), args.dataset, args.num_questions)
    documents = [item["title"] + "\n" + item["text"] for item in corpus]
    questions = [sample["question"] for sample in samples]
    gold_answers = get_gold_answers(samples)
    gold_docs = get_gold_docs(samples, args.dataset)

    dataset_work_dir = args.work_dir.resolve() / args.dataset
    dataset_work_dir.mkdir(parents=True, exist_ok=True)
    rebuild_graph = args.rebuild_index or args.rebuild_openie
    config = BaseConfig(
        save_dir=str(dataset_work_dir),
        llm_base_url=args.llm_base_url,
        llm_name=args.llm_name,
        embedding_model_name=args.embedding_name,
        force_index_from_scratch=rebuild_graph,
        force_openie_from_scratch=args.rebuild_openie,
        rerank_dspy_file_path=str(
            ROOT / "src/compassrag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json"
        ),
        linking_top_k=COMPASSRAG_SETTINGS["linking_top_k"],
        damping=COMPASSRAG_SETTINGS["ppr_damping"],
        passage_node_weight=COMPASSRAG_SETTINGS["passage_node_weight"],
        synonymy_edge_sim_threshold=COMPASSRAG_SETTINGS["synonymy_edge_threshold"],
        embedding_batch_size=8,
        max_new_tokens=2048,
        temperature=0,
        use_cache=not args.disable_cache,
    )

    logger.info("Initializing the CompassRAG index")
    retriever = CompassRetriever(global_config=config)
    retriever.index(documents)
    if not retriever.ready_to_retrieve:
        retriever.prepare_retrieval_objects()

    logger.info("Building the shared query-aware relation graph")
    if rebuild_graph:
        relation_graph_cache = Path(retriever.working_dir) / "relation_graph.pickle"
        relation_graph_cache.unlink(missing_ok=True)
    relation_graph = RelationGraph(retriever)
    retrieval_lock = threading.Lock() if args.workers > 1 else None

    def make_agent() -> CompassRAGAgent:
        return CompassRAGAgent(
            retriever=retriever,
            llm_model=retriever.llm_model,
            folding_level=args.folding_level,
            frontier_lambda=args.frontier_lambda,
            shared_relation_graph=relation_graph,
            retrieval_lock=retrieval_lock,
        )

    results: List[dict | None] = [None] * len(questions)
    predictions = [""] * len(questions)
    all_retrieved_docs: List[List[str]] = [[] for _ in questions]

    def record_result(index: int, result) -> None:
        predictions[index] = result.answer
        all_retrieved_docs[index] = result.all_retrieved_docs
        results[index] = result.to_dict()

    if args.workers == 1:
        agent = make_agent()
        for index, question in enumerate(tqdm(questions, desc="CompassRAG")):
            try:
                record_result(index, agent.run(question))
            except Exception as exc:  # Continue after an isolated sample failure.
                logger.exception("Question %d failed", index)
                results[index] = {"question": question, "answer": "", "error": str(exc)}
    else:
        agents = [make_agent() for _ in range(args.workers)]

        def run_one(index: int, question: str):
            return index, agents[index % args.workers].run(question)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(run_one, index, question): index
                for index, question in enumerate(questions)
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="CompassRAG"):
                index = futures[future]
                try:
                    _, result = future.result()
                    record_result(index, result)
                except Exception as exc:
                    logger.exception("Question %d failed", index)
                    results[index] = {
                        "question": questions[index], "answer": "", "error": str(exc)
                    }

    qa_pooled, qa_per_example = evaluate_qa(predictions, gold_answers)
    recall_pooled, recall_per_example = evaluate_recall(all_retrieved_docs, gold_docs)
    for index, entry in enumerate(results):
        assert entry is not None
        entry["gold_answers"] = gold_answers[index]
        entry["gold_docs"] = gold_docs[index]
        entry["metrics"] = {**qa_per_example[index], **recall_per_example[index]}

    output_file = args.output_file
    if output_file is None:
        output_file = (
            ROOT
            / "results"
            / f"{args.dataset}_{args.folding_level}_lambda{args.frontier_lambda:g}.json"
        )
    elif not output_file.is_absolute():
        output_file = Path.cwd() / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": "CompassRAG",
        "evaluation": {**qa_pooled, **recall_pooled},
        "config": {
            "dataset": args.dataset,
            "llm_name": args.llm_name,
            "embedding_name": args.embedding_name,
            "folding_level": args.folding_level,
            "frontier_lambda": args.frontier_lambda,
            "num_questions": len(questions),
            **COMPASSRAG_SETTINGS,
        },
        "results": results,
    }
    with output_file.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    logger.info("Evaluation: %s", payload["evaluation"])
    logger.info("Results saved to %s", output_file)


if __name__ == "__main__":
    main()
