"""CompassRAG multi-turn agent.

CompassRAG starts from question-guided retrieval and iteratively combines
Dynamic Evidence Graph (DEG) updates, query-aware relation-graph PPR,
DEG-frontier reranking, and memory folding.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import numpy as np

from .evidence_graph import DynamicEvidenceGraph, EdgeType, NodeType
from .reasoner import Observation, Reasoner, ReasonerOutput


logger = logging.getLogger(__name__)


@dataclass
class TurnRecord:
    """Complete record of one CompassRAG turn."""

    turn: int
    reasoner_output: Optional[ReasonerOutput] = None
    observation: Optional[Observation] = None
    cited_doc_ids: Set[str] = field(default_factory=set)
    deg_summary_after: str = ""
    observation_folded: str = ""

    def to_dict(self) -> Dict[str, Any]:
        output: Dict[str, Any] = {"turn": self.turn}
        if self.reasoner_output is not None:
            reasoner_output = self.reasoner_output
            output["raw_output"] = reasoner_output.raw_response
            output["think"] = reasoner_output.think
            if reasoner_output.evidence_updates:
                output["evidence_updates"] = reasoner_output.evidence_updates
            if reasoner_output.search_query:
                output["search"] = reasoner_output.search_query
            if reasoner_output.has_answer:
                output["answer"] = reasoner_output.answer

        output["cited_doc_ids"] = sorted(self.cited_doc_ids)
        if self.observation is not None:
            raw_observation = self.observation.to_text()
            if self.deg_summary_after:
                raw_observation += (
                    "\n\n<evidence_graph>\n"
                    + self.deg_summary_after
                    + "\n</evidence_graph>"
                )
            output["observation"] = {
                "query": self.observation.query,
                "doc_ids": self.observation.doc_ids,
                "num_docs": len(self.observation.documents),
                "raw_observation": raw_observation,
            }
            if self.observation_folded:
                output["observation"]["raw_observation_folded"] = (
                    self.observation_folded
                )
        return output


@dataclass
class AgentResult:
    """Result returned by :meth:`CompassRAGAgent.run`."""

    question: str
    answer: str
    turns: List[TurnRecord] = field(default_factory=list)
    evidence_graph: Optional[DynamicEvidenceGraph] = None
    total_turns: int = 0
    source_documents: List[Dict[str, str]] = field(default_factory=list)
    all_retrieved_docs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "total_turns": self.total_turns,
            "trajectory": [turn.to_dict() for turn in self.turns],
            "evidence_graph": (
                self.evidence_graph.to_dict() if self.evidence_graph else None
            ),
            "source_documents": self.source_documents,
        }


class CompassRAGAgent:
    """CompassRAG's inference pipeline."""

    MAX_TURNS = 5
    PASSAGES_PER_RETRIEVAL = 5
    DEFAULT_FRONTIER_LAMBDA = 2.0
    FRONTIER_RERANK_POOL = 10

    def __init__(
        self,
        retriever,
        llm_model,
        folding_level: str = "heavy",
        frontier_lambda: float = DEFAULT_FRONTIER_LAMBDA,
        shared_relation_graph=None,
        retrieval_lock=None,
    ) -> None:
        if frontier_lambda < 0:
            raise ValueError("frontier_lambda must be non-negative")
        self.retriever = retriever
        self.llm_model = llm_model
        self.folding_level = folding_level
        self.frontier_lambda = frontier_lambda
        self.reasoner = Reasoner(llm_model, folding_level=folding_level)
        self._relation_graph = shared_relation_graph
        self._retrieval_lock = retrieval_lock
        self._run_lock = threading.Lock()
        self._current_turn_records: List[TurnRecord] = []
        self._last_new_entities: Set[str] = set()

    def run(self, question: str) -> AgentResult:
        """Answer one question with CompassRAG."""
        with self._run_lock:
            return self._run_impl(question)

    def _run_impl(self, question: str) -> AgentResult:
        logger.info("=== CompassRAG START: %s", question[:100])
        evidence_graph = DynamicEvidenceGraph(query=question)
        turn_records: List[TurnRecord] = []
        self._current_turn_records = turn_records
        # Reset the query-specific frontier before processing each question.
        self._last_new_entities = set()

        final_answer = ""
        retrieved_seen: Set[str] = set()
        all_retrieved_docs: List[str] = []

        self.reasoner.start_episode(
            question=question,
            evidence_graph_summary=evidence_graph.to_text_summary(),
        )

        # Initial retrieval consumes one of
        # the five retrieval opportunities.
        logger.info("--- Initial retrieval (original question) ---")
        initial_observation = self._execute_retrieval(
            question, evidence_graph
        )
        initial_record = TurnRecord(
            turn=0,
            observation=initial_observation,
        )
        turn_records.append(initial_record)
        self._extend_unique_documents(
            initial_observation.documents,
            retrieved_seen,
            all_retrieved_docs,
        )
        self.reasoner.append_observation(
            initial_observation, search_query=question
        )

        reasoner_turns = self.MAX_TURNS - 1
        for turn_index in range(reasoner_turns):
            turn_number = turn_index + 1
            logger.info("--- Turn %d/%d ---", turn_number, self.MAX_TURNS)
            record = TurnRecord(turn=turn_number)

            if turn_index == reasoner_turns - 1:
                self.reasoner.inject_final_turn_warning(self.MAX_TURNS)

            output = self.reasoner.step()
            record.reasoner_output = output
            self.reasoner.append_assistant(output.raw_response)

            record.cited_doc_ids = {
                operation["doc_id"]
                for operation in output.evidence_updates
                if operation.get("doc_id")
            }
            new_entities = self._entities_from_updates(output.evidence_updates)
            if new_entities:
                # Frontier means the most recent non-empty evidence update.
                self._last_new_entities = new_entities

            if output.evidence_updates:
                evidence_graph.apply_update_operations(output.evidence_updates)

            turn_records.append(record)

            if output.has_answer:
                final_answer = output.answer or ""
                logger.info("Reasoner answered at turn %d.", turn_number)
                break

            if not output.search_query.strip():
                logger.warning(
                    "Turn %d produced neither <answer> nor <search>; "
                    "requesting a correctly formatted response.",
                    turn_number,
                )
                self.reasoner._history.append({
                    "role": "user",
                    "content": (
                        "[System] Your last response could not be parsed: "
                        "neither a complete <search>...</search> nor a complete "
                        "<answer>...</answer> tag was found. Please try again."
                    ),
                })
                continue

            query = output.search_query
            logger.info("Retrieving for query: %s", query[:100])
            observation = self._execute_retrieval(query, evidence_graph)
            record.observation = observation
            self._extend_unique_documents(
                observation.documents,
                retrieved_seen,
                all_retrieved_docs,
            )
            self.reasoner.append_observation(observation, search_query=query)

            deg_contents = None
            if self.folding_level == "medium":
                deg_contents = self._evidence_contents(evidence_graph)
            folded_text = self.reasoner.fold_last_observation(
                record.cited_doc_ids,
                deg_contents=deg_contents,
            )
            if folded_text and len(turn_records) >= 2:
                turn_records[-2].observation_folded = folded_text

            deg_summary = evidence_graph.to_text_summary()
            self.reasoner.update_deg_summary(deg_summary)
            record.deg_summary_after = deg_summary
        else:
            logger.warning("Maximum turns reached; forcing a final answer.")
            final_answer = self._force_answer(evidence_graph, question)

        logger.info("=== CompassRAG END: %s", final_answer[:100])
        return AgentResult(
            question=question,
            answer=final_answer,
            turns=turn_records,
            evidence_graph=evidence_graph,
            total_turns=len(turn_records),
            source_documents=self._resolve_source_documents(evidence_graph),
            all_retrieved_docs=all_retrieved_docs,
        )

    @staticmethod
    def _extend_unique_documents(
        documents: List[str],
        seen: Set[str],
        destination: List[str],
    ) -> None:
        for document in documents:
            if document not in seen:
                seen.add(document)
                destination.append(document)

    @staticmethod
    def _entities_from_updates(
        updates: List[Dict[str, Any]],
    ) -> Set[str]:
        entities: Set[str] = set()
        for operation in updates:
            if operation.get("op", "").upper() != "ADD_TRIPLE":
                continue
            entities.add(operation.get("subject", ""))
            entities.add(operation.get("object", ""))
        entities.discard("")
        return entities

    @staticmethod
    def _evidence_contents(
        evidence_graph: DynamicEvidenceGraph,
    ) -> Set[str]:
        contents = {
            node.content
            for node in evidence_graph.nodes.values()
            if node.content
        }
        contents.update(
            edge.relation
            for edge in evidence_graph.edges.values()
            if edge.edge_type == EdgeType.RELATION and edge.relation
        )
        return contents

    def _execute_retrieval(
        self,
        query: str,
        evidence_graph: DynamicEvidenceGraph,
    ) -> Observation:
        """Run the fixed query-aware retrieval path."""

        def retrieve() -> Observation:
            if not self.retriever.ready_to_retrieve:
                self.retriever.prepare_retrieval_objects()
            self.retriever.get_query_embeddings([query])

            retrieve_count = self.PASSAGES_PER_RETRIEVAL
            if evidence_graph.edges:
                retrieve_count += self.FRONTIER_RERANK_POOL

            documents, doc_ids, scores = self._retrieve_with_relation_graph(
                query, retrieve_count
            )
            if evidence_graph.edges:
                documents, doc_ids, scores = self._frontier_rerank(
                    documents,
                    doc_ids,
                    scores,
                    evidence_graph,
                )

            return Observation(
                documents=documents[:self.PASSAGES_PER_RETRIEVAL],
                doc_ids=doc_ids[:self.PASSAGES_PER_RETRIEVAL],
                query=query,
            )

        if self._retrieval_lock is not None:
            with self._retrieval_lock:
                return retrieve()
        return retrieve()

    def _retrieve_with_relation_graph(
        self,
        query: str,
        retrieve_count: int,
    ) -> tuple[List[str], List[str], List[float]]:
        """Retrieve with query-conditioned relation weights and PPR."""
        from .prompts.linking import get_query_instruction
        from .utils.misc_utils import (
            compute_mdhash_id,
            min_max_normalize,
        )

        from .relation_graph import RelationGraph

        retriever = self.retriever
        graph_size = len(retriever.node_name_to_vertex_idx)
        if self._relation_graph is None:
            self._relation_graph = RelationGraph(retriever)

        query_embedding = retriever.query_to_embedding["triple"].get(query)
        if query_embedding is None:
            query_embedding = retriever.embedding_model.batch_encode(
                [query],
                instruction=get_query_instruction("query_to_fact"),
                norm=True,
            )[0]

        if len(retriever.fact_embeddings) == 0:
            raw_fact_similarities = np.array([])
            query_fact_scores = np.array([])
        else:
            raw_fact_similarities = retriever.fact_embeddings @ query_embedding
            query_fact_scores = min_max_normalize(raw_fact_similarities)

        top_fact_indices, top_facts, _ = retriever.rerank_facts(
            query, query_fact_scores
        )
        if len(top_facts) == 0:
            logger.debug(
                "Query-aware relation graph found no facts; using dense retrieval."
            )
            dense_ids, dense_scores = retriever.dense_passage_retrieval(query)
            return self._resolve_dense_results(
                dense_ids, dense_scores, retrieve_count
            )

        phrase_weights = np.zeros(graph_size)
        occurrence_counts = np.zeros(graph_size)
        phrases_and_ids = set()
        for rank, fact in enumerate(top_facts):
            fact_score = (
                query_fact_scores[top_fact_indices[rank]]
                if query_fact_scores.ndim > 0
                else query_fact_scores
            )
            for phrase in (fact[0].lower(), fact[2].lower()):
                phrase_key = compute_mdhash_id(
                    content=phrase, prefix="entity-"
                )
                phrase_id = retriever.node_name_to_vertex_idx.get(phrase_key)
                if phrase_id is not None:
                    weighted_score = fact_score
                    chunk_count = len(
                        retriever.ent_node_to_chunk_ids.get(phrase_key, set())
                    )
                    if chunk_count:
                        weighted_score /= chunk_count
                    phrase_weights[phrase_id] += weighted_score
                    occurrence_counts[phrase_id] += 1
                phrases_and_ids.add((phrase, phrase_id))

        nonzero_occurrences = occurrence_counts > 0
        phrase_weights[nonzero_occurrences] /= occurrence_counts[
            nonzero_occurrences
        ]
        linking_score_map: Dict[str, float] = {}
        phrase_scores: Dict[str, List[float]] = {}
        for phrase, phrase_id in phrases_and_ids:
            phrase_scores.setdefault(phrase, []).append(
                float(phrase_weights[phrase_id])
                if phrase_id is not None else 0.0
            )
        for phrase, scores in phrase_scores.items():
            linking_score_map[phrase] = float(np.mean(scores))

        linking_top_k = retriever.global_config.linking_top_k
        if linking_top_k:
            phrase_weights, _ = retriever.get_top_k_weights(
                linking_top_k,
                phrase_weights,
                linking_score_map,
            )

        dense_ids, dense_scores = retriever.dense_passage_retrieval(query)
        normalized_dense_scores = min_max_normalize(dense_scores)
        passage_weights = np.zeros(graph_size)
        dense_score_vector = np.zeros(graph_size)
        passage_node_weight = retriever.global_config.passage_node_weight
        for index, passage_id in enumerate(dense_ids.tolist()):
            passage_key = retriever.passage_node_keys[passage_id]
            vertex_index = retriever.node_name_to_vertex_idx[passage_key]
            normalized_score = normalized_dense_scores[index]
            passage_weights[vertex_index] = (
                normalized_score * passage_node_weight
            )
            dense_score_vector[vertex_index] = normalized_score

        reset_distribution = phrase_weights + passage_weights
        if float(np.sum(reset_distribution)) == 0.0:
            logger.warning(
                "All PPR reset weights are zero; falling back to dense scores."
            )
            reset_distribution = dense_score_vector

        sorted_passage_indices, sorted_passage_scores = (
            self._relation_graph.update_and_run_ppr(
                query_embedding,
                dense_score_vector,
                reset_distribution,
                damping=retriever.global_config.damping,
                raw_fact_sims=raw_fact_similarities,
            )
        )

        documents: List[str] = []
        doc_ids: List[str] = []
        scores: List[float] = []
        for rank, passage_index in enumerate(
            sorted_passage_indices[:retrieve_count]
        ):
            passage_key = retriever.passage_node_keys[passage_index]
            try:
                document = retriever.chunk_embedding_store.get_row(
                    passage_key
                )["content"]
            except (KeyError, AttributeError):
                continue
            documents.append(document)
            doc_ids.append(passage_key)
            scores.append(float(sorted_passage_scores[rank]))
        return documents, doc_ids, scores

    def _resolve_dense_results(
        self,
        dense_ids: np.ndarray,
        dense_scores: np.ndarray,
        retrieve_count: int,
    ) -> tuple[List[str], List[str], List[float]]:
        documents: List[str] = []
        doc_ids: List[str] = []
        scores: List[float] = []
        for rank, passage_id in enumerate(dense_ids.tolist()[:retrieve_count]):
            passage_key = self.retriever.passage_node_keys[passage_id]
            try:
                document = self.retriever.chunk_embedding_store.get_row(
                    passage_key
                )["content"]
            except (KeyError, AttributeError):
                continue
            documents.append(document)
            doc_ids.append(passage_key)
            scores.append(float(dense_scores[rank]))
        return documents, doc_ids, scores

    def _frontier_rerank(
        self,
        documents: List[str],
        doc_ids: List[str],
        ppr_scores: List[float],
        evidence_graph: DynamicEvidenceGraph,
    ) -> tuple[List[str], List[str], List[float]]:
        """Rerank with ``score * (1 + λ * frontier_coverage)``."""
        from .utils.misc_utils import compute_mdhash_id, text_processing

        entity_keys: Set[str] = set()
        frontier_entities = self._last_new_entities
        if frontier_entities:
            for entity_name in frontier_entities:
                entity_keys.add(compute_mdhash_id(
                    content=text_processing(entity_name),
                    prefix="entity-",
                ))
        else:
            # This is a defensive fallback for malformed update sequences.
            for edge in evidence_graph.edges.values():
                if edge.edge_type != EdgeType.RELATION:
                    continue
                for node_id in (edge.source_id, edge.target_id):
                    node = evidence_graph.nodes.get(node_id)
                    if node:
                        entity_keys.add(compute_mdhash_id(
                            content=text_processing(node.content),
                            prefix="entity-",
                        ))

        if not entity_keys:
            return documents, doc_ids, ppr_scores

        entity_to_chunks = getattr(
            self.retriever, "ent_node_to_chunk_ids", {}
        )
        chunk_coverage: Dict[str, int] = {}
        for entity_key in entity_keys:
            for chunk_id in entity_to_chunks.get(entity_key, set()):
                chunk_coverage[chunk_id] = chunk_coverage.get(chunk_id, 0) + 1

        cited_doc_ids = {
            node.content
            for node in evidence_graph.nodes.values()
            if node.node_type == NodeType.DOCUMENT
        }
        final_scores = []
        for index, doc_id in enumerate(doc_ids):
            ppr_score = ppr_scores[index] if index < len(ppr_scores) else 1.0
            if doc_id in cited_doc_ids:
                final_scores.append(ppr_score)
                continue
            coverage = chunk_coverage.get(doc_id, 0) / len(entity_keys)
            final_scores.append(
                ppr_score * (1 + self.frontier_lambda * coverage)
            )

        order = np.argsort(final_scores)[::-1]
        return (
            [documents[index] for index in order],
            [doc_ids[index] for index in order],
            [float(final_scores[index]) for index in order],
        )

    def _resolve_source_documents(
        self,
        evidence_graph: DynamicEvidenceGraph,
    ) -> List[Dict[str, str]]:
        seen: Set[str] = set()
        ordered_doc_ids = []
        for operation in evidence_graph.update_log:
            if operation.op != "ADD_DOCUMENT":
                continue
            doc_id = operation.payload.get("node_id", "")
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                ordered_doc_ids.append(doc_id)

        store = getattr(self.retriever, "chunk_embedding_store", None)
        source_documents = []
        for doc_id in ordered_doc_ids:
            try:
                text = store.get_row(doc_id)["content"] if store else ""
            except (KeyError, AttributeError):
                logger.warning("Source document is absent from the store: %s", doc_id)
                text = ""
            source_documents.append({"doc_id": doc_id, "text": text})
        return source_documents

    def _force_answer(
        self,
        evidence_graph: DynamicEvidenceGraph,
        question: str,
    ) -> str:
        """Request a direct answer after the interaction budget is exhausted."""
        evidence_parts = [evidence_graph.to_text_summary()]
        seen: Set[str] = set()
        for record in self._current_turn_records:
            if record.observation is None:
                continue
            for document in record.observation.documents:
                if document not in seen:
                    seen.add(document)
                    evidence_parts.append(document)
        evidence_text = "\n\n".join(evidence_parts)

        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a QA assistant. Answer the question based on the evidence provided. "
                    "Output ONLY the direct answer (a name, date, number, or short phrase). "
                    "Do NOT include explanations or full sentences."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\nEvidence:\n{evidence_text}"
                    "\n\nAnswer:"
                ),
            },
        ]
        try:
            raw_answer, _metadata, _cache_hit = self.llm_model.infer(prompt)
            return raw_answer.strip()
        except Exception as exc:
            logger.error("Forced-answer model call failed: %s", exc)
            return self._extract_answer_from_deg(evidence_graph)

    @staticmethod
    def _extract_answer_from_deg(
        evidence_graph: DynamicEvidenceGraph,
    ) -> str:
        sentences = []
        for edge in evidence_graph.edges.values():
            if edge.edge_type != EdgeType.RELATION:
                continue
            subject = evidence_graph.nodes.get(edge.source_id)
            obj = evidence_graph.nodes.get(edge.target_id)
            subject_text = subject.content if subject else edge.source_id
            object_text = obj.content if obj else edge.target_id
            sentences.append(
                f"{subject_text} {edge.relation} {object_text}."
            )
        if sentences:
            return " ".join(sentences)
        return "Insufficient evidence to answer the question."
