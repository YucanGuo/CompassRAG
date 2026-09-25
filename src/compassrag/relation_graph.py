"""CompassRAG's query-aware relation graph.

The graph reuses CompassRAG's entity and passage node ordering, but assigns
query-dependent weights to its three edge types:

* fact edges use the non-negative cosine similarity between the query and the
  complete OpenIE triple;
* synonymy edges use the mean query-conditioned fact-edge weight around their
  endpoints; and
* entity-passage edges use the dense query-passage score.

The resulting undirected weighted graph is used for Personalized PageRank.
"""
from __future__ import annotations

import ast
import logging
import os
import threading
from typing import Dict, List, Optional, Tuple

import igraph as ig
import numpy as np

from .utils.misc_utils import compute_mdhash_id


logger = logging.getLogger(__name__)


class RelationGraph:
    """Undirected, query-aware relation graph used by CompassRAG.

    Node ordering mirrors CompassRAG's graph, allowing reset-distribution
    vectors built with ``retriever.node_name_to_vertex_idx`` to be used
    directly for PPR.

    Each edge stores:

    * ``fact_idx``: the index into ``retriever.fact_embeddings`` for a fact
      edge, or ``-1`` for synonymy and entity-passage edges;
    * ``static_weight``: the entity cosine similarity for a synonymy edge,
      or ``0`` for fact and entity-passage edges; and
    * ``weight``: the query-conditioned propagation weight.
    """

    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self.graph: ig.Graph = ig.Graph(directed=False)

        # Match CompassRAG's vertex order so its reset vectors remain portable.
        self.node_name_to_idx: Dict[str, int] = dict(
            retriever.node_name_to_vertex_idx
        )
        self.passage_node_idxs: List[int] = list(retriever.passage_node_idxs)
        self.passage_node_idxs_arr = np.asarray(
            self.passage_node_idxs, dtype=np.int64
        )

        # Maps the serialized complete triple to its embedding row.
        self._triple_to_fact_idx: Dict[str, int] = {}
        self._pickle_path = os.path.join(
            retriever.working_dir, "relation_graph.pickle"
        )

        # A shared graph is safe across parallel agents only when a weight
        # update and its corresponding PPR call are atomic.
        self._lock = threading.Lock()

        if self._try_load():
            logger.info("CompassRAG RelationGraph loaded from %s", self._pickle_path)
        else:
            self._build_graph()
            self._save()
            logger.info("CompassRAG RelationGraph built and saved to %s",
                        self._pickle_path)
        self._cache_static_arrays()

    def _cache_static_arrays(self) -> None:
        """Cache query-invariant edge arrays used by every weight update."""
        fact_indices = np.asarray(self.graph.es["fact_idx"], dtype=np.int64)
        static_weights = np.asarray(
            self.graph.es["static_weight"], dtype=np.float64
        )
        edge_list = np.asarray(
            self.graph.get_edgelist(), dtype=np.int64
        ).reshape(-1, 2)

        sources = edge_list[:, 0]
        targets = edge_list[:, 1]
        src_is_passage = np.isin(sources, self.passage_node_idxs_arr)
        tgt_is_passage = np.isin(targets, self.passage_node_idxs_arr)
        passage_endpoints = np.where(
            tgt_is_passage,
            targets,
            np.where(src_is_passage, sources, -1),
        )

        fact_mask = fact_indices >= 0
        synonymy_mask = (~fact_mask) & (static_weights > 0.0)
        entity_passage_mask = (~fact_mask) & (static_weights == 0.0)

        self._fact_indices = fact_indices
        self._sources = sources
        self._targets = targets
        self._passage_endpoints = passage_endpoints
        self._fact_mask = fact_mask
        self._synonymy_mask = synonymy_mask
        self._entity_passage_mask = entity_passage_mask

    def _try_load(self) -> bool:
        """Load the cached graph and rebuild its triple-to-row lookup."""
        if not os.path.exists(self._pickle_path):
            return False

        try:
            self.graph = ig.Graph.Read_Pickle(self._pickle_path)

            fact_node_keys = self.retriever.fact_node_keys
            fact_rows = self.retriever.fact_embedding_store.get_rows(
                fact_node_keys
            )
            for index, key in enumerate(fact_node_keys):
                self._triple_to_fact_idx[fact_rows[key]["content"]] = index

            logger.info(
                "CompassRAG RelationGraph loaded from cache: %d nodes, %d edges",
                self.graph.vcount(),
                self.graph.ecount(),
            )
            return True
        except Exception as exc:
            logger.warning(
                "Failed to load CompassRAG RelationGraph from %s: %s",
                self._pickle_path,
                exc,
            )
            return False

    def _save(self) -> None:
        """Persist the query-invariant graph structure."""
        try:
            self.graph.write_pickle(self._pickle_path)
        except Exception as exc:
            logger.warning(
                "Failed to save CompassRAG RelationGraph to %s: %s",
                self._pickle_path,
                exc,
            )

    def _build_graph(self) -> None:
        """Build fact, entity-passage, and synonymy edges."""
        retriever = self.retriever

        fact_node_keys = retriever.fact_node_keys
        fact_rows = retriever.fact_embedding_store.get_rows(fact_node_keys)
        for index, key in enumerate(fact_node_keys):
            self._triple_to_fact_idx[fact_rows[key]["content"]] = index

        node_names = list(retriever.graph.vs["name"])
        self.graph.add_vertices(len(node_names))
        self.graph.vs["name"] = node_names

        edges: List[Tuple[int, int]] = []
        fact_indices: List[int] = []
        static_weights: List[float] = []

        proc_triples_to_docs = getattr(retriever, "proc_triples_to_docs", {})
        ent_node_to_chunk_ids = getattr(
            retriever, "ent_node_to_chunk_ids", {}
        )

        unmatched_facts = 0
        for triple_string in proc_triples_to_docs:
            fact_index = self._triple_to_fact_idx.get(triple_string)
            if fact_index is None:
                unmatched_facts += 1
                continue
            try:
                triple = ast.literal_eval(triple_string)
            except (SyntaxError, ValueError):
                continue
            if len(triple) != 3:
                continue

            subject, _, obj = triple
            subject_key = compute_mdhash_id(
                content=subject, prefix="entity-"
            )
            object_key = compute_mdhash_id(content=obj, prefix="entity-")
            subject_index = self.node_name_to_idx.get(subject_key)
            object_index = self.node_name_to_idx.get(object_key)
            if (
                subject_index is None
                or object_index is None
                or subject_index == object_index
            ):
                continue

            edges.append((subject_index, object_index))
            fact_indices.append(fact_index)
            static_weights.append(0.0)

        for entity_key, chunk_ids in ent_node_to_chunk_ids.items():
            entity_index = self.node_name_to_idx.get(entity_key)
            if entity_index is None:
                continue
            for chunk_id in chunk_ids:
                chunk_index = self.node_name_to_idx.get(chunk_id)
                if chunk_index is not None:
                    edges.append((entity_index, chunk_index))
                    fact_indices.append(-1)
                    static_weights.append(0.0)

        synonymy_count = self._add_synonymy_edges(
            edges, fact_indices, static_weights
        )

        self.graph.add_edges(edges)
        self.graph.es["fact_idx"] = fact_indices
        self.graph.es["static_weight"] = static_weights
        self.graph.es["weight"] = [1.0] * len(edges)

        fact_count = sum(index >= 0 for index in fact_indices)
        entity_passage_count = sum(
            fact_indices[index] < 0 and static_weights[index] == 0.0
            for index in range(len(fact_indices))
        )
        logger.info(
            "CompassRAG RelationGraph built: %d nodes, %d edges "
            "(%d fact, %d synonymy, %d entity-passage), %d facts matched",
            self.graph.vcount(),
            self.graph.ecount(),
            fact_count,
            synonymy_count,
            entity_passage_count,
            len(self._triple_to_fact_idx) - unmatched_facts,
        )
        if unmatched_facts:
            logger.debug(
                "CompassRAG RelationGraph: %d corpus triples had no matching "
                "fact embedding",
                unmatched_facts,
            )

    def _add_synonymy_edges(
        self,
        edges: List[Tuple[int, int]],
        fact_indices: List[int],
        static_weights: List[float],
    ) -> int:
        """Add entity synonymy edges using CompassRAG's KNN settings."""
        import re

        from tqdm import tqdm

        from .utils.embed_utils import retrieve_knn

        retriever = self.retriever
        config = retriever.global_config
        entity_node_keys = retriever.entity_node_keys
        if not entity_node_keys:
            return 0

        entity_rows = retriever.entity_embedding_store.get_all_id_to_rows()
        entity_embeddings = retriever.entity_embedding_store.get_embeddings(
            entity_node_keys
        )

        logger.info(
            "CompassRAG RelationGraph: performing KNN for %d entities",
            len(entity_node_keys),
        )
        knn_results = retrieve_knn(
            query_ids=entity_node_keys,
            key_ids=entity_node_keys,
            query_vecs=entity_embeddings,
            key_vecs=entity_embeddings,
            k=config.synonymy_edge_topk,
            query_batch_size=config.synonymy_edge_query_batch_size,
            key_batch_size=config.synonymy_edge_key_batch_size,
        )

        synonymy_count = 0
        for node_key in tqdm(
            knn_results,
            total=len(knn_results),
            desc="Synonymy edges",
        ):
            entity = entity_rows[node_key]["content"]
            if len(re.sub("[^A-Za-z0-9]", "", entity)) <= 2:
                continue

            neighbors = knn_results[node_key]
            neighbor_count = 0
            for neighbor, score in zip(neighbors[0], neighbors[1]):
                if (
                    score < config.synonymy_edge_sim_threshold
                    or neighbor_count > 100
                ):
                    break
                neighbor_phrase = entity_rows[neighbor]["content"]
                if neighbor == node_key or neighbor_phrase == "":
                    continue

                source_index = self.node_name_to_idx.get(node_key)
                target_index = self.node_name_to_idx.get(neighbor)
                if (
                    source_index is None
                    or target_index is None
                    or source_index == target_index
                ):
                    continue

                edges.append((source_index, target_index))
                fact_indices.append(-1)
                static_weights.append(float(score))
                synonymy_count += 1
                neighbor_count += 1

        return synonymy_count

    def update_weights(
        self,
        query_emb: np.ndarray,
        dpr_scores_vec: np.ndarray,
        raw_fact_sims: Optional[np.ndarray] = None,
    ) -> None:
        """Apply CompassRAG's query-conditioned edge weights.

        ``raw_fact_sims`` may be supplied by the caller to reuse the exact
        query/fact matrix multiplication already performed for restart seeds.
        """
        fact_embeddings = self.retriever.fact_embeddings
        if raw_fact_sims is not None:
            fact_similarities = raw_fact_sims
        elif len(fact_embeddings) > 0:
            fact_similarities = fact_embeddings @ query_emb
        else:
            fact_similarities = np.array([])

        fact_mask = self._fact_mask
        synonymy_mask = self._synonymy_mask
        entity_passage_mask = self._entity_passage_mask
        sources = self._sources
        targets = self._targets
        passage_endpoints = self._passage_endpoints

        new_weights = np.zeros(len(fact_mask), dtype=np.float64)

        # Fact edges use the complete-triple cosine, clipped at zero.
        if fact_mask.any() and len(fact_similarities) > 0:
            fact_rows = self._fact_indices[fact_mask].clip(
                0, max(len(fact_similarities) - 1, 0)
            )
            new_weights[fact_mask] = np.maximum(
                fact_similarities[fact_rows], 0.0
            )

        # Synonymy weights adapt to the fact-edge scale around both endpoints.
        new_weights[synonymy_mask] = self._mean_synonymy_weights(
            sources,
            targets,
            new_weights,
            fact_mask,
            synonymy_mask,
        )

        # Entity-passage edges use the normalized dense passage score.
        entity_passage_endpoints = passage_endpoints[entity_passage_mask]
        valid = entity_passage_endpoints >= 0
        entity_passage_weights = np.zeros(
            entity_passage_mask.sum(), dtype=np.float64
        )
        entity_passage_weights[valid] = np.maximum(
            dpr_scores_vec[entity_passage_endpoints[valid]], 0.0
        )
        new_weights[entity_passage_mask] = entity_passage_weights

        self.graph.es["weight"] = new_weights.tolist()

    def _mean_synonymy_weights(
        self,
        sources: np.ndarray,
        targets: np.ndarray,
        new_weights: np.ndarray,
        fact_mask: np.ndarray,
        synonymy_mask: np.ndarray,
    ) -> np.ndarray:
        """Return the mean incident-fact weight for each synonymy edge."""
        fact_sources = sources[fact_mask]
        fact_targets = targets[fact_mask]
        fact_weights = new_weights[fact_mask]

        fact_sum = np.zeros(self.graph.vcount(), dtype=np.float64)
        fact_count = np.zeros(self.graph.vcount(), dtype=np.float64)
        np.add.at(fact_sum, fact_sources, fact_weights)
        np.add.at(fact_sum, fact_targets, fact_weights)
        np.add.at(fact_count, fact_sources, 1.0)
        np.add.at(fact_count, fact_targets, 1.0)

        node_mean = np.zeros(self.graph.vcount(), dtype=np.float64)
        nonzero = fact_count > 0
        node_mean[nonzero] = fact_sum[nonzero] / fact_count[nonzero]

        synonymy_sources = sources[synonymy_mask]
        synonymy_targets = targets[synonymy_mask]
        return (
            node_mean[synonymy_sources] + node_mean[synonymy_targets]
        ) / 2.0

    def update_and_run_ppr(
        self,
        query_emb: np.ndarray,
        dpr_scores_vec: np.ndarray,
        reset_distribution: np.ndarray,
        damping: float = 0.5,
        raw_fact_sims: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Atomically update weights and run PPR for one query."""
        with self._lock:
            self.update_weights(query_emb, dpr_scores_vec, raw_fact_sims)
            return self.run_ppr(reset_distribution, damping)

    def run_ppr(
        self,
        reset_distribution: np.ndarray,
        damping: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rank passage nodes with Personalized PageRank."""
        reset = np.where(
            np.isnan(reset_distribution) | (reset_distribution < 0),
            0,
            reset_distribution,
        )
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(self.graph.vcount()),
            damping=damping,
            directed=False,
            weights="weight",
            reset=reset,
            implementation="prpack",
        )
        passage_scores = np.asarray(
            [pagerank_scores[index] for index in self.passage_node_idxs]
        )
        sorted_indices = np.argsort(passage_scores)[::-1]
        return sorted_indices, passage_scores[sorted_indices.tolist()]
