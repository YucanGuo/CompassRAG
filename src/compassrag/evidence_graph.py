"""Dynamic Evidence Graph (DEG) for CompassRAG.

The DEG is a source-grounded triple store::

    (entity) --[relation]--> (entity)

Each relation edge records the retrieved document from which its triple was
extracted in ``edge.metadata['doc_id']``. Document nodes are lightweight
pointers to those passages; full passage text remains in observations.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class NodeType(str, Enum):
    ENTITY = "entity"
    DOCUMENT = "document"


class EdgeType(str, Enum):
    RELATION = "relation"


@dataclass
class DEGNode:
    node_id: str
    node_type: NodeType
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "content": self.content,
        }


@dataclass
class DEGEdge:
    edge_id: str
    source_id: str
    target_id: str
    edge_type: EdgeType
    relation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "relation": self.relation,
            "metadata": self.metadata,
        }


@dataclass
class DEGUpdateOp:
    """Atomic update operation retained in the DEG audit log."""

    op: str
    payload: Dict[str, Any]


class DynamicEvidenceGraph:
    """Query-specific, source-grounded evidence memory for CompassRAG."""

    def __init__(self, query: str) -> None:
        self.query = query
        self.nodes: Dict[str, DEGNode] = {}
        self.edges: Dict[str, DEGEdge] = {}
        self.update_log: List[DEGUpdateOp] = []

    # ------------------------------------------------------------------
    # Low-level graph helpers
    # ------------------------------------------------------------------

    def _add_node(
        self,
        content: str,
        node_type: NodeType,
        node_id: Optional[str] = None,
    ) -> DEGNode:
        """Add a node, deduplicating by its stable identifier."""
        if node_id is None:
            node_id = node_type.value + "-" + uuid.uuid5(
                uuid.NAMESPACE_URL,
                node_type.value + ":" + content,
            ).hex[:12]
        if node_id in self.nodes:
            return self.nodes[node_id]
        node = DEGNode(node_id=node_id, node_type=node_type, content=content)
        self.nodes[node_id] = node
        return node

    def _add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        relation: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[DEGEdge]:
        """Add a directed edge when both endpoints exist."""
        if source_id not in self.nodes or target_id not in self.nodes:
            return None
        edge_id = "edge-" + uuid.uuid4().hex[:8]
        edge = DEGEdge(
            edge_id=edge_id,
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            relation=relation,
            metadata=metadata or {},
        )
        self.edges[edge_id] = edge
        return edge

    # ------------------------------------------------------------------
    # Public updates
    # ------------------------------------------------------------------

    def add_document(self, doc_id: str) -> DEGNode:
        """Register a lightweight pointer to a grounding passage."""
        is_new = doc_id not in self.nodes
        node = self._add_node(
            content=doc_id,
            node_type=NodeType.DOCUMENT,
            node_id=doc_id,
        )
        if is_new:
            self.update_log.append(DEGUpdateOp("ADD_DOCUMENT", node.to_dict()))
        return node

    def add_triple(
        self,
        subject: str,
        relation: str,
        obj: str,
        doc_id: Optional[str] = None,
    ) -> None:
        """Add a source-grounded ``(subject, relation, object)`` triple."""
        subject_node = self._add_node(subject, NodeType.ENTITY)
        object_node = self._add_node(obj, NodeType.ENTITY)

        if doc_id and doc_id not in self.nodes:
            self.add_document(doc_id)

        self._add_edge(
            subject_node.node_id,
            object_node.node_id,
            EdgeType.RELATION,
            relation=relation,
            metadata={"doc_id": doc_id or ""},
        )
        self.update_log.append(DEGUpdateOp("ADD_TRIPLE", {
            "subject": subject,
            "relation": relation,
            "object": obj,
            "doc_id": doc_id or "",
        }))

    def merge_entities(
        self,
        primary_id: str,
        secondary_id: str,
    ) -> Optional[DEGNode]:
        """Merge an alias into a primary entity and redirect its edges."""
        if primary_id not in self.nodes or secondary_id not in self.nodes:
            return None
        for edge in self.edges.values():
            if edge.source_id == secondary_id:
                edge.source_id = primary_id
            if edge.target_id == secondary_id:
                edge.target_id = primary_id
        del self.nodes[secondary_id]
        self.update_log.append(DEGUpdateOp("MERGE_ENTITIES", {
            "primary": primary_id,
            "secondary": secondary_id,
        }))
        return self.nodes[primary_id]

    def _find_entity_node_id_by_name(self, name: str) -> Optional[str]:
        """Resolve an entity name case-insensitively to its node ID."""
        normalized_name = name.strip().lower()
        for node in self.nodes.values():
            if (node.node_type == NodeType.ENTITY
                    and node.content.strip().lower() == normalized_name):
                return node.node_id
        return None

    def apply_update_operations(self, ops: List[Dict[str, Any]]) -> None:
        """Apply grounded ``ADD_TRIPLE`` and ``MERGE_ENTITIES`` operations."""
        for operation in ops:
            op_type = operation.get("op", "").upper()
            if op_type == "ADD_TRIPLE":
                self.add_triple(
                    subject=operation.get("subject", ""),
                    relation=operation.get("relation", ""),
                    obj=operation.get("object", ""),
                    doc_id=operation.get("doc_id"),
                )
            elif op_type == "MERGE_ENTITIES":
                primary_name = operation.get("primary", "")
                secondary_name = operation.get("secondary", "")
                primary_id = self._find_entity_node_id_by_name(primary_name)
                secondary_id = self._find_entity_node_id_by_name(secondary_name)
                if primary_id and secondary_id:
                    self.merge_entities(primary_id, secondary_id)
                else:
                    logger.warning(
                        "MERGE_ENTITIES: could not resolve entity names %r / %r. "
                        "primary_id=%s secondary_id=%s",
                        primary_name,
                        secondary_name,
                        primary_id,
                        secondary_id,
                    )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_text_summary(self) -> str:
        """Return the compact DEG state injected into the reasoner history."""
        relation_edges = [
            edge for edge in self.edges.values()
            if edge.edge_type == EdgeType.RELATION
        ]
        triples = []
        for edge in relation_edges:
            subject = self.nodes.get(edge.source_id)
            obj = self.nodes.get(edge.target_id)
            subject_text = subject.content if subject else edge.source_id
            object_text = obj.content if obj else edge.target_id
            triples.append(f"({subject_text}, {edge.relation}, {object_text})")
        return (
            f"Query: {self.query}\n"
            f"Evidence Triples ({len(relation_edges)}): [{', '.join(triples)}]"
        )

    def _to_triple_strings(self) -> List[str]:
        """Return readable ``(subject, relation, object)`` strings."""
        triples = []
        for edge in self.edges.values():
            if edge.edge_type != EdgeType.RELATION:
                continue
            subject = self.nodes.get(edge.source_id)
            obj = self.nodes.get(edge.target_id)
            subject_text = subject.content if subject else edge.source_id
            object_text = obj.content if obj else edge.target_id
            triples.append(f"({subject_text}, {edge.relation}, {object_text})")
        return triples

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the complete DEG and its update log."""
        return {
            "query": self.query,
            "triples": self._to_triple_strings(),
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.edges.values()],
            "update_log": [
                {"op": operation.op, "payload": operation.payload}
                for operation in self.update_log
            ],
        }
