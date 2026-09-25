"""CompassRAG's single-phase, multi-turn reasoner.

Each turn, the reasoner reads the current Dynamic Evidence Graph (DEG), the
folded conversation history, and the latest retrieved passages. It may update
the DEG and then either issue a focused search or return the final answer.

Retrieved observations expose passage text and stable chunk identifiers only;
corpus OpenIE triples are deliberately not shown to the reasoning model.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    """Immutable passage block injected after retrieval."""

    documents: List[str]
    doc_ids: List[str]
    query: str = ""

    def to_text(self, folded_doc_ids: Optional[Set[str]] = None) -> str:
        """Format passage text as an ``<observation>`` block."""
        folded = folded_doc_ids or set()
        visible = [
            (doc_id, doc_text)
            for doc_id, doc_text in zip(self.doc_ids, self.documents)
            if doc_id not in folded
        ]
        lines = [f"Retrieved Documents ({len(visible)}):", ""]
        for doc_id, doc_text in visible:
            lines.extend((f"[{doc_id}]", doc_text, ""))
        return "<observation>\n" + "\n".join(lines).rstrip() + "\n</observation>"


SYSTEM_PROMPT = """
You are an evidence-driven reasoning agent solving multi-hop questions.

You maintain a Dynamic Evidence Graph (DEG), a set of (subject, relation, object) triples grounded in retrieved documents. It starts empty and grows as you retrieve.

## Input structure

Each <observation>...</observation> block contains one or more retrieved documents. For every document you see:
  [chunk-xxx]
  <full passage text>

## Loop each turn

1. Check the question and current DEG, identifying what is known and what is missing.
2. If the latest <observation>...</observation> contains useful new facts for answering the question, record them into the DEG via <update_evidence>...</update_evidence>.
3. Either issue a <search>...</search> for the missing piece, or provide an <answer>...</answer> if you already have enough evidence.

## Response format (always in this order, omitting a block only if it is marked optional)

<think> concise reasoning: what is known, what is missing, next step </think>
<update_evidence> optional JSON array, see below </update_evidence>
<search> focused query for the missing information </search>
(or, instead of search)
<answer> direct final answer only, such as a name, date, number, or short phrase, with no explanation </answer>

## Rules

1. <think>...</think> is always required. Exactly one of <search>...</search> and <answer>...</answer> must appear per response.
2. Use <update_evidence>...</update_evidence> to record facts from the latest <observation>...</observation> into the DEG. Read the passage text yourself and extract only the (subject, relation, object) facts useful for answering the question; never fabricate them.
     ADD_TRIPLE     {"op": "ADD_TRIPLE", "subject": "...", "relation": "...", "object": "...", "doc_id": "chunk-xxx"}
                    doc_id is the exact chunk ID shown in brackets in the observation.
     MERGE_ENTITIES {"op": "MERGE_ENTITIES", "primary": "...", "secondary": "..."}
                    primary is the name to keep, secondary is the name to remove (it must already be in the DEG, matched case-insensitively). All of secondary's edges move to primary.
   Example:
   [
     {"op": "ADD_TRIPLE", "subject": "Marie Curie", "relation": "was born in", "object": "Poland", "doc_id": "chunk-a3f8b2"},
     {"op": "MERGE_ENTITIES", "primary": "Marie Curie", "secondary": "M. Curie"}
   ]
"""


@dataclass
class ReasonerOutput:
    """Parsed output from one reasoner call."""

    think: str = ""
    evidence_updates: List[Dict[str, Any]] = field(default_factory=list)
    search_query: str = ""
    answer: Optional[str] = None
    raw_response: str = ""

    @property
    def has_answer(self) -> bool:
        return self.answer is not None and bool(self.answer.strip())

    @property
    def should_retrieve(self) -> bool:
        return not self.has_answer and bool(self.search_query.strip())


def _extract_tag(text: str, tag: str) -> str:
    """Extract content between XML-like tags."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_json_block(raw_block: str) -> List[Dict[str, Any]]:
    """Safely parse an update array from model output."""
    if not raw_block.strip():
        return []
    try:
        data = json.loads(raw_block)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError as exc:
        logger.warning(
            "Reasoner: JSON parse error: %s | block: %s",
            exc,
            raw_block[:200],
        )
        return []


_OBS_DOC_PATTERN = re.compile(
    r"^\[(?P<doc_id>[^]]+)\]\n"
    r"(?P<body>.*?)"
    r"(?=\n\n\[[^]]+\]\n|\n</observation>)",
    re.DOTALL | re.MULTILINE,
)


def _fold_observation_text(obs_text: str, folded_doc_ids: Set[str]) -> str:
    """Remove selected document blocks from an observation."""
    match = re.search(r"<observation>\n(.*?)\n</observation>", obs_text, re.DOTALL)
    if not match:
        return obs_text
    body = match.group(1)

    kept = []
    for doc_match in _OBS_DOC_PATTERN.finditer(body + "\n</observation>"):
        doc_id = doc_match.group("doc_id").strip()
        if doc_id not in folded_doc_ids:
            kept.append(f"[{doc_id}]\n{doc_match.group('body').rstrip()}")

    if kept:
        first_pos = body.index("\n[")
        header = body[:first_pos].strip() + "\n\n"
    else:
        header = "Retrieved Documents (0):\n"

    new_body = header + "\n\n".join(kept)
    new_body = re.sub(
        r"Retrieved Documents \(\d+\)",
        f"Retrieved Documents ({len(kept)})",
        new_body,
        count=1,
    )
    return f"<observation>\n{new_body}\n\n</observation>"


def _filter_doc_sentences(doc_body: str, deg_contents: Set[str]) -> str:
    """Keep only sentences that mention a DEG entity or relation."""
    if not deg_contents:
        return doc_body
    deg_lower = {content.lower().strip() for content in deg_contents
                 if content and content.strip()}
    sentences = re.split(r"(?<=[.!?])\s+", doc_body)
    return " ".join(
        sentence for sentence in sentences
        if any(content in sentence.lower() for content in deg_lower)
    )


def _fold_observation_text_medium(
    obs_text: str,
    cited_doc_ids: Set[str],
    deg_contents: Set[str],
) -> str:
    """Remove uncited documents and retain DEG-relevant cited sentences."""
    match = re.search(r"<observation>\n(.*?)\n</observation>", obs_text, re.DOTALL)
    if not match:
        return obs_text
    body = match.group(1)

    kept = []
    for doc_match in _OBS_DOC_PATTERN.finditer(body + "\n</observation>"):
        doc_id = doc_match.group("doc_id").strip()
        if doc_id not in cited_doc_ids:
            continue
        filtered = _filter_doc_sentences(
            doc_match.group("body").rstrip(), deg_contents
        )
        kept.append(f"[{doc_id}]\n{filtered}")

    if kept:
        first_pos = body.index("\n[")
        header = body[:first_pos].strip() + "\n\n"
    else:
        header = "Retrieved Documents (0):\n"

    new_body = header + "\n\n".join(kept)
    new_body = re.sub(
        r"Retrieved Documents \(\d+\)",
        f"Retrieved Documents ({len(kept)})",
        new_body,
        count=1,
    )
    return f"<observation>\n{new_body}\n\n</observation>"


def _fold_observation_text_heavy(
    obs_text: str,
    n_cited: int,
    search_query: str,
) -> str:
    """Replace an observation with a compact retrieval trace."""
    if not re.search(r"<observation>\n(.*?)\n</observation>", obs_text, re.DOTALL):
        return obs_text
    query_display = search_query.strip() or "—"
    if n_cited > 0:
        message = (
            f'[Searched "{query_display}" — {n_cited} relevant doc(s) '
            "found, evidence added to DEG]"
        )
    else:
        message = (
            f'[Searched "{query_display}" — no relevant docs found, '
            "try a different query]"
        )
    return f"<observation>\n{message}\n</observation>"


def parse_reasoner_output(raw: str) -> ReasonerOutput:
    """Parse a raw model response into a :class:`ReasonerOutput`."""
    think = _extract_tag(raw, "think")
    evidence_updates = _parse_json_block(_extract_tag(raw, "update_evidence"))
    answer = _extract_tag(raw, "answer")
    search_query = _extract_tag(raw, "search")

    if answer:
        search_query = ""
    elif not search_query:
        logger.warning("Reasoner: neither <answer> nor <search> found in output.")

    return ReasonerOutput(
        think=think,
        evidence_updates=evidence_updates,
        search_query=search_query,
        answer=answer or None,
        raw_response=raw,
    )


class Reasoner:
    """DEG-aware multi-turn reasoner with always-on memory folding."""

    _FOLDING_LEVELS = {"weak", "medium", "heavy"}

    def __init__(self, llm_model, folding_level: str = "weak") -> None:
        """Initialise the CompassRAG reasoner.

        Args:
            llm_model: A BaseLLM-compatible model.
            folding_level: ``weak``, ``medium``, or ``heavy``.
        """
        if folding_level not in self._FOLDING_LEVELS:
            choices = ", ".join(sorted(self._FOLDING_LEVELS))
            raise ValueError(
                f"Unknown folding_level={folding_level!r}; choose one of: {choices}"
            )
        self.llm_model = llm_model
        self.folding_level = folding_level
        self.system_prompt = SYSTEM_PROMPT
        self._history: List[Dict[str, str]] = []
        self._obs_slots: List[tuple] = []

    def start_episode(self, question: str, evidence_graph_summary: str) -> None:
        """Start a question with its initial DEG state."""
        first_user = (
            f"Question: {question}\n\n"
            f"<evidence_graph>\n{evidence_graph_summary}\n</evidence_graph>"
        )
        self._history = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": first_user},
        ]
        self._obs_slots = []

    def inject_final_turn_warning(self, max_turns: int) -> None:
        """Require an answer on the final model turn."""
        self._history.append({
            "role": "user",
            "content": (
                f"[System] You have reached the final turn "
                f"(turn {max_turns}/{max_turns}). You MUST provide an "
                f"<answer> in this response based on the evidence collected "
                f"so far. Do not issue another <search>."
            ),
        })

    def step(self) -> ReasonerOutput:
        """Run one model call over the current history."""
        logger.info(
            "Reasoner: calling LLM (history length=%d messages).",
            len(self._history),
        )
        raw_response, _metadata, _cache_hit = self.llm_model.infer(self._history)
        logger.debug("Reasoner raw (300): %s", raw_response[:300])
        result = parse_reasoner_output(raw_response)
        if result.has_answer:
            logger.info("Reasoner: chose ANSWER.")
        else:
            logger.info("Reasoner: chose SEARCH. query=%s", result.search_query[:80])
        return result

    def append_assistant(self, raw_response: str) -> None:
        """Append the model's response to the conversation."""
        self._history.append({"role": "assistant", "content": raw_response})

    def append_observation(
        self,
        obs: Observation,
        search_query: str = "",
    ) -> None:
        """Append a full observation and remember its folding metadata."""
        self._history.append({"role": "user", "content": obs.to_text()})
        self._obs_slots.append(
            (len(self._history) - 1, list(obs.doc_ids), search_query)
        )

    def fold_last_observation(
        self,
        cited_doc_ids: Set[str],
        deg_contents: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Fold the previously processed observation at the selected level."""
        if len(self._obs_slots) < 2:
            return None

        slot_idx, slot_doc_ids, slot_query = self._obs_slots[-2]
        cited_set = set(cited_doc_ids or set())

        if self.folding_level == "heavy":
            if not slot_doc_ids:
                return None
            n_cited = len(cited_set & set(slot_doc_ids))
            old_content = self._history[slot_idx]["content"]
            folded_content = _fold_observation_text_heavy(
                old_content, n_cited, slot_query
            )
            if folded_content != old_content:
                self._history[slot_idx]["content"] = folded_content
                logger.debug(
                    "fold_last_observation[heavy]: stubbed %d docs (%d cited) "
                    "at history[%d]",
                    len(slot_doc_ids),
                    n_cited,
                    slot_idx,
                )
                return folded_content
            return None

        if self.folding_level == "medium":
            if not deg_contents:
                logger.warning(
                    "fold_last_observation[medium]: no deg_contents, "
                    "falling back to weak."
                )
            else:
                old_content = self._history[slot_idx]["content"]
                folded_content = _fold_observation_text_medium(
                    old_content, cited_set, deg_contents
                )
                if folded_content != old_content:
                    self._history[slot_idx]["content"] = folded_content
                    n_cited = len(cited_set & set(slot_doc_ids))
                    logger.debug(
                        "fold_last_observation[medium]: filtered %d cited docs "
                        "at history[%d]",
                        n_cited,
                        slot_idx,
                    )
                    return folded_content
                return None

        folded_ids = set(slot_doc_ids) - cited_set
        if not folded_ids:
            return None
        old_content = self._history[slot_idx]["content"]
        folded_content = _fold_observation_text(old_content, folded_ids)
        if folded_content != old_content:
            self._history[slot_idx]["content"] = folded_content
            logger.debug(
                "fold_last_observation[weak]: folded %d / %d docs at history[%d]",
                len(folded_ids),
                len(slot_doc_ids),
                slot_idx,
            )
            return folded_content
        return None

    def update_deg_summary(self, evidence_graph_summary: str) -> None:
        """Replace stale DEG messages with the latest compact state."""
        new_content = (
            f"<evidence_graph>\n{evidence_graph_summary}\n</evidence_graph>"
        )

        compacted: List[Dict[str, str]] = []
        index_map: Dict[int, int] = {}
        for old_idx, message in enumerate(self._history):
            if (message["role"] == "user"
                    and "<evidence_graph>" in message["content"]):
                continue
            index_map[old_idx] = len(compacted)
            compacted.append(message)
        self._history = compacted

        remapped_slots = []
        for old_idx, doc_ids, query in self._obs_slots:
            if old_idx in index_map:
                remapped_slots.append((index_map[old_idx], doc_ids, query))
        self._obs_slots = remapped_slots
        self._history.append({"role": "user", "content": new_content})
