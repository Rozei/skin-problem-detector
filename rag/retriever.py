"""Tiny RAG-style retriever over the curated knowledge base.

For each predicted condition, we have a handful of short topic snippets in
`knowledge_base.json` (what_it_is, otc_options, lifestyle, see_a_doctor).
This module ranks those snippets by their TF-IDF similarity to the user's
free-text symptom note and returns the top-k.

Why TF-IDF and not embeddings? Three reasons:
- The KB is < 50 short paragraphs. TF-IDF is plenty.
- No external API key, no model download, no GPU - works offline.
- Easy to swap for `sentence-transformers` later by replacing the vectorizer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Passage:
    condition: str
    topic: str
    text: str


class KnowledgeBase:
    def __init__(self, kb_path: str | Path) -> None:
        with open(kb_path, "r") as f:
            raw: Dict[str, List[dict]] = json.load(f)

        self.passages: List[Passage] = [
            Passage(condition=cond, topic=entry["topic"], text=entry["text"])
            for cond, entries in raw.items()
            for entry in entries
        ]

        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(p.text for p in self.passages)

    def retrieve(
        self,
        condition: str,
        symptom_note: str = "",
        top_k: int = 3,
    ) -> List[Passage]:
        """Return up to `top_k` passages for `condition`, ranked by relevance to `symptom_note`.

        If `symptom_note` is empty, fall back to a fixed canonical order:
        what_it_is → otc_options → lifestyle → see_a_doctor.
        """
        candidates = [
            (i, p) for i, p in enumerate(self.passages) if p.condition == condition
        ]
        if not candidates:
            return []

        if not symptom_note.strip():
            order = ["what_it_is", "otc_options", "lifestyle", "see_a_doctor"]
            return sorted(
                (p for _, p in candidates),
                key=lambda p: order.index(p.topic) if p.topic in order else len(order),
            )[:top_k]

        query_vec = self._vectorizer.transform([symptom_note])
        cand_indices = [i for i, _ in candidates]
        cand_matrix = self._matrix[cand_indices]
        sims = cosine_similarity(query_vec, cand_matrix)[0]

        ranked_idx = np.argsort(-sims)
        return [candidates[i][1] for i in ranked_idx[:top_k]]


def format_suggestions(passages: List[Passage]) -> str:
    """Render passages as user-facing markdown, grouped by topic."""
    if not passages:
        return "_No suggestions available for this prediction._"
    pretty_topic = {
        "what_it_is": "What this condition is",
        "otc_options": "Over-the-counter options",
        "lifestyle": "Lifestyle and skincare",
        "see_a_doctor": "When to see a doctor",
    }
    parts = []
    for p in passages:
        title = pretty_topic.get(p.topic, p.topic.replace("_", " ").title())
        parts.append(f"**{title}**\n\n{p.text}")
    return "\n\n".join(parts)
