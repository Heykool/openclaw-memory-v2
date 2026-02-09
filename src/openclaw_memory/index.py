import re
import math
import threading
import time
from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict
from .core import MemoryRecord, MemoryConfig

class InvertedIndex:
    """
    Maps tokens (from key, summary, tags) to sets of record IDs.
    Supports TF-IDF-like ranking and boolean queries.
    """

    def __init__(self):
        self._index: Dict[str, Set[str]] = defaultdict(set)
        self._doc_freq: Dict[str, int] = defaultdict(int)
        self._doc_count: int = 0
        self._lock = threading.Lock()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Lowercase, strip punctuation, split on whitespace."""
        return re.findall(r"[a-z0-9_]+", text.lower())

    def add(self, record: MemoryRecord):
        tokens = set()
        tokens.update(self.tokenize(record.key))
        tokens.update(self.tokenize(record.summary))
        for tag in record.tags:
            tokens.update(self.tokenize(tag))
        # include stringified metadata keys
        for mk in record.metadata:
            tokens.update(self.tokenize(mk))

        with self._lock:
            self._doc_count += 1
            for tok in tokens:
                if record.id not in self._index[tok]:
                    self._index[tok].add(record.id)
                    self._doc_freq[tok] += 1

    def remove(self, record: MemoryRecord):
        tokens = set()
        tokens.update(self.tokenize(record.key))
        tokens.update(self.tokenize(record.summary))
        for tag in record.tags:
            tokens.update(self.tokenize(tag))
        with self._lock:
            for tok in tokens:
                self._index[tok].discard(record.id)
                self._doc_freq[tok] = max(0, self._doc_freq.get(tok, 1) - 1)

    def search(
        self,
        query: str,
        top_k: int = 20,
        required_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Returns list of (record_id, score) sorted by TF-IDF relevance.
        """
        tokens = self.tokenize(query)
        if not tokens:
            return []

        scores: Dict[str, float] = defaultdict(float)
        with self._lock:
            for tok in tokens:
                ids = self._index.get(tok, set())
                if required_ids is not None:
                    ids = ids & required_ids
                df = max(self._doc_freq.get(tok, 0), 1)
                idf = math.log(1 + self._doc_count / df)
                for rid in ids:
                    scores[rid] += idf

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return ranked[:top_k]

    @property
    def vocabulary_size(self) -> int:
        return len(self._index)

class RelevanceEngine:
    """
    Computes a composite relevance score for each memory record
    at query time.
    """

    def __init__(self, config: MemoryConfig):
        self.config = config

    def score(
        self,
        record: MemoryRecord,
        query_text: str = "",
        text_score: float = 0.0,
        now: Optional[float] = None,
    ) -> float:
        now = now or time.time()
        age = max(now - record.accessed_at, 1.0)

        # Recency: exponential decay with configurable half-life
        recency = math.exp(
            -0.693 * age / max(self.config.relevance_half_life, 1.0)
        )

        # Frequency: log scale
        frequency = math.log1p(record.access_count) / 10.0

        # Importance: direct value [0, 1]
        importance = record.importance

        # Text relevance (already TF-IDF normalized)
        text_rel = min(text_score / 10.0, 1.0)

        # Weighted combination
        score = (
            0.30 * recency
            + 0.15 * frequency
            + 0.30 * importance
            + 0.25 * text_rel
        )
        return round(score, 6)

    def decay_importance(self, record: MemoryRecord, now: Optional[float] = None):
        """Apply time-based importance decay (called during GC)."""
        now = now or time.time()
        age = now - record.updated_at
        factor = math.exp(
            -0.693 * age / max(self.config.relevance_half_life, 1.0)
        )
        record.importance = max(
            record.importance * factor,
            self.config.min_importance,
        )
