"""Indexed duplicate search and group construction; no corpus-wide pairwise scan."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz

from .text import WORD_RE, formula_signature


def tokens(text: str) -> frozenset[str]:
    return frozenset(
        word for word in WORD_RE.findall(text.casefold()) if len(word) >= 3
    )


def formula_keys(row: dict) -> set[str]:
    return {
        key
        for expression in row.get("formulas", [])
        if len(key := formula_signature(expression)) >= 20
    }


class CandidateIndex:
    def __init__(
        self, rows: list[dict], max_token_df: int = 100, max_formula_df: int = 4
    ):
        self.rows = rows
        self.token_sets = [tokens(row["match_text"]) for row in rows]
        self.raw = defaultdict(list)
        self.normalized = defaultdict(list)
        self.identifiers = defaultdict(list)
        self.token_df = Counter(word for bag in self.token_sets for word in bag)
        self.token_postings = defaultdict(list)
        self.formula_sets = [formula_keys(row) for row in rows]
        self.formula_df = Counter(key for bag in self.formula_sets for key in bag)
        self.formula_postings = defaultdict(list)
        for i, row in enumerate(rows):
            self.raw[row["raw_text"]].append(i)
            self.normalized[row["match_text"]].append(i)
            self.identifiers[row.get("family_id", row.get("id"))].append(i)
            for word in self.token_sets[i]:
                if self.token_df[word] <= max_token_df:
                    self.token_postings[word].append(i)
            for key in self.formula_sets[i]:
                if self.formula_df[key] <= max_formula_df:
                    self.formula_postings[key].append(i)

    def find_all(
        self,
        row: dict,
        *,
        max_rare_tokens: int = 12,
        fuzzy_threshold: float = 0.86,
        jaccard_threshold: float = 0.78,
        same_index: int | None = None,
    ) -> list[tuple[str, int, float]]:
        """Return all indexed matches, needed to close within-source groups."""
        result: dict[tuple[str, int], float] = {}

        def add(reason: str, i: int, score: float = 1.0):
            if same_index is not None and i <= same_index:
                return
            result[(reason, i)] = max(score, result.get((reason, i), 0.0))

        identifier = row.get("id")
        if identifier:
            for i in self.identifiers.get(identifier, []):
                add("id", i)
        for i in self.raw.get(row["raw_text"], []):
            add("exact_text", i)
        for i in self.normalized.get(row["match_text"], []):
            add("normalized_text", i)
        for key in formula_keys(row):
            for i in self.formula_postings.get(key, []):
                add("rare_formula", i)
        bag = tokens(row["match_text"])
        rare = sorted(
            (self.token_df[word], word) for word in bag if word in self.token_postings
        )[:max_rare_tokens]
        candidates = Counter(i for _, word in rare for i in self.token_postings[word])
        for i, count in candidates.items():
            if count < 2 or (same_index is not None and i <= same_index):
                continue
            other = self.rows[i]["match_text"]
            length_ratio = min(len(other), len(row["match_text"])) / max(
                len(other), len(row["match_text"]), 1
            )
            if length_ratio < 0.65:
                continue
            intersection = len(bag & self.token_sets[i])
            jaccard = intersection / max(len(bag | self.token_sets[i]), 1)
            similarity = fuzz.ratio(row["match_text"], other) / 100
            if similarity >= fuzzy_threshold or jaccard >= jaccard_threshold:
                add("near_text", i, max(similarity, jaccard))
        return [(reason, i, score) for (reason, i), score in sorted(result.items())]

    def find(self, row: dict, **kwargs) -> dict[str, tuple[int, float]]:
        """Return the best representative for each reason in cross-dataset audit."""
        best: dict[str, tuple[int, float]] = {}
        for reason, i, score in self.find_all(row, **kwargs):
            if (
                reason not in best
                or score > best[reason][1]
                or (score == best[reason][1] and i < best[reason][0])
            ):
                best[reason] = (i, score)
        return best


@dataclass
class UnionFind:
    size: int

    def __post_init__(self):
        self.parent = list(range(self.size))
        self.rank = [0] * self.size

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
