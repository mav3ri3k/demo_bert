"""Bag-of-words vector arithmetic helpers for BERT embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import torch

from .embedder import BertEmbedder


@dataclass
class AnalogyRunner:
    """Compute cosine similarities for analogies using summed token embeddings."""

    embedder: BertEmbedder
    candidate_pool: Sequence[str]
    _candidate_vectors: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.refresh_candidates(self.candidate_pool)

    def refresh_candidates(self, candidates: Sequence[str]) -> None:
        unique = list(dict.fromkeys(word.strip() for word in candidates if word.strip()))
        if not unique:
            raise ValueError("Candidate pool must contain at least one token.")
        self.candidate_pool = tuple(unique)
        self._candidate_vectors = self.embedder.embed(self.candidate_pool)

    def run(
        self,
        positive: Iterable[str],
        negative: Iterable[str],
        *,
        top_k: int = 3,
        exclude_inputs: bool = True,
    ) -> List[Tuple[str, float]]:
        positive_tokens = list(positive)
        negative_tokens = list(negative)
        if not positive_tokens:
            raise ValueError("Provide at least one positive word for the analogy.")

        target_vector = self._compose(positive_tokens, negative_tokens)
        scores = torch.matmul(self._candidate_vectors, target_vector)
        ordering = torch.argsort(scores, descending=True)
        excluded = set(_normalize_token(token) for token in positive_tokens)
        excluded.update(_normalize_token(token) for token in negative_tokens)

        results: List[Tuple[str, float]] = []
        for index in ordering.tolist():
            token = self.candidate_pool[index]
            if exclude_inputs and _normalize_token(token) in excluded:
                continue
            score = float(scores[index].item())
            results.append((token, score))
            if len(results) >= top_k:
                break
        return results

    def compose_vector(
        self,
        positive: Sequence[str],
        negative: Sequence[str],
    ) -> torch.Tensor:
        return self._compose(list(positive), list(negative))

    def candidate_vector(self, token: str) -> torch.Tensor:
        if token not in self.candidate_pool:
            raise KeyError(f"Token '{token}' not found in candidate pool.")
        index = self.candidate_pool.index(token)
        return self._candidate_vectors[index]

    def _compose(
        self,
        positive_tokens: Sequence[str],
        negative_tokens: Sequence[str],
    ) -> torch.Tensor:
        tokens = list(positive_tokens) + list(negative_tokens)
        if not tokens:
            raise ValueError("Analogy requires at least one token.")
        token_vectors = self.embedder.embed(tokens)
        pos_count = len(positive_tokens)
        pos_vec = token_vectors[:pos_count].sum(dim=0)
        if negative_tokens:
            neg_vec = token_vectors[pos_count:].sum(dim=0)
        else:
            neg_vec = torch.zeros_like(pos_vec)
        composed = pos_vec - neg_vec
        norm = torch.linalg.norm(composed)
        if torch.isfinite(norm) and norm > 0:
            composed = composed / norm
        return composed


def _normalize_token(token: str) -> str:
    return token.strip().lower()
