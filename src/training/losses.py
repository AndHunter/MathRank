"""Numerically stable local InfoNCE with only two verified negatives."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def local_info_nce(
    query: torch.Tensor, documents: torch.Tensor, temperature: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """One positive at slot 0 and exactly two verified negatives at slots 1/2.

    No cross-query documents enter the denominator, preventing unverified
    in-batch false negatives.
    """
    if (
        query.ndim != 2
        or documents.ndim != 3
        or documents.shape[0] != query.shape[0]
        or documents.shape[1] != 3
        or documents.shape[2] != query.shape[1]
    ):
        raise ValueError("Expected query [B,D] and documents [B,3,D]")
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0, 1]")
    if query.shape[0] == 0:
        raise ValueError("Empty contrastive batch")
    query = F.normalize(query.float(), p=2, dim=-1)
    documents = F.normalize(documents.float(), p=2, dim=-1)
    cosine = torch.einsum("bd,bkd->bk", query, documents)
    targets = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
    loss = F.cross_entropy(cosine / temperature, targets)
    return loss, cosine
