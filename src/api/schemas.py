"""Pydantic request and response contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Method = Literal["math_bm25", "symbolic", "e5", "hybrid"]


class SearchRequest(BaseModel):
    text: str | None = Field(default=None, max_length=8192)
    latex: str | None = Field(default=None, max_length=4096)
    method: Method = "math_bm25"
    top_k: int = Field(default=10, ge=1, le=1000)

    @model_validator(mode="after")
    def require_content(self) -> "SearchRequest":
        if not (self.text and self.text.strip() or self.latex and self.latex.strip()):
            raise ValueError("Provide non-empty text or LaTeX")
        return self


class SearchResult(BaseModel):
    document_id: str
    text: str
    source: str
    license: str
    rank: int
    score: float
    method: Method


class SearchResponse(BaseModel):
    method: Method
    duration_ms: float
    score_note: str
    results: list[SearchResult]
