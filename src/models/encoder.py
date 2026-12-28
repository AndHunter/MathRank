"""Pinned, local inference for the three stage-4 embedding encoders."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.preprocessing.math_tokenizer import ALIASES
from src.preprocessing.text import MATH_RE


@dataclass(frozen=True)
class EncoderSpec:
    model_id: str
    revision: str
    family: str
    max_length: int
    batch_size: int
    query_instruction: str = ""
    device: str = "auto"
    local_path: str = ""
    artifact_sha256: str = ""


def select_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def normalize_math_text(text: str) -> str:
    """Normalize notation aliases only inside math spans; retain all relations."""
    aliases = sorted(ALIASES.items(), key=lambda pair: len(pair[0]), reverse=True)

    def replace(match):
        value = match.group(0)
        for original, normalized in aliases:
            value = value.replace(original, normalized)
        return value.replace("−", "-")

    return MATH_RE.sub(replace, text)


class FrozenEncoder:
    def __init__(self, spec: EncoderSpec, cache_dir: str | Path):
        if spec.family not in {"e5", "bge_m3", "qwen3"}:
            raise ValueError(f"Unsupported encoder family: {spec.family}")
        self.spec = spec
        self.cache_dir = Path(cache_dir)
        self.device = select_device(spec.device)
        self.dtype = (
            torch.float16
            if spec.family == "qwen3" and self.device == "cuda"
            else torch.float32
        )
        self.attention_impl = (
            "eager" if spec.family == "qwen3" and self.device == "xpu" else None
        )
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        # A pinned local snapshot prevents a model update during an experiment.
        if len(self.spec.revision) != 40 or any(
            char not in "0123456789abcdef" for char in self.spec.revision
        ):
            raise ValueError("Model revision must be a full 40-character commit SHA")
        path = (
            Path(self.spec.local_path)
            if self.spec.local_path
            else self.cache_dir
            / ("models--" + self.spec.model_id.replace("/", "--"))
            / "snapshots"
            / self.spec.revision
        )
        if not (path / "config.json").exists() or not any(
            (path / name).exists()
            for name in ("model.safetensors", "pytorch_model.bin")
        ):
            raise FileNotFoundError(
                f"Pinned local model snapshot is incomplete: {path}"
            )
        if self.spec.local_path:
            weights = path / "model.safetensors"
            if not self.spec.artifact_sha256 or not weights.exists():
                raise ValueError(
                    "Fine-tuned local model requires a safetensors checksum"
                )
            hasher = hashlib.sha256()
            with weights.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            if digest != self.spec.artifact_sha256:
                raise ValueError("Fine-tuned model checksum mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, use_fast=True
        )
        if self.spec.family == "qwen3":
            self.tokenizer.padding_side = "left"
        model_options = (
            {"attn_implementation": self.attention_impl} if self.attention_impl else {}
        )
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, dtype=self.dtype, **model_options
        )
        self.model.to(self.device)
        self.model.eval()

    def _format(self, text: str, role: str) -> str:
        if role not in {"query", "document"}:
            raise ValueError("role must be query or document")
        if self.spec.family == "e5":
            return ("query: " if role == "query" else "passage: ") + text
        if self.spec.family == "qwen3" and role == "query":
            return f"Instruct: {self.spec.query_instruction}\nQuery:{text}"
        return text

    def _pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.spec.family == "e5":
            masked = hidden.masked_fill(~mask[..., None].bool(), 0.0)
            return masked.sum(dim=1) / mask.sum(dim=1)[..., None]
        if self.spec.family == "bge_m3":
            return hidden[:, 0]
        # Qwen's official last-token pooling works for left and right padding.
        if bool((mask[:, -1].sum() == mask.shape[0]).item()):
            return hidden[:, -1]
        positions = mask.sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]

    def encode(
        self, texts: Sequence[str], role: str, batch_size: int | None = None
    ) -> np.ndarray:
        self.load()
        assert self.model is not None and self.tokenizer is not None
        size = batch_size or self.spec.batch_size
        if size < 1:
            raise ValueError("batch_size must be positive")
        pieces: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), size):
                formatted = [
                    self._format(text, role) for text in texts[start : start + size]
                ]
                batch = self.tokenizer(
                    formatted,
                    padding=True,
                    truncation=True,
                    max_length=self.spec.max_length,
                    return_tensors="pt",
                )
                batch = {key: value.to(self.device) for key, value in batch.items()}
                outputs = self.model(**batch)
                vectors = self._pool(outputs.last_hidden_state, batch["attention_mask"])
                vectors = F.normalize(vectors.float(), p=2, dim=1)
                array = vectors.cpu().numpy().astype(np.float32, copy=False)
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"Non-finite embeddings from {self.spec.model_id}")
                pieces.append(array)
        if not pieces:
            return np.empty((0, 0), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(pieces, axis=0))

    def peak_vram_mb(self) -> float | None:
        if self.device == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
        if self.device == "xpu":
            return torch.xpu.max_memory_allocated() / 2**20
        return None
