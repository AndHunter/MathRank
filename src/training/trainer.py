"""Shared-E5 local contrastive training with resumable, equal-budget runs."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .dataset import TrainingExample
from .losses import local_info_nce


@dataclass(frozen=True)
class TrainingConfig:
    model_path: str
    original_revision: str
    max_length: int = 512
    microbatch_size: int = 8
    effective_batch_size: int = 16
    epochs: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    temperature: float = 0.05
    warmup_fraction: float = 0.10
    max_grad_norm: float = 1.0
    validation_every_steps: int = 28
    device: str = "auto"


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def load_initial(config: TrainingConfig):
    path = Path(config.model_path)
    if len(config.original_revision) != 40 or not (path / "config.json").exists():
        raise ValueError("Pinned E5 snapshot is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, use_fast=True
    )
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32)
    return model, tokenizer


def encode_triplet_batch(
    model, tokenizer, batch: list[TrainingExample], device: str, max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    size = len(batch)
    if not size:
        raise ValueError("Empty batch")
    texts = ["query: " + item.anchor for item in batch] + [
        "passage: " + value
        for item in batch
        for value in (item.positive, item.negative_1, item.negative_2)
    ]
    tokens = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    tokens = {name: value.to(device) for name, value in tokens.items()}
    output = model(**tokens)
    hidden = output.last_hidden_state
    mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    pooled = F.normalize(pooled.float(), p=2, dim=-1)
    return pooled[:size], pooled[size:].reshape(size, 3, -1)


def _peak_vram_mb(device: str) -> float | None:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "xpu":
        return torch.xpu.max_memory_allocated() / 2**20
    return None


def smoke_step(config: TrainingConfig, examples: list[TrainingExample]) -> dict:
    """One actual forward/backward/update; checks gradient, weight change and VRAM."""
    device = select_device(config.device)
    model, tokenizer = load_initial(config)
    model.to(device)
    model.train()
    if device == "xpu":
        torch.xpu.reset_peak_memory_stats()
    elif device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    batch = examples[: config.microbatch_size]
    parameter = next(p for p in model.parameters() if p.requires_grad)
    before = parameter.detach().clone()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    start = time.perf_counter()
    query, documents = encode_triplet_batch(
        model, tokenizer, batch, device, config.max_length
    )
    loss, cosine = local_info_nce(query, documents, config.temperature)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite smoke loss")
    loss.backward()
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    )
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ValueError("Missing or non-finite gradients")
    optimizer.step()
    changed = bool((parameter.detach() - before).abs().max().item() > 0)
    if not changed:
        raise ValueError("Smoke optimizer did not change weights")
    if device in {"xpu", "cuda"}:
        getattr(torch, device).synchronize()
    result = {
        "device": device,
        "microbatch_size": len(batch),
        "loss": float(loss.detach().cpu()),
        "gradient_norm": grad_norm,
        "weights_changed": changed,
        "seconds": time.perf_counter() - start,
        "peak_vram_mb": _peak_vram_mb(device),
        "cosine_positive": float(cosine[:, 0].mean().detach().cpu()),
        "cosine_negative": float(cosine[:, 1:].mean().detach().cpu()),
    }
    del model, optimizer, before, parameter
    gc.collect()
    if device == "xpu":
        torch.xpu.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return result


def _evaluate_loss(
    model,
    tokenizer,
    examples: list[TrainingExample],
    config: TrainingConfig,
    device: str,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = total_positive = total_negative = 0.0
    with torch.inference_mode():
        for start in range(0, len(examples), config.microbatch_size):
            batch = examples[start : start + config.microbatch_size]
            query, docs = encode_triplet_batch(
                model, tokenizer, batch, device, config.max_length
            )
            loss, scores = local_info_nce(query, docs, config.temperature)
            size = len(batch)
            total_loss += float(loss) * size
            total_positive += float(scores[:, 0].mean()) * size
            total_negative += float(scores[:, 1:].mean()) * size
    model.train()
    count = len(examples)
    return total_loss / count, total_positive / count, total_negative / count


def _write_log(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rng_state(device: str) -> dict:
    state = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if device == "cuda":
        state["device"] = torch.cuda.get_rng_state()
    elif device == "xpu":
        state["device"] = torch.xpu.get_rng_state()
    return state


def _restore_rng(state: dict, device: str):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if device == "cuda" and "device" in state:
        torch.cuda.set_rng_state(state["device"])
    elif device == "xpu" and "device" in state:
        torch.xpu.set_rng_state(state["device"])


def train_run(
    dataset_id: str,
    examples: list[TrainingExample],
    train_ids: list[str],
    validation_ids: list[str],
    config: TrainingConfig,
    seed: int,
    output: Path,
    resume: bool = True,
) -> dict:
    if config.effective_batch_size % config.microbatch_size:
        raise ValueError("Effective batch must be multiple of microbatch")
    by_id = {item.group_id: item for item in examples}
    train_examples = [by_id[group_id] for group_id in train_ids]
    validation = [by_id[group_id] for group_id in validation_ids]
    if len(train_examples) % config.effective_batch_size:
        raise ValueError(
            "Exact effective batch size requires divisible training groups"
        )
    device = select_device(config.device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "xpu":
        torch.xpu.manual_seed(seed)
        torch.xpu.reset_peak_memory_stats()
    elif device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_initial(config)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    updates_per_epoch = len(train_examples) // config.effective_batch_size
    total_updates = updates_per_epoch * config.epochs
    warmup = max(1, round(config.warmup_fraction * total_updates))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    output.mkdir(parents=True, exist_ok=True)
    last_path = output / "last.pt"
    export = output / "export"
    logs: list[dict] = []
    step = 0
    best_loss = float("inf")
    best_step = 0
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if (
            saved["dataset_id"] != dataset_id
            or saved["seed"] != seed
            or saved["total_updates"] != total_updates
        ):
            raise ValueError("Checkpoint is incompatible with this run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step, best_loss, best_step = (
            saved["step"],
            saved["best_loss"],
            saved["best_step"],
        )
        logs = saved["logs"]
        _restore_rng(saved["rng_state"], device)
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    start_time = time.perf_counter()
    accumulation = config.effective_batch_size // config.microbatch_size
    for epoch in range(config.epochs):
        ordered = list(train_examples)
        random.Random(f"{seed}|{epoch}").shuffle(ordered)
        for local_step in range(updates_per_epoch):
            global_step = epoch * updates_per_epoch + local_step + 1
            if global_step <= step:
                continue
            offset = local_step * config.effective_batch_size
            effective = ordered[offset : offset + config.effective_batch_size]
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = accumulated_pos = accumulated_neg = 0.0
            for micro in range(accumulation):
                batch = effective[
                    micro * config.microbatch_size : (micro + 1)
                    * config.microbatch_size
                ]
                query, docs = encode_triplet_batch(
                    model, tokenizer, batch, device, config.max_length
                )
                loss, scores = local_info_nce(query, docs, config.temperature)
                if not torch.isfinite(loss):
                    raise ValueError(
                        f"Non-finite loss at {dataset_id} step {global_step}"
                    )
                (loss / accumulation).backward()
                accumulated_loss += float(loss.detach()) / accumulation
                accumulated_pos += float(scores[:, 0].mean().detach()) / accumulation
                accumulated_neg += float(scores[:, 1:].mean().detach()) / accumulation
            norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            )
            if not math.isfinite(norm):
                raise ValueError(
                    f"Non-finite gradient at {dataset_id} step {global_step}"
                )
            optimizer.step()
            scheduler.step()
            peak_rss = max(peak_rss, process.memory_info().rss)
            row = {
                "step": global_step,
                "epoch": epoch + 1,
                "train_loss": accumulated_loss,
                "validation_loss": "",
                "learning_rate": scheduler.get_last_lr()[0],
                "gradient_norm": norm,
                "train_cosine_positive": accumulated_pos,
                "train_cosine_negative": accumulated_neg,
                "validation_cosine_positive": "",
                "validation_cosine_negative": "",
                "elapsed_seconds": time.perf_counter() - start_time,
                "peak_rss_mb": peak_rss / 2**20,
                "peak_vram_mb": _peak_vram_mb(device) or "",
            }
            logs.append(row)
            should_validate = (
                global_step % config.validation_every_steps == 0
                or global_step == total_updates
            )
            if should_validate:
                val_loss, val_pos, val_neg = _evaluate_loss(
                    model, tokenizer, validation, config, device
                )
                row.update(
                    validation_loss=val_loss,
                    validation_cosine_positive=val_pos,
                    validation_cosine_negative=val_neg,
                )
                if val_loss < best_loss:
                    best_loss, best_step = val_loss, global_step
                    export.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(export, safe_serialization=True)
                    tokenizer.save_pretrained(export)
                saved = {
                    "dataset_id": dataset_id,
                    "seed": seed,
                    "step": global_step,
                    "total_updates": total_updates,
                    "best_loss": best_loss,
                    "best_step": best_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "logs": logs,
                    "rng_state": _rng_state(device),
                }
                temporary = output / "last.tmp.pt"
                torch.save(saved, temporary)
                temporary.replace(last_path)
                _write_log(output / "training_log.csv", logs)
            if global_step % 10 == 0 or global_step == total_updates:
                print(
                    f"{dataset_id} step {global_step}/{total_updates} loss={accumulated_loss:.4f}",
                    flush=True,
                )
    weights = export / "model.safetensors"
    if not weights.exists():
        raise ValueError("No selected fine-tuned model")
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    result = {
        "dataset_id": dataset_id,
        "seed": seed,
        "best_step": best_step,
        "best_validation_loss": best_loss,
        "total_updates": total_updates,
        "training_seconds_this_invocation": time.perf_counter() - start_time,
        "training_seconds_total_logged": float(logs[-1]["elapsed_seconds"]),
        "peak_rss_mb": peak_rss / 2**20,
        "peak_vram_mb": _peak_vram_mb(device),
        "device": device,
        "export_path": str(export),
        "export_weights_sha256": digest.hexdigest(),
        "train_groups": len(train_examples),
        "validation_groups": len(validation),
        "warmup_steps": warmup,
    }
    (output / "run_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    del model, optimizer, scheduler
    gc.collect()
    if device == "xpu":
        torch.xpu.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return result
