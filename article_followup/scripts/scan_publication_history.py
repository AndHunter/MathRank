"""Check every reachable Git blob for large files, credentials and local paths."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_SUFFIXES = {
    ".csv",
    ".css",
    ".html",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".svg",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_SUFFIXES = {".cbm", ".safetensors", ".pt", ".pth", ".onnx"}
FORBIDDEN_PARTS = {"cache", "checkpoints", "raw", "logic_final", "logic_multisource"}
SECRET = re.compile(
    rb"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{20,})"
)
LOCAL = re.compile(
    rb"[A-Za-z]:[\\/](?:Users|Visual Studio Code Projects)[\\/]"
    + b"|/(?:ho"
    + b"me|Us"
    + rb"ers)/[^/\s]+/"
)


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=ROOT, input=data, capture_output=True, check=True
    ).stdout


def main() -> None:
    objects = git("rev-list", "--objects", "HEAD").decode().splitlines()
    paths = {
        line.split(" ", 1)[0]: line.split(" ", 1)[1] for line in objects if " " in line
    }
    metadata = (
        git(
            "cat-file",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
            data=("\n".join(paths) + "\n").encode(),
        )
        .decode()
        .splitlines()
    )
    blobs = []
    violations = []
    for line in metadata:
        oid, kind, size_str = line.split()
        if kind != "blob":
            continue
        size = int(size_str)
        path = paths[oid]
        blobs.append((path, size))
        parts = set(Path(path).parts)
        suffix = Path(path).suffix.lower()
        if size > 50_000_000 or suffix in FORBIDDEN_SUFFIXES or parts & FORBIDDEN_PARTS:
            violations.append({"path": path, "reason": "large_or_forbidden_file"})
        if suffix in TEXT_SUFFIXES or Path(path).name in {
            "Dockerfile",
            ".gitignore",
            ".gitattributes",
        }:
            content = git("cat-file", "blob", oid)
            if SECRET.search(content):
                violations.append({"path": path, "reason": "possible_credential"})
            if LOCAL.search(content):
                violations.append({"path": path, "reason": "local_absolute_path"})
    result = {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "reachable_blobs": len(blobs),
        "largest_blob_bytes": max(size for _, size in blobs),
        "violations": violations,
    }
    print(json.dumps(result, ensure_ascii=False))
    if violations:
        raise ValueError(f"Publication history contains {len(violations)} findings")


if __name__ == "__main__":
    main()
