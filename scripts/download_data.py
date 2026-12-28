"""Pin and download the minimal, nonduplicated MathNet source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.json"
RAW = ROOT / "data" / "raw"
API = "https://huggingface.co/api/datasets/"
REPOS = ("ShadenA/MathNet", "ShadenA/MathNet-Retrieve")
TIMEOUT = (15, 120)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_oid(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_tree(session: requests.Session, repo: str, revision: str, folder: str):
    url = f"{API}{repo}/tree/{revision}/{folder}?expand=true"
    while url:
        response = session.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        yield from response.json()
        url = response.links.get("next", {}).get("url")


def build_manifest(session: requests.Session) -> dict:
    sources = {}
    files = []
    for repo in REPOS:
        response = session.get(API + repo, timeout=TIMEOUT)
        response.raise_for_status()
        info = response.json()
        revision = info["sha"]
        card = info.get("cardData", {})
        sources[repo] = {
            "url": f"https://huggingface.co/datasets/{repo}",
            "revision": revision,
            "license": card.get("license"),
            "license_note": (
                "Dataset card says original national-team rights may take precedence."
                if repo == "ShadenA/MathNet"
                else "CC BY 4.0 per dataset card."
            ),
            "configs": card.get("configs", []),
        }
        if repo == "ShadenA/MathNet":
            entries = list_tree(session, repo, revision, "data/all")
            chosen = (
                e
                for e in entries
                if e.get("type") == "file" and e["path"].endswith(".parquet")
            )
        else:
            entries = list_tree(session, repo, revision, "easy")
            selected = {"easy/corpus.jsonl", "easy/queries.jsonl"}
            first = (e for e in entries if e.get("path") in selected)
            others = []
            for tier in ("easy", "medium", "hard"):
                others.extend(
                    e
                    for e in list_tree(session, repo, revision, f"{tier}/qrels")
                    if e.get("path") == f"{tier}/qrels/test.jsonl"
                )
            chosen = list(first) + others
        for entry in chosen:
            remote = entry["path"]
            local = (
                "mathnet/" + remote
                if repo == "ShadenA/MathNet"
                else "mathnet_retrieve/" + remote
            )
            files.append(
                {
                    "repo": repo,
                    "remote_path": remote,
                    "local_path": local,
                    "size": entry["size"],
                    "sha256": entry.get("lfs", {}).get("oid"),
                    "git_oid": entry["oid"],
                }
            )
    files.sort(key=lambda item: item["local_path"])
    if (
        not any(f["repo"] == "ShadenA/MathNet" for f in files)
        or sum(f["repo"] == "ShadenA/MathNet-Retrieve" for f in files) != 5
    ):
        raise RuntimeError(f"Unexpected source file selection: {len(files)} files")
    return {
        "format_version": 1,
        "sources": sources,
        "files": files,
        "selection": "MathNet/all Parquet only; one shared retrieval corpus and queries; one JSONL qrels per tier. No redundant country configs, TSV qrels, or copied tier corpora.",
    }


def download(
    session: requests.Session, manifest: dict, only: str | None = None
) -> None:
    for entry in manifest["files"]:
        if only and entry["repo"] != only:
            continue
        target = RAW / entry["local_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get("sha256")
        if target.exists() and target.stat().st_size == entry["size"]:
            actual = sha256(target)
            if expected is None:
                if git_blob_oid(target) == entry["git_oid"]:
                    entry["sha256"] = actual
                    expected = actual
            if actual == expected:
                print(f"verified {entry['local_path']}", flush=True)
                continue
        revision = manifest["sources"][entry["repo"]]["revision"]
        url = (
            f"https://huggingface.co/datasets/{entry['repo']}/resolve/{revision}/"
            f"{quote(entry['remote_path'], safe='/')}?download=true"
        )
        temp = target.with_name(target.name + ".part")
        try:
            with session.get(url, stream=True, timeout=TIMEOUT) as response:
                response.raise_for_status()
                with temp.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            actual = sha256(temp)
            if temp.stat().st_size != entry["size"] or (
                expected and actual != expected
            ):
                raise ValueError(f"Integrity failure: {entry['local_path']}")
            if not entry.get("sha256") and git_blob_oid(temp) != entry["git_oid"]:
                raise ValueError(f"Git blob mismatch: {entry['local_path']}")
            if not expected:
                entry["sha256"] = actual
            os.replace(temp, target)
            MANIFEST.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"downloaded {entry['local_path']} ({entry['size']} bytes)", flush=True
            )
        finally:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-manifest",
        action="store_true",
        help="Pin current source revisions; refuses to overwrite an existing manifest",
    )
    parser.add_argument(
        "--only",
        choices=REPOS,
        help="Download one source, retaining the pinned manifest",
    )
    args = parser.parse_args()
    with requests.Session() as session:
        if args.init_manifest:
            if MANIFEST.exists():
                raise FileExistsError(f"Refusing to replace pinned {MANIFEST}")
            MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            manifest = build_manifest(session)
            MANIFEST.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        download(session, manifest, args.only)


if __name__ == "__main__":
    main()
