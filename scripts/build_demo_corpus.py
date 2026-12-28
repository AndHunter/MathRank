"""Build the public v1 corpus from two original, CC0-attributed source files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo"


def build() -> Path:
    rows = []
    for name in ("problems.jsonl", "extra_problems.jsonl"):
        for line in (DEMO / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    ids = [row["id"] for row in rows]
    if len(rows) != 48 or len(set(ids)) != len(ids):
        raise ValueError("Expected 48 unique demo prompts")
    if any(
        row.get("source") != "MathRank original demo examples"
        or row.get("license") != "CC0-1.0"
        or not row.get("text")
        for row in rows
    ):
        raise ValueError("Missing or inconsistent attribution")
    target = DEMO / "problems_v1.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\r\n" for row in rows)
    target.write_bytes(payload.encode("utf-8"))
    return target


if __name__ == "__main__":
    print(build())
