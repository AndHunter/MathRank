"""Conservative ingestion of licensed SMT-LIB non-incremental benchmarks.

Raw archives and formula text stay outside Git. Only explicit file-level licences
are accepted; the Zenodo release-level licence is not used as a fallback.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import z3
import zstandard

LICENSE = re.compile(r'\(set-info\s+:license\s+"([^"\n]+)"\s*\)')
STATUS = re.compile(r"\(set-info\s+:status\s+([^\s\)]+)\s*\)")
LOGIC = re.compile(r"\(set-logic\s+(QF_LRA|QF_LIA)\s*\)")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def family_from_path(name: str) -> str:
    parts = name.split("/")
    if len(parts) < 4 or parts[0] != "non-incremental":
        raise ValueError(f"Unexpected benchmark path: {name}")
    return "/".join(parts[2:4]) if len(parts) > 4 else parts[2]


def stream_selected(
    archive: Path, families: set[str], max_bytes: int
) -> Iterator[tuple[str, bytes]]:
    """Stream only requested members, without unpacking an archive to disk."""
    with archive.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".smt2"):
                        continue
                    if member.size > max_bytes:
                        continue
                    if family_from_path(member.name) not in families:
                        continue
                    source = tar.extractfile(member)
                    if source is not None:
                        yield member.name, source.read()


def ast_size(expression: z3.ExprRef) -> int:
    stack = [expression]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        stack.extend(node.children())
    return len(seen)


def parse_source(
    path: str, data: bytes, *, source_record: str, timeout_ms: int, check: bool
) -> dict | None:
    """Return metadata and exact source text, or reject unsafe/unusable inputs.

    The validation deliberately excludes files without an explicit CC-BY-4.0
    declaration, contradictory formulas and timeouts in the evaluated split.
    A sealed test is parsed for schema/dedup only and never solver-labelled.
    """
    text = data.decode("utf-8", errors="replace")
    license_match = LICENSE.search(text)
    logic_match = LOGIC.search(text)
    if not license_match or not logic_match:
        return None
    license_url = license_match.group(1)
    if license_url.rstrip("/") != "https://creativecommons.org/licenses/by/4.0":
        return None
    if text.count("(check-sat") != 1 or "(push" in text or "(pop" in text:
        return None
    start = perf_counter()
    try:
        assertions = list(z3.parse_smt2_string(text))
    except z3.Z3Exception:
        return None
    if not assertions:
        return None
    expression = z3.And(*assertions)
    vars_by_name = {str(v): str(v.sort()) for v in z3.z3util.get_vars(expression)}
    if any(sort not in {"Int", "Real"} for sort in vars_by_name.values()):
        return None
    signature = tuple(sorted(vars_by_name.items()))
    canonical = "\n".join(sorted(z3.simplify(x).sexpr() for x in assertions))
    parse_ms = (perf_counter() - start) * 1000
    status_match = STATUS.search(text)
    status = status_match.group(1) if status_match else "missing"
    if status != "sat":
        return None
    degeneracy = "NOT_CHECKED"
    if check:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.add(expression)
        status = str(solver.check())
        if status != "sat":
            return None
        solver.reset()
        solver.add(z3.Not(expression))
        if str(solver.check()) != "sat":
            return None
        degeneracy = "ORDINARY"
    family = family_from_path(path)
    return {
        "formula_id": sha256(path.encode())[:20],
        "family_id": family,
        "origin_family": (
            family.split("/", 1)[1].split("-PT-")[0]
            if family.startswith("20220307-SMPT/")
            else family.split("/", 1)[0]
        ),
        "source_path": path,
        "source_record": source_record,
        "source_sha256": sha256(data),
        "licence": license_url,
        "licence_basis": "file_set_info",
        "logic": logic_match.group(1),
        "original_formula": text,
        "variable_signature": repr(signature),
        "num_variables": len(signature),
        "num_constraints": len(assertions),
        "ast_size": ast_size(expression),
        "normalized_hash": sha256(
            (logic_match.group(1) + repr(signature) + canonical).encode()
        ),
        "origin": (
            "source_derived_slack" if "more_slacked" in path else "source_native"
        ),
        "source_status": status_match.group(1) if status_match else "missing",
        "validation_status": status,
        "degeneracy": degeneracy,
        "parse_ms": parse_ms,
    }


def parse_expression(text: str) -> z3.BoolRef:
    return z3.And(*z3.parse_smt2_string(text))
