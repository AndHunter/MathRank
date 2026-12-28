"""Text and formula features that preserve mathematical notation."""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Delimiters only. Contents are kept verbatim in the cleaned text.
MATH_RE = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$(?!\$)(.+?)(?<!\\)\$(?!\$)"
    r"|\\\[(.+?)\\\]|\\\((.+?)\\\)",
    re.DOTALL,
)
WORD_RE = re.compile(r"[^\W_]+|\\[A-Za-z]+", re.UNICODE)
YEAR_RE = re.compile(r"(?<!\d)(?:19[6-9]\d|20[0-2]\d)(?!\d)")
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(https?://[^)]+\)")
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")


def normalize_unicode_space(value: str | None) -> str:
    """NFC and whitespace normalization; relation signs and LaTeX stay intact."""
    value = unicodedata.normalize("NFC", value or "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(" " if ch.isspace() and ch != "\n" else ch for ch in value)
    value = "\n".join(
        re.sub(r"[ \t]+", " ", line).strip() for line in value.split("\n")
    )
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def clean_markdown(value: str | None) -> str:
    """Remove only transport markup; keep math delimiters and symbols."""
    value = normalize_unicode_space(value)
    value = re.sub(r"(?m)^#{1,6} +", "", value)
    value = IMAGE_RE.sub(lambda m: f"[image: {m.group(1)}]", value)
    value = LINK_RE.sub(lambda m: m.group(1), value)
    return value


def match_text(value: str | None) -> str:
    """Conservative canonical text for duplicate detection."""
    value = clean_markdown(value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def text_hash(value: str | None) -> str:
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()


def formulas(value: str | None) -> list[dict[str, str]]:
    result = []
    for match in MATH_RE.finditer(value or ""):
        expression = next(group for group in match.groups() if group is not None)
        delimiter = (
            "display"
            if match.group(1) is not None or match.group(3) is not None
            else "inline"
        )
        result.append({"latex": expression, "display": delimiter})
    return result


def formula_signature(expression: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", expression))


def formula_types(expression: str) -> list[str]:
    kinds = []
    if re.search(r"\\(?:frac|dfrac|tfrac)\b|/", expression):
        kinds.append("fraction")
    if re.search(r"\\(?:sum|prod|int|lim)\b", expression):
        kinds.append("aggregate")
    if re.search(r"[=<>≤≥≠]|\\(?:leq?|geq?|neq|equiv|mid|in)\b", expression):
        kinds.append("relation")
    if re.search(r"\^|_", expression):
        kinds.append("power_or_index")
    if re.search(r"\\(?:sqrt|root)\b", expression):
        kinds.append("root")
    if not kinds:
        kinds.append("other")
    return kinds


def features(value: str | None) -> dict:
    clean = clean_markdown(value)
    found = formulas(clean)
    kinds = [kind for item in found for kind in formula_types(item["latex"])]
    return {
        "clean_text": clean,
        "match_text": match_text(clean),
        "char_len": len(clean),
        "word_len": len(WORD_RE.findall(clean)),
        "formula_count": len(found),
        "display_formula_count": sum(item["display"] == "display" for item in found),
        "formula_types": kinds,
        "formulas": [item["latex"] for item in found],
    }


def year_from_competition(value: str | None) -> int | None:
    years = YEAR_RE.findall(value or "")
    return int(years[0]) if years else None
