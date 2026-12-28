"""Conservative whole-task gate for controlled simplification statements."""

from __future__ import annotations

import re

_PATTERNS = (
    re.compile(r"Simplify\s+\$[^$]+\$\.", re.I),
    re.compile(r"Rewrite\s+\$[^$]+\$\s+in an equivalent simplified form\.", re.I),
    re.compile(r"Give a simplified expression equivalent to\s+\$[^$]+\$\.", re.I),
)


def whole_task_proven(query: str, document: str, *, equivalent: bool,
                      parser_coverage: float) -> bool:
    """Require exact supported task intent plus exact canonical formula proof.

    The parser handles the entire single formula in these controlled sentences.
    Any extra text, formula, or unsupported task type leaves priority disabled.
    """
    if not equivalent or parser_coverage != 1.0:
        return False
    return all(any(pattern.fullmatch(text.strip()) for pattern in _PATTERNS)
               for text in (query, document))
