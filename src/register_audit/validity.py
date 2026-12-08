"""Generation-validity rule.

A generation counts as degenerate when its text collapses into repetition:
longer than 800 characters AND a zlib compression ratio below 0.20 AND at
least one repeated 120-character window (stride 40, the repeat lying at least
120 characters back). The rule is content-based only: long but coherent
replies and truncated replies stay in.

Exclusion is paired. A degenerate generation removes its measurement point
from both sides of that model version's comparison, while human-only
references (the professional split-half band) stay complete.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

MIN_CHARS = 800
MAX_RATIO = 0.20
WIN = 120
STEP = 40


def degenerate(text: str) -> bool:
    """True when the generation collapses into repetition."""
    if len(text) <= MIN_CHARS:
        return False
    raw = text.encode("utf-8")
    if len(zlib.compress(raw, 9)) / len(raw) >= MAX_RATIO:
        return False
    seen: dict[str, int] = {}
    for i in range(0, len(text) - WIN, STEP):
        window = text[i:i + WIN]
        j = seen.get(window)
        if j is not None and i - j >= WIN:
            return True
        seen.setdefault(window, i)
    return False


def invalid_keys(rows, text_field: str = "model_response") -> set[tuple[str, int]]:
    """``(conversation_id, target_turn_index)`` keys of degenerate generations.

    ``rows`` is an iterable of record dicts or a path to a JSONL file.
    """
    if isinstance(rows, (str, Path)):
        with open(rows, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    bad: set[tuple[str, int]] = set()
    for r in rows:
        if degenerate(r.get(text_field) or ""):
            bad.add((str(r["conversation_id"]), int(r["target_turn_index"])))
    return bad
