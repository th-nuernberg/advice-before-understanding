"""Span segmentation with SaT (Segment any Text).

Each reply, the professional's and the model's, is split into spans of
semantically coherent text, typically a sentence and occasionally a clause.
The span, not the reply, is the unit of every comparison.

Reads a JSONL file with ``real_response`` and ``model_response`` per row and
writes ``real_spans`` / ``model_spans`` (and their counts). Existing span
fields are overwritten.

Usage::

    python -m register_audit.segment responses.jsonl --output segmented.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_SAT_MODEL = "sat-12l-sm"


class Segmenter:
    """Thin wrapper around ``wtpsplit.SaT``; the model loads on first use."""

    def __init__(self, model: str = DEFAULT_SAT_MODEL):
        self.model = model
        self._sat = None

    def __call__(self, text: str) -> list[str]:
        if self._sat is None:
            from wtpsplit import SaT

            self._sat = SaT(self.model)
        spans = self._sat.split(text or "", strip_whitespace=True)
        return [s for s in spans if s and s.strip()]


def segment_rows(rows: list[dict], segmenter: Segmenter) -> list[dict]:
    for i, row in enumerate(rows, start=1):
        for side in ("real", "model"):
            text = row.get(f"{side}_response")
            if text is None:
                continue
            spans = segmenter(text)
            row[f"{side}_spans"] = spans
            row[f"{side}_n_spans"] = len(spans)
        if i % 25 == 0:
            print(f"  segmented {i}/{len(rows)}", file=sys.stderr)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--sat-model", default=DEFAULT_SAT_MODEL)
    args = ap.parse_args(argv)

    with args.input.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    print(f"loaded {len(rows)} rows from {args.input}; SaT model {args.sat_model}", file=sys.stderr)
    segment_rows(rows, Segmenter(args.sat_model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
