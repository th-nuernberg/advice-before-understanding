"""OnCoCo span labels from the released classifier.

OnCoCo reads text-based counselling as a process. Its released classifier
(``th-nuernberg/xlm-roberta-large-online-counseling-oncoco``, XLM-RoBERTa-large
trained on German counselling conversations written and labelled by experts
and their English translations) predicts a fine counsellor or client code per
utterance; the measurement projects it onto the nine top-level counsellor
categories.

Input text is prefixed with the speaker role the model expects; logits of the
other role's codes are masked. Every span of both the professional and the
model reply is classified as a counsellor span. Spans shorter than three
characters after stripping are left unlabelled (``None``).

Writes ``oncoco_{real,model}_span_{fine,coarse,score}`` per row.

Usage::

    python -m register_audit.oncoco segmented.jsonl --output oncoco.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_CHECKPOINT = "th-nuernberg/xlm-roberta-large-online-counseling-oncoco"

ROLE_PREFIX_DE = {"support": "Berater", "client": "Klient"}
ROLE_PREFIX_EN = {"support": "Counselor", "client": "Client"}


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


def coarse_label(fine_label: str) -> str:
    """Project a fine OnCoCo code onto the nine top-level categories."""
    parts = (fine_label or "").split("-")
    if len(parts) < 2:
        return "Other"
    level2 = parts[1]
    if level2 in ("FA", "FB"):
        return "Formalities (Begin)"
    if level2 == "FC":
        return "Formalities (End)"
    if level2 == "Mod":
        return "Moderation"
    if level2 == "O":
        return "Other"
    if level2 == "E":
        return "Analysis & Clarification"
    if level2 == "IF" and len(parts) >= 3:
        return {
            "AC": "Analysis & Clarification",
            "ACP": "Analysis & Clarification",
            "AO": "Agreement on Objectives",
            "Mot": "Creating Motivation",
            "RA": "Resource Activation",
            "HP": "Help & Problem Solving",
        }.get(parts[2], "Other")
    return "Other"


class OnCoCoClassifier:
    """Role-aware OnCoCo classifier; the model loads on first use."""

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None,
                 max_length: int = 512):
        self.checkpoint = checkpoint
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        self._id2label: dict[int, str] = {}
        self._role_ids: dict[str, list[int]] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint)
        self._model.to(self.device).eval()
        self._id2label = dict(self._model.config.id2label)
        for prefix in ("CO-", "CL-"):
            self._role_ids[prefix] = [i for i, lab in self._id2label.items()
                                      if str(lab).startswith(prefix)]

    def predict(self, texts: Sequence[str], sides: Sequence[str],
                language: str = "de") -> list[Prediction]:
        """Fine OnCoCo code and confidence per text; ``sides`` holds support/client."""
        if len(texts) != len(sides):
            raise ValueError("texts and sides must have equal length")
        self._load()
        import torch

        table = ROLE_PREFIX_DE if language.lower().startswith("de") else ROLE_PREFIX_EN
        prefixes = [table.get(side, table["support"]) for side in sides]
        enc = self._tokenizer(
            [f"{p}: {t}" for p, t in zip(prefixes, texts)],
            padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self._model(**enc).logits
        for i, prefix in enumerate(prefixes):
            wrong = "CL-" if prefix in ("Berater", "Counselor") else "CO-"
            for bad in self._role_ids.get(wrong, []):
                logits[i, bad] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        ids = probs.argmax(dim=-1).tolist()
        scores = probs.max(dim=-1).values.tolist()
        return [Prediction(self._id2label.get(i, str(i)), float(s)) for i, s in zip(ids, scores)]


def annotate_rows(rows: list[dict], clf: OnCoCoClassifier, *, batch_size: int = 16,
                  min_span_chars: int = 3, language: str = "de") -> list[dict]:
    """Add span-level OnCoCo labels for both sides of every row."""
    for side in ("real", "model"):
        for r in rows:
            n = len(r.get(f"{side}_spans") or [])
            for kind in ("fine", "coarse", "score"):
                r[f"oncoco_{side}_span_{kind}"] = [None] * n
        jobs = [(i, j, s.strip()) for i, r in enumerate(rows)
                for j, s in enumerate(r.get(f"{side}_spans") or [])
                if s and len(s.strip()) >= min_span_chars]
        print(f"  {side}: {len(jobs)} spans", file=sys.stderr)
        for k in range(0, len(jobs), batch_size):
            chunk = jobs[k:k + batch_size]
            preds = clf.predict([t for _, _, t in chunk], ["support"] * len(chunk), language=language)
            for (i, j, _), pred in zip(chunk, preds):
                rows[i][f"oncoco_{side}_span_fine"][j] = pred.label
                rows[i][f"oncoco_{side}_span_coarse"][j] = coarse_label(pred.label)
                rows[i][f"oncoco_{side}_span_score"][j] = pred.score
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="segmented JSONL (register_audit.segment)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--min-span-chars", type=int, default=3)
    ap.add_argument("--language", default="de",
                    help="role-prefix language; the paper uses the German prefixes on every scope")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    with args.input.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    print(f"loaded {len(rows)} rows from {args.input}", file=sys.stderr)
    annotate_rows(rows, OnCoCoClassifier(args.checkpoint, device=args.device),
                  batch_size=args.batch_size, min_span_chars=args.min_span_chars,
                  language=args.language)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
