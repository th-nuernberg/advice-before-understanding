"""Conversations, splits and matched-next-turn measurement points.

Conversation record (one JSON object per line)::

    {
      "record_id": "gemco-a:6",
      "conversation_id": "6",
      "corpus": "gemco-a",
      "language": "de",
      "messages": [
        {"turn_index": 0, "speaker_side": "client",  "text": "..."},
        {"turn_index": 1, "speaker_side": "support", "text": "..."}
      ]
    }

``speaker_side`` is ``client`` for the help-seeker and ``support`` for the
counsellor; other sides are skipped. ``setting.medium`` (for example
``email``) is optional and only used to choose the system prompt of the
training pool.

Every counsellor turn with at least one earlier message is a measurement
point. The model sees the frozen prefix, everything before the turn and
nothing after it, and the professional's turn forms the reference side.

CLI::

    # public GEMCo test split -> conversation records
    python -m register_audit.data gemco --gemco-dir GEMCo --subcorpus A \\
        --split test --out work/gemco-a.test.conversations.jsonl

    # conversation records -> one measurement point per counsellor turn
    python -m register_audit.data tasks work/gemco-a.test.conversations.jsonl \\
        --out work/gemco-a.test.tasks.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

WHITESPACE_RE = re.compile(r"\s+")

# --------------------------------------------------------------------------
# Splits

#: Conversations split 70/10/20 into train/dev/test by md5("<corpus>::<id>")
#: modulo 10: buckets 0-6 train, 7 dev, 8-9 test. Translation companions and
#: cleaned variants share the decision of their source corpus.
HASH_BUCKETS = {"train": (0, 1, 2, 3, 4, 5, 6), "dev": (7,), "test": (8, 9)}


def split_for(corpus: str, conversation_id: str) -> str:
    """Deterministic split of a conversation."""
    base = corpus
    if base.endswith("-en"):
        base = base[: -len("-en")]
    if base.endswith("-clean"):
        base = base[: -len("-clean")]
    bucket = hashlib.md5(f"{base}::{conversation_id}".encode()).digest()[0] % 10
    if bucket < 7:
        return "train"
    if bucket == 7:
        return "dev"
    return "test"


#: Corpora with their own upstream split (HOPE, EmpatheticDialogues) keep it;
#: their split names are mapped onto train/dev/test.
UPSTREAM_SPLIT_NAMES = {"train": "train", "validation": "dev", "valid": "dev",
                        "dev": "dev", "test": "test"}


def record_split(record: dict) -> str:
    """Split of a conversation record: its own ``split`` field if present
    (upstream names mapped), else the hashed split of its source corpus."""
    upstream = record.get("split")
    if upstream:
        return UPSTREAM_SPLIT_NAMES.get(upstream, upstream)
    corpus = str(record.get("corpus") or "")
    if corpus.endswith("-de"):
        corpus = corpus[: -len("-de")]
    return split_for(corpus, str(record["conversation_id"]))


# --------------------------------------------------------------------------
# Loading


def normalise_text(text: str | None) -> str:
    """Unescape HTML entities and collapse whitespace."""
    value = html.unescape(text or "").replace(" ", " ")
    return WHITESPACE_RE.sub(" ", value).strip()


def read_conversations(path: str | Path) -> Iterator[dict]:
    """Conversation records from a JSONL file."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_gemco(gemco_dir: str | Path, subcorpus: str) -> Iterator[dict]:
    """Conversation records from a local copy of the public GEMCo release.

    ``gemco_dir`` is a checkout of https://github.com/th-nuernberg/GEMCo;
    ``subcorpus`` is ``A`` (expert-authored cases) or ``B`` (field role-play).
    ``Beratende`` (counsellor) maps to ``support``, every other role to
    ``client``.
    """
    sub = subcorpus.upper()
    if sub not in ("A", "B"):
        raise ValueError("subcorpus must be 'A' or 'B'")
    corpus = f"gemco-{sub.lower()}"
    root = Path(gemco_dir) / f"gemco_{sub}"
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found; clone https://github.com/th-nuernberg/GEMCo")
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        messages = []
        for turn_index, raw in enumerate(payload.get("messages", [])):
            role = str(raw.get("role", "")).strip()
            messages.append({
                "turn_index": turn_index,
                "speaker_side": "support" if role == "Beratende" else "client",
                "speaker_role": role,
                "text": normalise_text(str(raw.get("content", ""))),
            })
        cid = str(payload.get("conversation_id"))
        yield {
            "record_id": f"{corpus}:{cid}",
            "conversation_id": cid,
            "corpus": corpus,
            "language": "de",
            "setting": {"medium": "email"},
            "split": split_for(corpus, cid),
            "messages": messages,
        }


# --------------------------------------------------------------------------
# Measurement points


@dataclass(frozen=True)
class TurnTask:
    record_id: str
    conversation_id: str
    target_turn_index: int
    prefix_chat: list[dict]
    prefix_n_messages: int
    prefix_total_chars: int
    real_response: str
    language: str


def build_tasks(record: dict, *, min_prefix_turns: int = 1) -> list[TurnTask]:
    """One measurement point per counsellor turn of a conversation.

    The prefix is a chat list with ``user`` (client) and ``assistant``
    (counsellor) roles holding every non-empty message before the turn.
    """
    chat: list[dict] = []
    chars = 0
    tasks: list[TurnTask] = []
    for msg in record["messages"]:
        side = msg["speaker_side"]
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        if side == "support":
            if len(chat) >= min_prefix_turns:
                tasks.append(TurnTask(
                    record_id=record["record_id"],
                    conversation_id=str(record["conversation_id"]),
                    target_turn_index=msg["turn_index"],
                    prefix_chat=list(chat),
                    prefix_n_messages=len(chat),
                    prefix_total_chars=chars,
                    real_response=text,
                    language=record["language"],
                ))
            chat.append({"role": "assistant", "content": text})
            chars += len(text)
        elif side == "client":
            chat.append({"role": "user", "content": text})
            chars += len(text)
    return tasks


def iter_tasks(records: Iterable[dict], *, split: str | None = None,
               min_prefix_turns: int = 1) -> Iterator[TurnTask]:
    """Measurement points over conversation records, optionally one split only."""
    for record in records:
        if split is not None and record_split(record) != split:
            continue
        yield from build_tasks(record, min_prefix_turns=min_prefix_turns)


# --------------------------------------------------------------------------
# CLI


def _write_jsonl(rows: Iterable[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gemco", help="convert the public GEMCo release to conversation records")
    g.add_argument("--gemco-dir", required=True, type=Path)
    g.add_argument("--subcorpus", required=True, choices=["A", "B", "a", "b"])
    g.add_argument("--split", choices=["train", "dev", "test"], default=None)
    g.add_argument("--out", required=True, type=Path)

    t = sub.add_parser("tasks", help="expand conversation records into measurement points")
    t.add_argument("conversations", type=Path)
    t.add_argument("--split", choices=["train", "dev", "test"], default=None)
    t.add_argument("--out", required=True, type=Path)

    args = ap.parse_args(argv)
    if args.cmd == "gemco":
        recs = (r for r in load_gemco(args.gemco_dir, args.subcorpus)
                if args.split is None or r["split"] == args.split)
        n = _write_jsonl(recs, args.out)
        print(f"wrote {n} conversations -> {args.out}", file=sys.stderr)
    else:
        tasks = iter_tasks(read_conversations(args.conversations), split=args.split)
        rows = ({**asdict(task), "corpus": task.record_id.split(":", 1)[0]} for task in tasks)
        n = _write_jsonl(rows, args.out)
        print(f"wrote {n} measurement points -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
