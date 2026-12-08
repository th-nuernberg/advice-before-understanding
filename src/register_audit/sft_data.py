"""Training pools for the counsellor-side adapters.

Every counsellor turn of a training conversation becomes one sample: the
prompt holds a setting-specific system prompt and all earlier turns (client
turns visible as context), the completion is the counsellor turn. Only the
completion contributes to the loss.

Two pools are used in the paper:

professional
    Conversations written by professional counsellors: GEMCo-A and GEMCo-B,
    HOPE, AnnoMI and CounselChat, each paired with its translation into the
    other language (German/English). 17,806 training rows.
synthetic
    Synthetic and peer-support corpora (ESConv, ExTES, MentalChat16K, PsyDial,
    SoulChat, MI Dataset, EmpatheticDialogues), capped at 2,540 rows per
    corpus with seed 42 to match the size of the professional pool. Used for
    the negative control.

Input is a JSONL file of conversation records in the schema described in
``register_audit.data`` (one record per conversation, ``corpus`` naming the
source and ``-de`` / ``-en`` marking translations). Only the train and dev
splits are used; the split comes from the record's ``split`` field or, if
absent, from the hashed split of the source corpus, so translations follow
their source (:func:`register_audit.data.record_split`). PsyDefConv is
excluded because it overlaps with ESConv.

The corpora themselves are not redistributed; obtain them from their sources
under their licences.

Usage::

    python -m register_audit.sft_data conversations.jsonl --pool professional \\
        --languages de en --out-dir data/multilingual_sft/professional_de_en
    python -m register_audit.sft_data conversations.jsonl --pool synthetic \\
        --max-per-corpus 2540 --out-dir data/multilingual_sft/synth_de_en
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from .data import record_split

SETTING_PROMPTS_DE = {
    "email": "Du bist Berater(in) in einer E-Mail-Beratung.",
    "chat": "Du bist Berater(in) in einer Chat-Beratung.",
    "chat_prefix": "Du bist Berater(in) in einer Chat-Beratung.",
    "session_transcript": "Du bist Berater(in) in einem Beratungs-Sitzungstranskript.",
    "forum_qa": "Du bist Berater(in) in einer Online-Forum-Beratung.",
    "forum_thread": "Du bist Berater(in) in einem Online-Peer-Support-Forum.",
    "empathetic_dialogue": "Du führst ein unterstützendes Gespräch.",
    "single_turn_qa": "Du bist Berater(in) und beantwortest eine einzelne Frage.",
    "synthetic_emotional_support_chat": "Du führst ein unterstützendes Chat-Gespräch.",
    "motivational_interviewing_forum": "Du bist Peer-Berater(in) in einem Online-Forum.",
    "synthetic_psy_dialog_chinese": "Du bist Berater(in) in einer Chat-Beratung.",
    "real_consult_augmented_chinese": "Du bist Berater(in) in einer Chat-Beratung.",
}

SETTING_PROMPTS_EN = {
    "email": "You are a counsellor in an email-based counselling service.",
    "chat": "You are a counsellor in an online chat-based counselling service.",
    "chat_prefix": "You are a counsellor in an online chat-based counselling service.",
    "session_transcript": "You are a counsellor in a recorded counselling session.",
    "forum_qa": "You are a licensed counsellor answering an online forum question.",
    "forum_thread": "You are a peer counsellor in an online support forum.",
    "empathetic_dialogue": "You are an empathetic conversation partner.",
    "single_turn_qa": "You are a counsellor answering a single client question.",
    "synthetic_emotional_support_chat": "You are providing emotional support in a chat conversation.",
    "motivational_interviewing_forum": "You are a peer counsellor in an online forum.",
    "synthetic_psy_dialog_chinese": "You are a counsellor in a chat-based counselling service.",
    "real_consult_augmented_chinese": "You are a counsellor in a chat-based counselling service.",
}

#: Corpus names admitted to each pool (exact match on ``record["corpus"]``).
PROFESSIONAL_CORPORA = frozenset({
    "gemco-a", "gemco-a-clean", "gemco-a-en",
    "gemco-b", "gemco-b-clean", "gemco-b-en",
    "hope", "hope-de",
    "annomi", "annomi-de",
    "counsel_chat", "counsel_chat-de",
})

SYNTHETIC_CORPORA = frozenset({
    "esconv", "extes", "mentalchat16k", "psydial", "soulchat",
    "mi_dataset", "empathetic_dialogues",
})

ALWAYS_EXCLUDED = frozenset({"psydefconv", "psydefconv-de"})


def system_prompt(language: str, setting_medium: str) -> str:
    table = SETTING_PROMPTS_EN if language.startswith("en") else SETTING_PROMPTS_DE
    default = ("Du bist in einem unterstützenden Gespräch." if language.startswith("de")
               else "You are in a supportive conversation.")
    return table.get(setting_medium, default)


def chat_history(messages: list[dict]) -> list[dict]:
    """Client/counsellor turns as chat messages, consecutive same-role turns joined."""
    chat: list[dict] = []
    for m in messages:
        text = (m.get("text") or "").strip()
        side = m.get("speaker_side", "")
        if not text or side not in ("support", "client"):
            continue
        role = "assistant" if side == "support" else "user"
        if chat and chat[-1]["role"] == role:
            chat[-1]["content"] += "\n\n" + text
        else:
            chat.append({"role": role, "content": text})
    return chat


def samples_from_record(record: dict, sys_prompt: str, setting_medium: str) -> Iterator[dict]:
    """One sample per counsellor turn that follows at least one client turn."""
    cur: list[dict] = [{"role": "system", "content": sys_prompt}]
    for i, msg in enumerate(chat_history(record.get("messages", []))):
        if msg["role"] == "assistant" and any(m["role"] == "user" for m in cur):
            yield {
                "source_corpus": record["corpus"],
                "source_record_id": record["record_id"],
                "target_turn_index": i,
                "setting_medium": setting_medium,
                "system_prompt": sys_prompt,
                "messages": cur + [msg],
                "completion_only": True,
            }
        cur.append(msg)


def _base_corpus(corpus: str) -> str:
    return corpus.removesuffix("-de").removesuffix("-en").removesuffix("-clean")


def build_pool(records, *, pool: str, languages: set[str] | None = None,
               extra_exclude: set[str] = frozenset(), max_per_corpus: int | None = None,
               seed: int = 42) -> tuple[list[dict], list[dict], dict]:
    include = PROFESSIONAL_CORPORA if pool == "professional" else SYNTHETIC_CORPORA
    excluded = ALWAYS_EXCLUDED | set(extra_exclude)
    train: dict[str, list[dict]] = defaultdict(list)
    dev: dict[str, list[dict]] = defaultdict(list)
    ordered: dict[str, list[dict]] = {"train": [], "dev": []}
    dropped = Counter()
    for record in records:
        corpus = record.get("corpus") or ""
        if corpus in excluded or _base_corpus(corpus) in excluded:
            dropped["excluded"] += 1
            continue
        if corpus not in include:
            continue
        lang = record.get("language", "")
        if languages and lang not in languages:
            dropped["language"] += 1
            continue
        split = record_split(record)
        if split not in ("train", "dev"):
            dropped["test"] += 1
            continue
        medium = (record.get("setting") or {}).get("medium", "")
        samples = list(samples_from_record(record, system_prompt(lang, medium), medium))
        (train if split == "train" else dev)[corpus].extend(samples)
        ordered[split].extend(samples)

    if max_per_corpus is not None:
        # cap per corpus after expansion; the dev cap keeps a 15 per cent ratio
        rng = random.Random(seed)
        cap_dev = max(1, int(round(max_per_corpus * 0.15)))
        for buf, cap in ((train, max_per_corpus), (dev, cap_dev)):
            for corpus_key in sorted(buf):
                samples = buf[corpus_key]
                if len(samples) > cap:
                    rng.shuffle(samples)
                    buf[corpus_key] = samples[:cap]

        train_rows = [s for k in sorted(train) for s in train[k]]
        dev_rows = [s for k in sorted(dev) for s in dev[k]]
    else:
        # uncapped pools keep the order of the input records
        train_rows, dev_rows = ordered["train"], ordered["dev"]
    summary = {
        "pool": pool,
        "totals": {"train": len(train_rows), "dev": len(dev_rows)},
        "per_corpus_train": {k: len(v) for k, v in train.items()},
        "per_corpus_dev": {k: len(v) for k, v in dev.items()},
        "dropped_records": dict(dropped),
        "languages": sorted(languages) if languages else "all",
    }
    return train_rows, dev_rows, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conversations", type=Path, help="conversation records (JSONL)")
    ap.add_argument("--pool", required=True, choices=["professional", "synthetic"])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--languages", nargs="*", default=None, help="e.g. de en (default: all)")
    ap.add_argument("--exclude-corpora", nargs="*", default=[])
    ap.add_argument("--max-per-corpus", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    with args.conversations.open(encoding="utf-8") as handle:
        records = (json.loads(line) for line in handle if line.strip())
        train, dev, summary = build_pool(
            records, pool=args.pool, languages=set(args.languages) if args.languages else None,
            extra_exclude=set(args.exclude_corpora), max_per_corpus=args.max_per_corpus,
            seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("dev", dev)):
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out_dir / "_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(json.dumps(summary["totals"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
