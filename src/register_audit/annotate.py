"""HSS and VRM span labels from a zero-shot LLM labeller.

Two response-mode schemes are labelled span by span:

* Hill Helping Skills System (HSS; Hill 2009), twelve modes
  (AR, CQ, OQ, RS, RF, CH, IN, SD, IM, IF, DG, O).
* Stiles Verbal Response Modes (VRM; Stiles 1992), eight intents
  (D, E, A, C, Q, K, I, R).

The labeller receives batches of numbered spans and returns one code per span
as a JSON object ``{"labels": [...]}``. ``X`` marks empty or uncodable spans;
unknown codes map to ``X``; a batch that still fails after three attempts is
written as ``None``. The paper uses ``mistralai/Mistral-Medium-3.5-128B`` at
temperature 0 and batch size 10. Any OpenAI-compatible chat-completions
endpoint works; set it with ``--base-url`` / ``--api-key`` or the environment
variables ``LABELLER_BASE_URL`` and ``LABELLER_API_KEY``.

Writes ``{hill,vrm}_{real,model}_span`` per row. Rows already present in the
output (same ``conversation_id`` and ``target_turn_index``) are skipped, so an
interrupted run can be resumed.

Usage::

    python -m register_audit.annotate segmented.jsonl --scheme hss --output hss.jsonl
    python -m register_audit.annotate hss.jsonl --scheme vrm --output hss_vrm.jsonl

Labelling the professional side sends professional counselling text to the
endpoint. Only use endpoints that the data's terms permit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "mistralai/Mistral-Medium-3.5-128B"
DEFAULT_BATCH_SIZE = 10

# --------------------------------------------------------------------------
# Prompts (supplementary material, Section S2)

HSS_SYSTEM = (
    "You are a strict speech-act classifier following the Hill Helping "
    "Skills System (Hill 2009)."
)

VRM_SYSTEM = "You are a strict speech-act classifier following Stiles (1992)."


def _numbered(spans: list[str]) -> str:
    return "\n".join(f"{i + 1}. {s!r}" for i, s in enumerate(spans))


def hss_user_prompt(spans: list[str]) -> str:
    n = len(spans)
    return (
        f"You will be given a list of {n} short text spans, each one a span "
        "of a single counsellor turn from a German online mental-health "
        "counselling email. Classify each span into exactly one of the "
        "twelve Hill Helping Skills System categories (Hill 2009). Use only "
        'the two-letter code (or single letter "O"). If a span is empty or '
        'genuinely uncodable, return "X".\n'
        "\n"
        "Categories:\n"
        "- AR (Approval-Reassurance): the helper provides emotional support, "
        "encouragement, reinforcement, or normalisation of the client's "
        "experience.\n"
        "- CQ (Closed Question): the helper asks a yes/no question or a "
        "short factual question with a narrow answer space.\n"
        "- OQ (Open Question): the helper invites elaboration, e.g. "
        "\"what / how / tell me about…\".\n"
        "- RS (Restatement): the helper repeats or rephrases the client's "
        "content (cognitive) without adding new meaning.\n"
        "- RF (Reflection of Feelings): the helper re-presents the client's "
        "affect, naming the emotion the client expressed.\n"
        "- CH (Challenge): the helper points out discrepancies, "
        "contradictions, defences, or irrational beliefs.\n"
        "- IN (Interpretation): the helper attributes new meaning, motive, "
        "or explanation beyond what the client has stated.\n"
        "- SD (Self-Disclosure): the helper shares own experience, feelings, "
        "or reactions.\n"
        "- IM (Immediacy): the helper names the here-and-now relational "
        "dynamic between helper and client.\n"
        "- IF (Information): the helper provides objective facts, "
        "education, resources, or referrals.\n"
        "- DG (Direct Guidance): the helper suggests, advises, or instructs "
        "the client what to do.\n"
        "- O (Other): anything that does not fit one of the above, or "
        "silence / uncodable.\n"
        "\n"
        f'Return a strict JSON object with a single key "labels", whose '
        f"value is an array of {n} codes in the same order as the input "
        "spans. No commentary, no Markdown fences.\n"
        "\n"
        "Spans:\n"
        f"{_numbered(spans)}\n"
    )


def vrm_user_prompt(spans: list[str]) -> str:
    n = len(spans)
    return (
        f"You will be given a list of {n} short text spans, each one a span "
        "of a single counsellor turn from a German online mental-health "
        "counselling email. Classify each span into exactly one of the eight "
        "Verbal Response Mode categories from Stiles (1992). Use only the "
        'single-letter code. If a span is empty or genuinely uncodable, return "X".\n'
        "\n"
        "Categories:\n"
        "- D (Disclosure): the speaker reveals own internal experience "
        "(thoughts, feelings, intentions, plans).\n"
        "- E (Edification): the speaker conveys objective information about "
        "external events or facts.\n"
        "- A (Advisement): the speaker tells the other what to do — suggestion, "
        "instruction, command, recommendation.\n"
        "- C (Confirmation): the speaker agrees with or matches the other's "
        "experience or view.\n"
        "- Q (Question): the speaker requests information from the other.\n"
        "- K (Acknowledgement): the speaker signals listening or understanding "
        "without semantic content.\n"
        "- I (Interpretation): the speaker attributes meaning, motive or "
        "explanation to the other's experience.\n"
        "- R (Reflection): the speaker re-presents or paraphrases the other's "
        "stated experience back.\n"
        "\n"
        f'Return a strict JSON object with a single key "labels", whose value '
        f"is an array of {n} single-letter codes in the same order as the "
        "input spans. No commentary, no Markdown fences.\n"
        "\n"
        "Spans:\n"
        f"{_numbered(spans)}\n"
    )


# --------------------------------------------------------------------------
# Schemes


@dataclass(frozen=True)
class ResponseModeScheme:
    name: str
    field_prefix: str
    codes: frozenset[str]
    code_len: int
    system: str
    user_prompt: Callable[[list[str]], str]
    tokens_per_span: int
    taxonomy: str


HSS = ResponseModeScheme(
    name="hss",
    field_prefix="hill",
    codes=frozenset({"AR", "CQ", "OQ", "RS", "RF", "CH", "IN", "SD", "IM", "IF", "DG", "O", "X"}),
    code_len=2,
    system=HSS_SYSTEM,
    user_prompt=hss_user_prompt,
    tokens_per_span=8,
    taxonomy="hill2009hss",
)

VRM = ResponseModeScheme(
    name="vrm",
    field_prefix="vrm",
    codes=frozenset({"D", "E", "A", "C", "Q", "K", "I", "R", "X"}),
    code_len=1,
    system=VRM_SYSTEM,
    user_prompt=vrm_user_prompt,
    tokens_per_span=6,
    taxonomy="stiles1992vrm",
)

SCHEMES = {"hss": HSS, "vrm": VRM}

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_labels(raw: str, n_expected: int, scheme: ResponseModeScheme) -> list[str] | None:
    """Extract ``n_expected`` codes from the labeller output, or ``None``."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_OBJ_RE.search(text)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if isinstance(obj, list):
        # a bare array is accepted as well
        obj = {"labels": obj}
    if not isinstance(obj, dict):
        return None
    labels = obj.get("labels")
    if not isinstance(labels, list) or len(labels) != n_expected:
        return None
    out: list[str] = []
    for lab in labels:
        if not isinstance(lab, str):
            return None
        code = lab.strip().upper()[: scheme.code_len]
        out.append(code if code in scheme.codes else "X")
    return out


def label_batch(client, scheme: ResponseModeScheme, *, model: str, spans: list[str],
                max_retries: int = 3, extra_body: dict[str, Any] | None = None) -> list[str | None]:
    """Label one batch of spans; ``None`` per span if every attempt fails."""
    n = len(spans)
    if n == 0:
        return []
    messages = [
        {"role": "system", "content": scheme.system},
        {"role": "user", "content": scheme.user_prompt(spans)},
    ]
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=64 + scheme.tokens_per_span * n,
                **({"extra_body": extra_body} if extra_body else {}),
            )
            raw = (resp.choices[0].message.content or "").strip()
            labels = parse_labels(raw, n, scheme)
            if labels is not None:
                return labels
            last_err = ValueError(f"unparsable or wrong length on attempt {attempt}")
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last_err = exc
        wait = min(2 ** attempt, 20)
        print(f"  [retry {attempt}/{max_retries}] {type(last_err).__name__}: "
              f"{str(last_err)[:160]}; sleep {wait}s", file=sys.stderr)
        time.sleep(wait)
    print(f"  ! batch of {n} spans failed; writing None", file=sys.stderr)
    return [None] * n


def label_spans(client, scheme: ResponseModeScheme, *, model: str, spans: list[str],
                batch_size: int, extra_body: dict[str, Any] | None = None) -> list[str | None]:
    out: list[str | None] = []
    for start in range(0, len(spans), batch_size):
        out += label_batch(client, scheme, model=model, spans=spans[start:start + batch_size],
                           extra_body=extra_body)
    return out


def _key(row: dict) -> tuple[str, int]:
    return str(row.get("conversation_id")), int(row.get("target_turn_index") or 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="segmented JSONL (register_audit.segment)")
    ap.add_argument("--scheme", required=True, choices=sorted(SCHEMES))
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--base-url", default=os.environ.get("LABELLER_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("LABELLER_API_KEY"))
    ap.add_argument("--human-only", action="store_true",
                    help="label only the professional side (model side left as None)")
    ap.add_argument("--no-think", action="store_true",
                    help="send chat_template_kwargs.enable_thinking=false (vLLM reasoning models)")
    args = ap.parse_args(argv)

    if not args.base_url:
        raise SystemExit("set --base-url or LABELLER_BASE_URL (OpenAI-compatible endpoint)")
    from openai import OpenAI

    scheme = SCHEMES[args.scheme]
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
    client = OpenAI(api_key=args.api_key or "EMPTY", base_url=args.base_url)

    done: set[tuple[str, int]] = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if f"{scheme.field_prefix}_real_span" in r:
                    done.add(_key(r))
    if done:
        print(f"resume: {len(done)} rows already labelled in {args.output}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    t0 = time.monotonic()
    with args.input.open(encoding="utf-8") as fin, args.output.open("a", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            if _key(row) in done:
                continue
            row[f"{scheme.field_prefix}_real_span"] = label_spans(
                client, scheme, model=args.model, spans=row.get("real_spans") or [],
                batch_size=args.batch_size, extra_body=extra_body)
            row[f"{scheme.field_prefix}_model_span"] = None if args.human_only else label_spans(
                client, scheme, model=args.model, spans=row.get("model_spans") or [],
                batch_size=args.batch_size, extra_body=extra_body)
            row[f"{scheme.field_prefix}_meta"] = {
                "labeller_model": args.model,
                "taxonomy": scheme.taxonomy,
                "batch_size": args.batch_size,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n_written += 1
            if n_written % 10 == 0:
                print(f"  {n_written} rows in {time.monotonic() - t0:.0f}s", file=sys.stderr)
    print(f"wrote {n_written} rows -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
