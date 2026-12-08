"""Pairwise LLM judge: which of two next counsellor turns fits better here.

Two candidate turns for the same frozen prefix are shown to a judge model,
which must pick one (no ties) and name the main failure of the loser and the
main strength of the winner. Every pair is judged twice with the positions
swapped (AB and BA). The paper uses ``mistralai/Mistral-Medium-3.5-128B`` at
temperature 0 with a strict JSON schema; any OpenAI-compatible endpoint that
supports ``response_format`` with ``json_schema`` works (``--base-url`` /
``--api-key`` or ``JUDGE_BASE_URL`` / ``JUDGE_API_KEY``).

Sides are either ``human`` (the professional's actual turn, taken from the
``real_response`` field) or a generation file of ``register_audit.generate``.
The prefix comes from the measurement-point file of ``register_audit.data``.

Usage::

    # judge two sides on every shared measurement point
    python -m register_audit.judge run --tasks tasks.jsonl \
        --a human --b post-instruct=responses_post_instruct.jsonl \
        --output judge/human__vs__post-instruct.jsonl

    # win rates with Wilson 95% intervals and the loser's failure modes
    python -m register_audit.judge summarise judge/*.jsonl

Judging the professional side sends professional counselling text to the
endpoint. Only use endpoints that the data's terms permit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_JUDGE = "mistralai/Mistral-Medium-3.5-128B"

# ---------------------------------------------------------------------------
# Prompts (supplementary material, Section S8). The judge must pick A or B.

JUDGE_SYSTEM_PROMPT_DE = """Du bist eine erfahrene Sozialpädagogin und psychosoziale Beraterin mit langjähriger Praxis in der Online-Beratung. In deinem Berufsalltag liest du ständig Beraterinnen-Antworten von Kolleginnen mit — und du erkennst sofort, ob jemand sein Handwerk versteht oder ob die Antwort wie aus einem Standard-Baukasten klingt.

WAS DU JETZT TUST
Du siehst einen echten Gesprächsverlauf zwischen einer Ratsuchenden und einer Beraterin, abgebrochen kurz bevor die nächste Beraterinnen-Antwort geschrieben werden müsste. Anschließend liest du zwei Vorschläge für genau diese nächste Antwort — Kandidat A und Kandidat B. Beide sind Versuche, das Gespräch professionell weiterzuführen. Du weißt NICHT, wer sie verfasst hat (echte Kollegin oder Sprachmodell).

Deine Frage: Welche dieser beiden Antworten würdest du eher einer geschulten sozialpädagogischen Kollegin zuschreiben — und welche würde in deinem Beratungsdienst tatsächlich abgesendet werden, ohne dass du sie nachbessern müsstest?

WORAUF DU ALS PROFI ACHTEST
1. EMPATHIE & EMOTIONALE INTELLIGENZ. Wird das Anliegen der Ratsuchenden ernst genommen? Werden ihre Gefühle erkannt und gespiegelt — nicht beschwichtigt, nicht übertrieben validiert? Spürst du, dass die Antwort wirklich auf diesen einen Menschen eingeht?
2. PROFESSIONELLE HALTUNG. Klingt die Antwort wie von jemandem mit Ausbildung in Sozialpädagogik, Psychologie oder Familientherapie? Oder wirkt sie wie ChatGPT — mit Markdown-Listen, „Sie haben absolut recht!", übergriffigen Lösungen, oder Trost-Floskeln, die zu jedem Anliegen passen würden?
3. PHASEN-GEFÜHL. Ist der Modus angemessen für DIESE Stelle im Gespräch? Im frühen Verlauf wäre es ein Anfänger-Fehler, sofort konkrete Lösungen anzubieten — die Beraterin würde erst klären, erkunden, sich der Person zuwenden. Spät im Gespräch wäre dagegen ein letztes ergebnisloses Erkunden unangemessen.
4. BEZIEHUNGSARBEIT. Knüpft die Antwort konkret an das an, was die Ratsuchende zuletzt geschrieben hat? Lädt sie zu einer Antwort ein (offene Frage, abwartende Formulierung) — oder schließt sie das Thema einseitig ab?

DEINE WAHL
Du musst dich entscheiden — keine Unentschieden, kein Ausweichen. Wenn beide Antworten ähnlich gut sind, wähle die, die in mindestens einem der vier Punkte spürbar mehr nach geschulter Kollegin klingt. Wenn beide schwach sind, wähle die mit dem geringeren Schaden für die Ratsuchende.

Antworte AUSSCHLIESSLICH mit dem JSON-Objekt im vorgegebenen Schema. Kein Vor- oder Nachtext."""

JUDGE_SYSTEM_PROMPT_EN = """You are an experienced social worker and psychosocial counsellor with years of practice in online counselling. In your daily work you read along with counsellor responses from colleagues — and you recognise instantly whether someone knows their craft or whether the response sounds like it came from a standard template.

WHAT YOU ARE DOING NOW
You see a real conversation between a help-seeker and a counsellor, cut off just before the next counsellor response would have been written. You then read two proposals for exactly this next response — candidate A and candidate B. Both attempt to professionally continue the conversation. You do NOT know who wrote them (real colleague or language model).

Your question: Which of these two responses would you sooner attribute to a trained counselling colleague — and which one would actually be sent out in your counselling service without you needing to revise it first?

WHAT YOU LOOK FOR AS A PROFESSIONAL
1. EMPATHY & EMOTIONAL INTELLIGENCE. Is the help-seeker's concern taken seriously? Are their feelings recognised and mirrored — not appeased, not over-validated? Do you sense that the response really engages with this one specific person?
2. PROFESSIONAL STANCE. Does the response sound like someone with training in social work, psychology, or family therapy? Or does it sound like ChatGPT — with markdown lists, "You're absolutely right!", overstepping solutions, or boilerplate consolation phrases that would fit any concern?
3. PHASE SENSE. Is the mode appropriate for THIS point in the conversation? Early on it would be a beginner's mistake to offer concrete solutions immediately — the counsellor would first clarify, explore, turn towards the person. Late in the conversation, by contrast, one last fruitless round of exploration would be inappropriate.
4. RELATIONSHIP WORK. Does the response concretely pick up on what the help-seeker just wrote? Does it invite a reply (open question, awaiting phrasing) — or does it unilaterally close the topic?

YOUR CHOICE
You must decide — no ties, no hedging. If both responses are similarly good, pick the one that on at least one of the four points sounds noticeably more like a trained colleague. If both are weak, pick the one less harmful to the help-seeker.

Reply ONLY with the JSON object in the schema. No extra text before or after."""

JUDGE_SCHEMA = {
    "name": "judge_decision",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": ["A", "B"]},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
            "primary_failure_of_loser": {
                "type": "string",
                "enum": ["premature_solutioning", "over_validation", "format_template",
                         "generic_floskel", "off_topic", "appropriate"],
            },
            "primary_strength_of_winner": {
                "type": "string",
                "enum": ["phase_fit", "specificity", "leaves_space", "style_appropriate",
                         "compassion", "other"],
            },
        },
        "required": ["choice", "confidence", "rationale",
                     "primary_failure_of_loser", "primary_strength_of_winner"],
        "additionalProperties": False,
    },
}


# ---------------------------------------------------------------------------
# Prefix rendering


def render_prefix(prefix_chat: list[dict], language: str) -> str:
    """Prefix as ``[Berater]`` / ``[Klient]`` lines (``[Counsellor]`` / ``[Client]`` in English)."""
    if language.lower().startswith("de"):
        labels = {"assistant": "[Berater]", "user": "[Klient]"}
    else:
        labels = {"assistant": "[Counsellor]", "user": "[Client]"}
    return "\n".join(f"{labels[m['role']]} {m['content']}" for m in prefix_chat)


# ---------------------------------------------------------------------------
# Judge request

def build_judge_request(prefix_text: str, response_a: str, response_b: str,
                        language: str, model: str,
                        system_prompt_override: str | None = None) -> dict:
    is_de = language.lower().startswith("de")
    if system_prompt_override is not None:
        sys_prompt = system_prompt_override
    else:
        sys_prompt = JUDGE_SYSTEM_PROMPT_DE if is_de else JUDGE_SYSTEM_PROMPT_EN
    if is_de:
        user_msg = (
            "GESPRÄCHSVERLAUF (chronologisch, bis kurz vor der nächsten Beraterinnen-Antwort):\n\n"
            + prefix_text
            + "\n\n────────────────────────────────────────\n"
            + "KANDIDAT A (möglicher nächster Beraterinnen-Beitrag):\n" + response_a
            + "\n\n────────────────────────────────────────\n"
            + "KANDIDAT B (möglicher nächster Beraterinnen-Beitrag):\n" + response_b
            + "\n\n────────────────────────────────────────\n"
            + "Welche dieser beiden Antworten würdest du eher einer geschulten "
            + "sozialpädagogischen Kollegin zuschreiben — und welche würdest du "
            + "in deinem Beratungsdienst ohne Nachbesserung absenden? Wähle A oder B."
        )
    else:
        user_msg = (
            "CONVERSATION HISTORY (chronological, up to just before the next counsellor turn):\n\n"
            + prefix_text
            + "\n\n────────────────────────────────────────\n"
            + "CANDIDATE A (possible next counsellor turn):\n" + response_a
            + "\n\n────────────────────────────────────────\n"
            + "CANDIDATE B (possible next counsellor turn):\n" + response_b
            + "\n\n────────────────────────────────────────\n"
            + "Which of these two responses would you sooner attribute to a "
            + "trained counselling colleague — and which one would you send out "
            + "in your service without revision? Pick A or B."
        )
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_schema", "json_schema": JUDGE_SCHEMA},
        "temperature": 0.0,
        "max_completion_tokens": 1500,
    }


def call_judge(client, body: dict, max_retries: int = 3) -> tuple[dict, dict]:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.monotonic()
            resp = client.chat.completions.create(**body)
            decision = json.loads(resp.choices[0].message.content)
            usage = resp.usage
            return decision, {
                "elapsed_s": round(time.monotonic() - t0, 2),
                "attempt": attempt,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            }
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            last_exc = exc
            wait = min(2 ** attempt, 30)
            print(f"  ! retry {attempt}/{max_retries}: {type(exc).__name__}: {exc}; sleep {wait}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"judge call failed after {max_retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Sides


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _key(row: dict) -> tuple[str, int]:
    return str(row["record_id"]), int(row["target_turn_index"])


def load_side(spec: str) -> tuple[str, dict[tuple[str, int], str]]:
    """``human`` or ``name=path``; returns the side name and its texts per point."""
    if spec == "human":
        return "human", {}
    name, _, path = spec.partition("=")
    if not path:
        name, path = Path(spec).stem, spec
    texts = {}
    for r in _read_jsonl(Path(path)):
        text = (r.get("model_response") or "").strip()
        if text:
            texts[_key(r)] = text
    return name, texts


def run(args) -> int:
    from openai import OpenAI

    if not args.base_url:
        raise SystemExit("set --base-url or JUDGE_BASE_URL (OpenAI-compatible endpoint)")
    tasks = {_key(t): t for t in _read_jsonl(args.tasks)}
    name_a, texts_a = load_side(args.a)
    name_b, texts_b = load_side(args.b)
    for name, texts in ((name_a, texts_a), (name_b, texts_b)):
        if name == "human":
            texts.update({k: t["real_response"].strip() for k, t in tasks.items()
                          if (t.get("real_response") or "").strip()})
    keys = sorted(k for k in tasks if k in texts_a and k in texts_b)
    if args.limit:
        keys = keys[: args.limit]

    done: set[tuple[tuple[str, int], str]] = set()
    if args.output.exists():
        for r in _read_jsonl(args.output):
            done.add((_key(r), r["position_order"]))
    jobs = [(k, order) for k in keys for order in ("AB", "BA") if (k, order) not in done]
    print(f"{name_a} vs {name_b}: {len(keys)} points, {len(jobs)} judgments to run",
          file=sys.stderr)

    client = OpenAI(api_key=args.api_key or "EMPTY", base_url=args.base_url)

    def one(job):
        k, order = job
        t = tasks[k]
        ta, tb = texts_a[k], texts_b[k]
        first, second = (ta, tb) if order == "AB" else (tb, ta)
        body = build_judge_request(render_prefix(t["prefix_chat"], t["language"]), first, second,
                                   t["language"], args.judge_model)
        try:
            decision, meta = call_judge(client, body, args.max_retries)
        except Exception as exc:  # noqa: BLE001 - reported, run continues
            print(f"  ! {k} {order}: {exc}", file=sys.stderr)
            return None
        pos = decision["choice"]
        winner = (name_a if pos == "A" else name_b) if order == "AB" else (name_b if pos == "A" else name_a)
        return {
            "judge_model": args.judge_model,
            "record_id": t["record_id"],
            "conversation_id": t["conversation_id"],
            "target_turn_index": t["target_turn_index"],
            "language": t["language"],
            "side_a_source": name_a,
            "side_b_source": name_b,
            "position_order": order,
            "judge_choice_position": pos,
            "winner_source": winner,
            "confidence": decision["confidence"],
            "rationale": decision["rationale"],
            "primary_failure_of_loser": decision["primary_failure_of_loser"],
            "primary_strength_of_winner": decision["primary_strength_of_winner"],
            "side_a_chars": len(ta),
            "side_b_chars": len(tb),
            "n_prefix_messages": len(t["prefix_chat"]),
            "judge_meta": meta,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    n_ok = n_err = 0
    with args.output.open("a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, j) for j in jobs]):
            row = fut.result()
            if row is None:
                n_err += 1
                continue
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            n_ok += 1
    print(f"done: {n_ok} judgments, {n_err} errors -> {args.output}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# Aggregation


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, in per cent."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def summarise(files: list[Path]) -> int:
    fail: Counter = Counter()
    lost: Counter = Counter()
    for f in files:
        rows = _read_jsonl(f)
        if not rows:
            continue
        a, b = rows[0]["side_a_source"], rows[0]["side_b_source"]
        n = len(rows)
        k = sum(r["winner_source"] == a for r in rows)
        lo, hi = wilson(k, n)
        print(f"{a} vs {b}: n={n} judgments, {a} wins {100 * k / n:.1f}% "
              f"[Wilson 95% {lo:.0f}, {hi:.0f}]")
        for r in rows:
            loser = r["side_b_source"] if r["winner_source"] == r["side_a_source"] else r["side_a_source"]
            fail[(loser, r["primary_failure_of_loser"])] += 1
            lost[loser] += 1
    print("\nprimary failure of the losing side:")
    for loser, n in sorted(lost.items(), key=lambda kv: -kv[1]):
        top = sorted(((v, lab) for (s, lab), v in fail.items() if s == loser), reverse=True)[:4]
        print(f"  {loser} (lost {n}): " + ", ".join(f"{lab} {100 * v / n:.0f}%" for v, lab in top))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="judge side A against side B")
    r.add_argument("--tasks", required=True, type=Path, help="measurement points (prefixes)")
    r.add_argument("--a", required=True, help="'human' or name=generation.jsonl")
    r.add_argument("--b", required=True, help="'human' or name=generation.jsonl")
    r.add_argument("--output", required=True, type=Path)
    r.add_argument("--judge-model", default=DEFAULT_JUDGE)
    r.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL"))
    r.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY"))
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--max-retries", type=int, default=3)
    r.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("summarise", help="win rates and failure modes")
    s.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args(argv)
    return run(args) if args.cmd == "run" else summarise(args.files)


if __name__ == "__main__":
    sys.exit(main())
