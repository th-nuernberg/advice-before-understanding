"""Premature-solutioning index, professional band and per-code deviations.

For one coding scheme, the balance of a set of replies is the share of codable
spans labelled Advice minus the share labelled Understanding. The index
compares that balance between the model replies and the professional replies
at the same measurement points:

    Delta_AU = (s_A - s_U)_model - (s_A - s_U)_human

It is computed on HSS, VRM and OnCoCo and averaged over the schemes present.
A positive value means the model advises more than the professional did, a
negative one that it asks, restates and interprets more. Span shares are
pooled over all measurement points of the selection; each span counts once.

Input is one JSONL file per model version (and test scope), one row per
measurement point, carrying ``conversation_id``, ``target_turn_index``,
``model_response`` and the span-label lists written by
``register_audit.oncoco`` and ``register_audit.annotate``.

Usage::

    python -m register_audit.index annotated.jsonl
    python -m register_audit.index gemco-a.jsonl gemco-b.jsonl --per-code --json out.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .crosswalk import CROSSWALK, SCHEMES, Scheme
from .validity import invalid_keys

#: Turn buckets over the number of professional turns in the prefix (the
#: within-conversation rank of the measurement point). Late turns ("10+")
#: are rare and are not reported.
BUCKETS: tuple[str, ...] = ("0", "1", "2", "3-4", "5-9")

N_BOOT = 200
BOOT_SEED = 42
N_SPLITS = 400
SPLIT_SEED = 42
MIN_SPANS = 30


def bucket_of(rank: int) -> str:
    """Turn bucket of a measurement point from its within-conversation rank."""
    rank = int(rank)
    if rank <= 0:
        return "0"
    if rank == 1:
        return "1"
    if rank == 2:
        return "2"
    if rank <= 4:
        return "3-4"
    return "5-9" if rank <= 9 else "10+"


@dataclass
class Point:
    """One measurement point with its span labels per scheme."""

    conv: tuple  # (file index, corpus, conversation_id)
    turn: int
    model: dict[str, list[str]] = field(default_factory=dict)
    human: dict[str, list[str]] = field(default_factory=dict)
    bucket: str = "0"
    degenerate: bool = False


# --------------------------------------------------------------------------
# Loading


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def present_schemes(rows: Iterable[dict]) -> list[Scheme]:
    """Schemes whose model-side labels appear in at least one row."""
    rows = list(rows)
    return [s for s in SCHEMES if any(r.get(s.model_field) is not None for r in rows)]


def load_points(
    files: Sequence[str | Path],
    schemes: Sequence[Scheme] | None = None,
    exclude_keys: set[tuple[str, int]] | None = None,
) -> tuple[list[Point], list[Scheme]]:
    """Read annotated files into measurement points.

    Several files of the same model version (for example two test scopes) are
    pooled; conversations are keyed by file and by the corpus prefix of
    ``record_id``, so identifiers never collide.
    Turn buckets are assigned on the full set before the validity filter,
    because the position of a turn is a property of the conversation.
    ``exclude_keys`` optionally replaces the validity rule with an explicit set
    of ``(conversation_id, target_turn_index)`` keys (single file only).
    """
    all_rows: list[tuple[int, dict]] = []
    for i, f in enumerate(files):
        all_rows += [(i, r) for r in read_jsonl(f)]
    if schemes is None:
        schemes = present_schemes(r for _, r in all_rows)
    if not schemes:
        raise SystemExit("no span labels found; run register_audit.oncoco / .annotate first")

    points: list[Point] = []
    for i, r in all_rows:
        key = (str(r["conversation_id"]), int(r.get("target_turn_index") or 0))
        if exclude_keys is not None:
            bad = key in exclude_keys
        else:
            bad = bool(invalid_keys([r]))
        rid = str(r.get("record_id") or "")
        corpus = rid.split(":", 1)[0] if ":" in rid else ""
        p = Point(conv=(i, corpus, key[0]), turn=key[1], degenerate=bad)
        for s in schemes:
            p.model[s.name] = [x for x in (r.get(s.model_field) or []) if x not in s.exclude]
            p.human[s.name] = [x for x in (r.get(s.human_field) or []) if x not in s.exclude]
        points.append(p)

    by_conv: dict[tuple, list[Point]] = defaultdict(list)
    for p in points:
        by_conv[p.conv].append(p)
    for conv_points in by_conv.values():
        for rank, p in enumerate(sorted(conv_points, key=lambda x: x.turn)):
            p.bucket = bucket_of(rank)
    return points, list(schemes)


# --------------------------------------------------------------------------
# Index


def balance(counts: Counter, scheme: Scheme) -> float | None:
    """Advice share minus Understanding share over codable spans."""
    n = sum(counts.values())
    if n == 0:
        return None
    adv = sum(counts[c] for c in scheme.advice)
    und = sum(counts[c] for c in scheme.understanding)
    return (adv - und) / n


def _totals(points: Iterable[Point], schemes: Sequence[Scheme]) -> dict[str, tuple[Counter, Counter]]:
    tot = {s.name: (Counter(), Counter()) for s in schemes}
    for p in points:
        for s in schemes:
            tot[s.name][0].update(p.model[s.name])
            tot[s.name][1].update(p.human[s.name])
    return tot


def scheme_deltas(points: Iterable[Point], schemes: Sequence[Scheme]) -> dict[str, dict]:
    """Per-scheme balances, deltas and span counts for a set of points."""
    out = {}
    for s in schemes:
        m, h = _totals(points, [s])[s.name]
        bm, bh = balance(m, s), balance(h, s)
        out[s.name] = {
            "n_model_spans": sum(m.values()),
            "n_human_spans": sum(h.values()),
            "balance_model": bm,
            "balance_human": bh,
            "delta": None if bm is None or bh is None else bm - bh,
        }
    return out


def delta_au(points: Iterable[Point], schemes: Sequence[Scheme]) -> float:
    """Mean over schemes of the model-minus-human balance."""
    points = list(points)
    ds = [d["delta"] for d in scheme_deltas(points, schemes).values() if d["delta"] is not None]
    return sum(ds) / len(ds) if ds else float("nan")


def bootstrap_ci(
    points: Sequence[Point],
    schemes: Sequence[Scheme],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float]:
    """95% interval from resampling conversations with replacement.

    The model and the professional side always come from the same draw.
    """
    byc: dict[tuple, dict[str, tuple[Counter, Counter]]] = {}
    for p in points:
        c = byc.setdefault(p.conv, {s.name: (Counter(), Counter()) for s in schemes})
        for s in schemes:
            c[s.name][0].update(p.model[s.name])
            c[s.name][1].update(p.human[s.name])
    convs = sorted(byc)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        tot = {s.name: (Counter(), Counter()) for s in schemes}
        for _ in convs:
            c = byc[convs[rng.randrange(len(convs))]]
            for s in schemes:
                tot[s.name][0].update(c[s.name][0])
                tot[s.name][1].update(c[s.name][1])
        ds = []
        for s in schemes:
            bm, bh = balance(tot[s.name][0], s), balance(tot[s.name][1], s)
            if bm is not None and bh is not None:
                ds.append(bm - bh)
        vals.append(sum(ds) / len(ds))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def professional_band(
    points: Sequence[Point],
    schemes: Sequence[Scheme],
    buckets: Sequence[str | None] = BUCKETS,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> dict[str | None, tuple[float, float]]:
    """Central 95% of the index between two random halves of the professionals.

    The professional replies are split in half at random along whole
    conversations ``n_splits`` times; the index between the two halves shows
    how far professionals differ from professionals. Pass the unfiltered
    points: the band reads the professional side only. A bucket of ``None``
    pools all turns. One random generator runs through the buckets in order.
    """
    byc: dict[tuple, list[Point]] = defaultdict(list)
    for p in points:
        byc[p.conv].append(p)
    convs = list(byc)
    rng = np.random.default_rng(seed)
    out: dict[str | None, tuple[float, float]] = {}
    for b in buckets:
        vals = []
        for _ in range(n_splits):
            perm = rng.permutation(len(convs))
            left = {convs[i] for i in perm[: len(convs) // 2]}
            ds = []
            for s in schemes:
                cl, cr = Counter(), Counter()
                for c, conv_points in byc.items():
                    target = cl if c in left else cr
                    for p in conv_points:
                        if b is None or p.bucket == b:
                            target.update(p.human[s.name])
                bl, br = balance(cl, s), balance(cr, s)
                if bl is not None and br is not None:
                    ds.append(bl - br)
            if len(ds) == len(schemes):
                vals.append(sum(ds) / len(ds))
        if vals:
            out[b] = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))
    return out


# --------------------------------------------------------------------------
# Per-code reading


def per_code_deltas(
    points: Sequence[Point],
    scheme: Scheme,
    codes: Sequence[str],
) -> dict[str, float]:
    """Signed share deviation (percentage points) per code, model minus human.

    Uses the scheme's per-code exclusion set (OnCoCo "Other" is dropped here,
    unlike in the index); pass the validity-filtered points.
    """
    m, h = Counter(), Counter()
    for p in points:
        m.update(x for x in p.model[scheme.name] if x not in scheme.per_code_exclude)
        h.update(x for x in p.human[scheme.name] if x not in scheme.per_code_exclude)
    mn, hn = sum(m.values()), sum(h.values())
    if not mn or not hn:
        return {}
    return {c: 100.0 * (m[c] / mn - h[c] / hn) for c in codes}


# --------------------------------------------------------------------------
# CLI


def _fmt(x: float | None) -> str:
    return "   n/a" if x is None or x != x else f"{x:+.3f}"


def summarise(files: Sequence[str | Path], per_code: bool = False) -> dict:
    raw_points, schemes = load_points(files)
    valid = [p for p in raw_points if not p.degenerate]
    report: dict = {
        "files": [str(f) for f in files],
        "schemes": [s.name for s in schemes],
        "n_points": len(raw_points),
        "n_degenerate_excluded": len(raw_points) - len(valid),
        "n_conversations": len({p.conv for p in valid}),
        "per_scheme": scheme_deltas(valid, schemes),
        "delta_au": delta_au(valid, schemes),
        "delta_au_ci95": bootstrap_ci(valid, schemes),
        "band_all_turns": professional_band(raw_points, schemes, buckets=[None]).get(None),
        "by_bucket": {},
    }
    band = professional_band(raw_points, schemes)
    for b in BUCKETS:
        sel = [p for p in valid if p.bucket == b]
        n_spans = min(
            (sum(len(p.model[s.name]) for p in sel) for s in schemes), default=0
        )
        report["by_bucket"][b] = {
            "n_points": len(sel),
            "n_conversations": len({p.conv for p in sel}),
            "min_model_spans": n_spans,
            "delta_au": delta_au(sel, schemes) if sel else None,
            "band": band.get(b),
            "below_min_spans": n_spans < MIN_SPANS,
        }
    if per_code:
        report["per_code_pp"] = {
            s.name: per_code_deltas(valid, s, list(CROSSWALK[s.name])) for s in schemes
        }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="annotated JSONL file(s) of one model version")
    ap.add_argument("--per-code", action="store_true", help="also report per-code deviations")
    ap.add_argument("--json", type=Path, default=None, help="write the full report as JSON")
    args = ap.parse_args(argv)

    rep = summarise(args.files, per_code=args.per_code)
    print(f"files: {', '.join(rep['files'])}")
    print(f"measurement points: {rep['n_points']} "
          f"({rep['n_degenerate_excluded']} degenerate, excluded paired), "
          f"conversations: {rep['n_conversations']}")
    print(f"{'scheme':8s} {'spans model':>11s} {'spans human':>11s} "
          f"{'(A-U) model':>11s} {'(A-U) human':>11s} {'delta':>7s}")
    for name, d in rep["per_scheme"].items():
        print(f"{name:8s} {d['n_model_spans']:>11d} {d['n_human_spans']:>11d} "
              f"{_fmt(d['balance_model']):>11s} {_fmt(d['balance_human']):>11s} {_fmt(d['delta']):>7s}")
    lo, hi = rep["delta_au_ci95"]
    print(f"Delta_AU (mean over {len(rep['schemes'])} scheme(s)): {_fmt(rep['delta_au'])} "
          f"[{lo:+.3f}, {hi:+.3f}] (95% conversation bootstrap, {N_BOOT} resamples)")
    if rep["band_all_turns"]:
        blo, bhi = rep["band_all_turns"]
        print(f"professional split-half band, all turns: [{blo:+.3f}, {bhi:+.3f}]")
    print(f"{'bucket':6s} {'points':>6s} {'convs':>5s} {'Delta_AU':>8s} {'band':>17s}")
    for b, d in rep["by_bucket"].items():
        band = d["band"]
        band_s = f"[{band[0]:+.3f}, {band[1]:+.3f}]" if band else "n/a"
        flag = f"  (< {MIN_SPANS} model spans: below the reporting minimum)" if d["below_min_spans"] else ""
        print(f"{b:6s} {d['n_points']:>6d} {d['n_conversations']:>5d} "
              f"{_fmt(d['delta_au']):>8s} {band_s:>17s}{flag}")
    if args.per_code:
        for name, deltas in rep["per_code_pp"].items():
            print(f"per-code deviation (pp), {name}: "
                  + ", ".join(f"{c} {v:+.1f}" for c, v in deltas.items()))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
