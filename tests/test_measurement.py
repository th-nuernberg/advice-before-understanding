"""Unit tests on label-only toy data (no counselling text)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from register_audit import annotate, crosswalk, data, index, validity

FIXTURE = Path(__file__).parent / "fixtures" / "toy_annotated.jsonl"


def test_crosswalk_poles_are_disjoint_and_complete():
    assert crosswalk.SCHEME_BY_NAME["hss"].advice == {"DG"}
    assert crosswalk.SCHEME_BY_NAME["hss"].understanding == {"OQ", "CQ", "RS", "RF", "IN"}
    assert crosswalk.SCHEME_BY_NAME["vrm"].advice == {"A"}
    assert crosswalk.SCHEME_BY_NAME["vrm"].understanding == {"Q", "R", "I"}
    assert crosswalk.SCHEME_BY_NAME["oncoco"].understanding == {"Analysis & Clarification"}
    for s in crosswalk.SCHEMES:
        assert not s.advice & s.understanding
    assert set(crosswalk.CROSSWALK["hss"]) == set(crosswalk.HSS_CODES) - {"O"}
    assert set(crosswalk.CROSSWALK["vrm"]) == set(crosswalk.VRM_CODES)
    assert set(crosswalk.CROSSWALK["oncoco"]) == set(crosswalk.ONCOCO_CODES)


def test_balance_and_index_by_hand():
    hss = crosswalk.SCHEME_BY_NAME["hss"]
    # 2 advice, 1 understanding, 1 outside -> (2 - 1) / 4
    assert index.balance(Counter(["DG", "DG", "OQ", "AR"]), hss) == pytest.approx(0.25)
    p = index.Point(conv=(0, "c"), turn=1,
                    model={"hss": ["DG", "DG", "OQ", "AR"]}, human={"hss": ["OQ", "RS"]})
    # model 0.25, human -1.0
    assert index.delta_au([p], [hss]) == pytest.approx(1.25)


def test_oncoco_other_counts_in_index_but_not_per_code():
    onc = crosswalk.SCHEME_BY_NAME["oncoco"]
    assert "Other" not in onc.exclude
    assert "Other" in onc.per_code_exclude
    hss = crosswalk.SCHEME_BY_NAME["hss"]
    assert {"X", "O"} <= hss.exclude


def test_validity_rule():
    assert not validity.degenerate("short text")
    assert validity.degenerate("lorem ipsum dolor sit amet " * 60)
    varied = " ".join(f"token{i}" for i in range(400))
    assert len(varied) > 800 and not validity.degenerate(varied)


def test_index_on_toy_fixture():
    rep = index.summarise([FIXTURE], per_code=True)
    assert rep["schemes"] == ["hss", "vrm", "oncoco"]
    assert rep["n_degenerate_excluded"] == 1
    assert rep["delta_au"] > 0  # the toy model advises more than the toy professional
    lo, hi = rep["delta_au_ci95"]
    assert lo <= rep["delta_au"] <= hi
    blo, bhi = rep["band_all_turns"]
    assert blo < 0 < bhi
    # deterministic seeds: a second run gives identical numbers
    assert index.summarise([FIXTURE])["delta_au_ci95"] == rep["delta_au_ci95"]


def test_turn_buckets():
    assert [index.bucket_of(r) for r in (0, 1, 2, 3, 4, 5, 9, 10)] == \
        ["0", "1", "2", "3-4", "3-4", "5-9", "5-9", "10+"]


def test_split_for_is_stable_and_shared_by_translations():
    assert data.split_for("gemco-a", "6") == "test"
    assert data.split_for("gemco-a-en", "6") == data.split_for("gemco-a", "6")
    assert data.split_for("gemco-a-clean", "6") == data.split_for("gemco-a", "6")
    assert data.record_split({"corpus": "hope-de", "conversation_id": "x", "split": "validation"}) == "dev"


def test_build_tasks_prefix_is_frozen():
    rec = {"record_id": "t:1", "conversation_id": "1", "corpus": "t", "language": "de", "messages": [
        {"turn_index": 0, "speaker_side": "client", "text": "c0"},
        {"turn_index": 1, "speaker_side": "support", "text": "s1"},
        {"turn_index": 2, "speaker_side": "client", "text": "c2"},
        {"turn_index": 3, "speaker_side": "support", "text": "s3"},
    ]}
    tasks = data.build_tasks(rec)
    assert [t.target_turn_index for t in tasks] == [1, 3]
    assert tasks[1].prefix_chat == [
        {"role": "user", "content": "c0"}, {"role": "assistant", "content": "s1"},
        {"role": "user", "content": "c2"}]
    assert tasks[1].real_response == "s3"


def test_label_parsing():
    assert annotate.parse_labels('{"labels": ["dg", "OQ", "zz"]}', 3, annotate.HSS) == ["DG", "OQ", "X"]
    assert annotate.parse_labels('["A", "q"]', 2, annotate.VRM) == ["A", "Q"]
    assert annotate.parse_labels('{"labels": ["A"]}', 2, annotate.VRM) is None


def test_fixture_has_no_text():
    for line in FIXTURE.read_text().splitlines():
        row = json.loads(line)
        assert "real_response" not in row
