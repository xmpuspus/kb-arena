"""Offline checks for the study snapshots."""

import json
import lzma
import random
import runpy
from pathlib import Path

import pytest

REPLAY = Path(__file__).resolve().parents[1] / "studies/2026-12/replay.py"
replay = runpy.run_path(str(REPLAY))


def test_pilot_pairs_include_the_timeout_and_exclude_the_followup_sample(monkeypatch):
    data = replay["load"]()
    rows = data["pilot"]
    sample = random.Random(20261222).sample(range(200), 200)
    assert {r["id"] for r in rows} == {f"wixqa-expert-{n:03d}" for n in sample[:100]}
    (timeout,) = [r for r in rows if r["timeout"]]
    assert replay["recall"](timeout, "index") == 0
    comparisons = {}
    monkeypatch.setitem(
        replay["report"].__globals__,
        "comparison",
        lambda label, left, right: comparisons.update({label: (left, right)}),
    )
    replay["report"](data)
    for arm, scores in zip(("files", "index"), comparisons["Completed pairs"], strict=True):
        assert len(scores) == 99
        assert scores == [replay["recall"](row, arm) for row in rows if not row["timeout"]]
    assert len(comparisons["Timeout as miss"][1]) == 100
    for split, count in (("synthetic", 400), ("expert", 200)):
        for scores in data["exam"][split].values():
            assert len(scores) == count
            assert all(0 <= score <= 1 for score in scores)


def test_replay_uses_distinct_hits_in_the_first_five_and_paired_differences():
    row = {"needed": ["a", "b"], "files": ["a", "a", "x", "y", "z", "b"]}
    assert replay["recall"](row, "files") == 0.5
    assert replay["gap"]([1, 0.5], [0.5, 0], draws=100) == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError):
        replay["gap"]([1], [1, 0])


def test_changed_snapshot_is_rejected(tmp_path):
    changed = tmp_path / "rankings.json.xz"
    data = replay["load"]()
    data["one_search"][0]["dense"] = ["different-document"]
    changed.write_bytes(lzma.compress(json.dumps(data).encode()))
    with pytest.raises(ValueError, match="differ"):
        replay["load"](changed)
