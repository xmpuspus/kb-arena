"""Acceptance for the portable cutoff fixture and the pre-index isolation invariant."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from importlib.resources import files

from kb_arena.benchmark.dated_replay import evaluate_case, main


def test_bundled_fixture_resolves_each_expected_evidence() -> None:
    raw = files("kb_arena").joinpath("data", "dated-replay-v1.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "d593de7f7e1f059e1e36801bb038d8ebbc1e063bad6523cae272fc1ff03e5e3f"
    )
    cases = json.loads(raw)["cases"]
    assert len(cases) == 24
    observed = set()
    for case in cases:
        receipt = evaluate_case(case)
        for field in ("status", "evidence_id", "value"):
            assert receipt[field] == case["expected"][field], case["id"]
        if receipt["status"] == "answered":
            evidence = next(r for r in case["records"] if r["id"] == receipt["evidence_id"])
            assert receipt["source_id"] == evidence["source_id"]
            assert receipt["turn_id"] == evidence["turn_id"]
        else:
            assert receipt["source_id"] is receipt["turn_id"] is None
        observed.add(receipt["status"])
    assert observed == {"answered", "abstained"}


def _record(i, passage, visible="2026-10-01"):
    return {
        "id": str(i),
        "source_id": f"doc-{i}",
        "turn_id": f"turn-{i}",
        "text": passage,
        "subject": "trade permits",
        "value": passage,
        "effective_from": "2026-10-01",
        "effective_to": None,
        "published_at": visible,
        "ingested_at": visible,
    }


def test_future_rows_cannot_change_past_idf_scores() -> None:
    passages = (
        "beta permit notice",
        "alpha permit notice",
        "alpha boilerplate index",
        "city parking ticket",
        "water meter account",
        "school term calendar",
    )
    records = [_record(i, text) for i, text in enumerate(passages)]
    future = [
        _record(i + 6, f"beta future {word}", visible="2026-10-15")
        for i, word in enumerate(("bulletin", "notice", "addendum", "advisory"))
    ]
    case = {
        "id": "idf-leak",
        "family": "isolation",
        "query": "alpha beta",
        "subject": "trade permits",
        "cutoff": "2026-10-14",
        "target_date": "2026-10-05",
        "records": records,
    }
    before = evaluate_case(case)
    appended = evaluate_case({**case, "records": records + future})
    assert before["eligible_input_sha256"] == appended["eligible_input_sha256"]
    assert before["candidates"] == appended["candidates"]
    scores = {row["id"]: row["score"] for row in before["candidates"]}
    assert scores["0"] > scores["1"] > 0
    # Control: exposing the extra documents really changes the ranking of past hits.
    exposed = evaluate_case({**case, "cutoff": "2026-10-15", "records": records + future})
    scores = {row["id"]: row["score"] for row in exposed["candidates"]}
    assert scores["1"] > scores["0"]


def test_replay_cli_writes_a_complete_json_receipt() -> None:
    result = subprocess.run(
        [sys.executable, "-m", main.__module__], capture_output=True, text=True, check=True
    )
    payload = json.loads(result.stdout)
    assert len(payload["receipts"]) == 24
    assert payload["failed"] == payload["mismatches"] == 0


def test_replay_distinguishes_failed_ranker_from_no_evidence(monkeypatch) -> None:
    import kb_arena.benchmark.dated_replay as replay

    case = {
        "id": "test",
        "family": "isolation",
        "query": "weather",
        "subject": "weather",
        "target_date": "2026-10-01",
        "cutoff": "2026-10-02",
        "records": [],
    }
    assert evaluate_case(case)["status"] == "abstained"

    def broken(*_args):
        raise RuntimeError("ranker crashed")

    monkeypatch.setattr(replay, "_rank", broken)
    failed = evaluate_case({**case, "records": [_record(1, "weather notice")]})
    assert failed["status"] == "failed"
    assert failed["failure_code"] == "retrieval_failed"
    assert failed["evidence_id"] is failed["value"] is None
