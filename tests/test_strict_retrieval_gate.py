"""The action refuses non-comparable inputs before comparing score values."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ACTION = (
    Path(__file__).resolve().parents[1]
    / ".github/actions/retrieval-regression-gate/compare_metric.py"
)
IDS = ["first", "second", "third"]
IDS_HASH = hashlib.sha256(json.dumps(IDS).encode()).hexdigest()
IDENTITY = {
    "question_split": "all",
    "question_count": 3,
    "top_k": 5,
    "question_set_fingerprint": "a" * 12,
    "question_ids_fingerprint": IDS_HASH,
    "scored_question_ids_fingerprint": IDS_HASH,
    "qrels_fingerprint": "b" * 12,
    "corpus_input_fingerprint": "c" * 64,
    "chunk": {"tokens": 500, "overlap_tokens": 50},
}


def _command(tmp_path, baseline_inputs, manifest, *, strict=True, result=None, first_row=None):
    base = tmp_path / "baseline.json"
    results = tmp_path / "run_recent"
    results.mkdir(exist_ok=True)
    baseline = {"corpus": "demo", "top_k": 5, "metric": "recall", "strategies": {"bm25": 0.6}}
    if baseline_inputs is not None:
        baseline["input_identity"] = baseline_inputs
    base.write_text(json.dumps(baseline))
    run = {
        "manifests": {"demo": manifest},
        "questions": [
            {
                "corpus": "demo",
                "strategy": "bm25",
                "question_id": qid,
                "match_level": "section",
                "recall_at_k": 0.61,
            }
            for qid in IDS
        ],
        "corpora": {
            "demo": {
                "bm25": (
                    {"recall": 0.61, "questions": 3, "execution_errors": 0}
                    if result is None
                    else result
                )
            }
        },
    }
    if first_row is not None:
        run["questions"][0] = {
            "corpus": "demo",
            "strategy": "bm25",
            "question_id": IDS[0],
            **first_row,
        }
    (results / "retriever_lab.json").write_text(json.dumps(run))
    env = {
        **os.environ,
        "METRIC": "recall",
        "THRESHOLD": "0.01",
        "CORPUS": "demo",
        "TOP_K": "5",
        "STRATEGIES": "bm25",
        "BASELINE_PATH": str(base),
        "KB_ARENA_RESULTS_PATH": str(tmp_path),
        "REQUIRE_INPUT_IDENTITY": str(strict).lower(),
    }
    return subprocess.run([sys.executable, str(ACTION)], env=env, capture_output=True, text=True)


def test_strict_checks_every_identity_field(tmp_path) -> None:
    assert _command(tmp_path, IDENTITY, IDENTITY).returncode == 0
    for field in IDENTITY:
        result = _command(tmp_path, IDENTITY, {**IDENTITY, field: None})
        assert result.returncode != 0, field
        assert field in result.stderr
    mismatch = _command(tmp_path, IDENTITY, {**IDENTITY, "question_set_fingerprint": "d" * 12})
    assert mismatch.returncode != 0
    assert "question_set_fingerprint" in mismatch.stderr


def test_legacy_is_explicit_and_never_overrides_identity(tmp_path) -> None:
    assert _command(tmp_path, None, {}, strict=True).returncode != 0
    legacy = _command(tmp_path, None, {}, strict=False)
    assert legacy.returncode == 0
    assert "legacy" in legacy.stderr.lower()
    mismatch = _command(tmp_path, IDENTITY, {}, strict=False)
    assert mismatch.returncode != 0


def test_execution_failure_or_partial_run_cannot_pass(tmp_path) -> None:
    for row in (
        {"recall": 0.8, "questions": 2, "execution_errors": 0},
        {"recall": 0.8, "questions": 3, "execution_errors": 1},
        {"recall": True, "questions": 3, "execution_errors": 0},
    ):
        assert _command(tmp_path, IDENTITY, IDENTITY, result=row).returncode != 0


@pytest.mark.parametrize(
    "row",
    [
        {"recall_at_k": 0.61},
        {"match_level": "section", "recall_at_k": None},
        {"match_level": "section", "recall_at_k": float("nan")},
    ],
)
def test_strict_requires_valid_scored_rows(tmp_path, row) -> None:
    result = _command(tmp_path, IDENTITY, IDENTITY, first_row=row)
    assert result.returncode == 1
    assert "scored question IDs" in result.stderr
