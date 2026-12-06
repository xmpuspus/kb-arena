"""Replay a dated evidence fixture through a fresh lexical index, offline."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from importlib.resources import files


def _day(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError(f"Expected YYYY-MM-DD, not {value!r}")
    return day


def _rank(rows: list[dict], query: str) -> list[dict]:
    if not rows:
        return []
    from rank_bm25 import BM25Okapi

    index = BM25Okapi([row["text"].lower().split() for row in rows])
    scores = [float(score) for score in index.get_scores(query.lower().split())]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Ranker returned a non-finite score")
    ranked = sorted(zip(rows, scores, strict=True), key=lambda hit: (-hit[1], hit[0]["id"]))
    return [
        {"id": row["id"], "score": score, "rank": n} for n, (row, score) in enumerate(ranked, 1)
    ]


def evaluate_case(case: dict) -> dict:
    """Keep observation (cutoff) and applicability (target date) independent."""
    cutoff, target = _day(case["cutoff"]), _day(case["target_date"])
    records = case["records"]
    if len({row["id"] for row in records}) != len(records):
        raise ValueError(f"Duplicate record IDs in case {case['id']!r}")
    eligible = sorted(
        (
            row
            for row in records
            if row["published_at"] is not None
            and row["ingested_at"] is not None
            and max(_day(row["published_at"]), _day(row["ingested_at"])) <= cutoff
        ),
        key=lambda row: row["id"],
    )
    canonical = json.dumps(eligible, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    receipt = {
        "schema_version": 1,
        "case_id": case["id"],
        "family": case["family"],
        "target_date": case["target_date"],
        "cutoff": case["cutoff"],
        "eligible_input_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "status": "abstained",
        "evidence_id": None,
        "source_id": None,
        "turn_id": None,
        "value": None,
        "candidates": [],
    }
    by_id = {row["id"]: row for row in eligible}
    try:
        # Never index unseen documents. Filtering hits afterwards still leaks future IDF.
        receipt["candidates"] = _rank(eligible, case["query"])
    except (ImportError, OSError, RuntimeError, ValueError):
        return {**receipt, "status": "failed", "failure_code": "retrieval_failed"}

    applicable = [
        row
        for hit in receipt["candidates"]
        if (row := by_id[hit["id"]])["subject"] == case["subject"]
        and _day(row["effective_from"]) <= target
        and (row["effective_to"] is None or target < _day(row["effective_to"]))
    ]
    if not applicable:
        return {**receipt, "abstention_reason": "no_applicable_evidence"}
    latest = max(row["published_at"] for row in applicable)
    winners = [row for row in applicable if row["published_at"] == latest]
    if len(winners) != 1:
        return {**receipt, "abstention_reason": "ambiguous_evidence"}
    winner = winners[0]
    return {
        **receipt,
        "status": "answered",
        "evidence_id": winner["id"],
        "source_id": winner["source_id"],
        "turn_id": winner["turn_id"],
        "value": winner["value"],
    }


def main() -> int:
    raw = files("kb_arena").joinpath("data", "dated-replay-v1.json").read_bytes()
    fixture = json.loads(raw)
    if fixture["schema_version"] != 1:
        raise ValueError("Unsupported replay fixture version")
    receipts = [evaluate_case(case) for case in fixture["cases"]]
    failed = sum(row["status"] == "failed" for row in receipts)
    mismatches = sum(
        row["status"] != "failed"
        and any(
            row[field] != case["expected"][field] for field in ("status", "evidence_id", "value")
        )
        for row, case in zip(receipts, fixture["cases"], strict=True)
    )
    print(
        json.dumps(
            {
                "schema_version": 1,
                "fixture_sha256": hashlib.sha256(raw).hexdigest(),
                "engine": "bm25-as-of",
                "receipts": receipts,
                "failed": failed,
                "mismatches": mismatches,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return int(bool(failed or mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
