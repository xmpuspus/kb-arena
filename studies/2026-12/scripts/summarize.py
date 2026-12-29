"""Turn the raw rows of Study 1 into the numbers that the write-up quotes.

python summarize.py            # writes results/summary.json and prints it
"""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import fmean

from common import (
    CORPORA,
    REPEATS,
    RESULTS,
    check_run,
    exclusive_run,
    paired_gap,
    read_rows,
    recall_at_5,
    study_id,
    study_sample,
    unique_rows,
)
from grade import answers, grade_sample, grading_id, validate_grades
from run_agents import validate_checkpoint

ARMS = {
    "files": "Claude Code, files only",
    "index": "Claude Code plus an index",
    "bm25": "Keyword search",
    "dense": "Meaning-based search",
    "hybrid": "Both combined",
}


def by_question(rows: list[dict], field: str) -> dict[str, float]:
    values = defaultdict(list)
    for r in rows:
        values[r["id"]].append(float(r[field]))
    return {i: fmean(v) for i, v in values.items()}


def summarize(corpus: str) -> dict:
    sample = {q["id"]: q for q in study_sample(corpus)}
    ids = list(sample)

    def scored(rows: list[dict]) -> list[dict]:
        """Score from the saved lists, so no number depends on an older version of the scorer."""
        return [{**r, "recall5": recall_at_5(sample[r["id"]]["needed"], r["found"])} for r in rows]

    arms = ("files", "index", "files-titles") if corpus == "techqa" else ("files", "index")
    agents = {}
    for arm in arms:
        repeats = (1,) if arm == "files-titles" else REPEATS
        rows = read_rows(RESULTS / f"agent-{corpus}-{arm}.jsonl")
        indexed = validate_checkpoint(rows, set(ids), arm)
        expected = {(qid, repeat) for qid in ids for repeat in repeats}
        if set(indexed) != expected:
            raise ValueError(
                f"Incomplete comparison for {corpus} {arm}: {len(indexed)}/{len(expected)} rows"
            )
        agents[arm] = scored(rows)
    identity = study_id(corpus)
    check_run([row for rows in agents.values() for row in rows], identity)
    one = {
        key[0]: row
        for key, row in unique_rows(read_rows(RESULTS / f"one-search-{corpus}.jsonl"), "id").items()
    }
    if set(ids) - one.keys() or any(r.get("study_id") != identity for r in one.values()):
        raise ValueError(f"Incomplete one-search checkpoint for {corpus}")
    found = {a: by_question(rows, "recall5") for a, rows in agents.items()}
    for arm in ("bm25", "dense", "hybrid"):
        found[arm] = {i: recall_at_5(sample[i]["needed"], one[i]["found"][arm]) for i in ids}

    # Build scores need independently verified corpus and build provenance.

    first_rows = read_rows(RESULTS / f"grades-{corpus}-codex.jsonl")
    second_rows = read_rows(RESULTS / f"grades-{corpus}-claude.jsonl")
    if first_rows or second_rows:
        answer_rows = answers(corpus)
        for grader, rows in (("codex", first_rows), ("claude", second_rows)):
            selected = grade_sample(answer_rows, grader)
            expected = {r["key"] for r in selected}
            judged = {r["key"] for r in selected if r["text"].strip()}
            grading = grading_id(sample, selected, grader)
            if validate_grades(rows, expected, grading, judged_keys=judged) != expected:
                raise ValueError(f"Incomplete grades for {corpus} {grader}")
    if corpus == "wixqa":
        return {
            "by_split": {
                label: summarize_scores(
                    [qid for qid in ids if qid.startswith(prefix)],
                    found,
                    agents,
                    first_rows,
                    second_rows,
                )
                for label, prefix in (
                    ("ExpertWritten", "wixqa-expert-"),
                    ("Simulated", "wixqa-chat-"),
                )
            }
        }
    return summarize_scores(ids, found, agents, first_rows, second_rows)


def summarize_scores(ids, found, agents, first_rows, second_rows) -> dict:
    selected_ids = set(ids)
    agents = {arm: [r for r in rows if r["id"] in selected_ids] for arm, rows in agents.items()}
    first = {
        r["key"]: r["grade"] for r in first_rows if r["key"].rsplit("|", 1)[-1] in selected_ids
    }
    second = {
        r["key"]: r["grade"] for r in second_rows if r["key"].rsplit("|", 1)[-1] in selected_ids
    }
    grades = defaultdict(list)
    for key, grade in first.items():
        arm, _, question = key.split("|")
        grades[arm].append((question, grade))
    correct = {
        arm: by_question([{"id": q, "ok": g == "correct"} for q, g in marks], "ok")
        for arm, marks in grades.items()
    }

    def gaps(scores: dict[str, dict], base: str) -> dict:
        return {
            other: paired_gap([scores[base][i] for i in ids], [scores[other][i] for i in ids])
            for other in scores
            if other != base
        }

    automatic = {r["key"] for r in [*first_rows, *second_rows] if r.get("automatic")}
    both = [k for k in second if k in first and k not in automatic]

    return {
        "questions": len(ids),
        "found_at_5": {a: round(fmean(v[i] for i in ids), 4) for a, v in found.items()},
        "found_files_only_minus": gaps(found, "files"),
        "correct": {a: round(fmean(v[i] for i in ids), 4) for a, v in correct.items()},
        "correct_files_only_minus": gaps(correct, "files") if "files" in correct else {},
        "grade_counts": {
            a: {g: sum(m == g for _, m in marks) for g in sorted({m for _, m in marks})}
            for a, marks in grades.items()
        },
        "graders_agree_on_correct": {
            "answers": len(both),
            "share": round(
                fmean((first[k] == "correct") == (second[k] == "correct") for k in both), 4
            )
            if both
            else None,
        },
        "runs": {
            a: {
                "rows": len(rows),
                "failed": sum(bool(r["error"]) for r in rows),
                "found_at_5_by_repeat": [
                    round(fmean(r["recall5"] for r in rows if r["repeat"] == n), 4)
                    for n in sorted({r["repeat"] for r in rows})
                ],
                "searches_that_timed_out": sum(r.get("search_timeouts", 0) for r in rows),
                "mean_tool_calls": round(fmean(r["tool_calls"] for r in rows), 1),
                "mean_tokens_in": optional_mean(rows, "tokens_in", 0),
                "mean_list_price_usd": optional_mean(rows, "list_price_usd", 4),
                "used_the_index": sum(r["searches"] > 0 for r in rows),
                "calls_outside_the_folder": sum(r["calls_outside_the_folder"] for r in rows),
            }
            for a, rows in agents.items()
        },
    }


def optional_mean(rows: list[dict], field: str, digits: int) -> float | None:
    values = [row.get(field) for row in rows]
    return None if any(v is None for v in values) else round(fmean(values), digits)


if __name__ == "__main__":
    with exclusive_run():
        summary = {c: summarize(c) for c in CORPORA}
        (RESULTS / "summary.json").write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=1))
