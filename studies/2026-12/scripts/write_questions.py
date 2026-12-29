"""Study 2: Claude writes test questions, then the same two searches answer them.

    python write_questions.py write wixqa
    python write_questions.py score wixqa [--old-questions wixqa_synthetic.jsonl]

`--old-questions` adds the 2025 AI-written questions from the WixQA `wixqa_synthetic` file.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import (
    RESULTS,
    SEED,
    WORK,
    WRITER_MODEL,
    StudyInterruptedError,
    check_run,
    claude,
    exclusive_run,
    load_docs,
    numbered_output,
    paired_gap,
    read_rows,
    real_questions,
    recall_at_5,
    save_rows,
    study_id,
    unique_rows,
)

REPEATS = 3
PER_CALL = 10
MAX_WORDS = 600
PROMPT = (
    "Write one test question per document, to evaluate a search system over a support site. "
    "Return the document number with each question.\n\n"
)
SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}, "question": {"type": "string"}},
                    "required": ["n", "question"],
                },
            }
        },
        "required": ["questions"],
    }
)


def write(corpus: str) -> None:
    docs = load_docs(corpus)
    folder = WORK / "exam" / corpus / "memory"
    folder.mkdir(parents=True, exist_ok=True)

    def batch(repeat: int, start: int) -> dict:
        picked = random.Random(SEED + repeat).sample(docs, 100)[start : start + PER_CALL]
        body = "\n\n".join(
            f"<document n={n}>\n{d['title']}\n"
            f"{' '.join(d['text'].split()[:MAX_WORDS])}\n</document>"
            for n, d in enumerate(picked)
        )
        run = claude(
            PROMPT + body,
            "--tools",
            "",
            "--json-schema",
            SCHEMA,
            cwd=folder,
            model=WRITER_MODEL,
        )
        items = numbered_output(run["output"], "questions", "n", len(picked))
        rows = []
        for i, doc in enumerate(picked):
            question = items[i].get("question")
            if not isinstance(question, str) or not question.strip():
                raise StudyInterruptedError("A generated question is empty or missing")
            rows.append({"repeat": repeat, "question": question, "needed": [doc["id"]]})
        return {
            "repeat": repeat,
            "start": start,
            "model": WRITER_MODEL,
            "resolved_model": run["resolved_model"],
            "cli_version": run["cli_version"],
            "rows": rows,
        }

    out = RESULTS / f"ai-questions-{corpus}.jsonl"
    existing = read_rows(out)
    identity = study_id(corpus, docs)
    check_run(existing, identity)
    done = validate_batches(existing, docs)
    for key in BATCH_KEYS:
        if key not in done:
            existing.append({**batch(*key), "study_id": identity})
            check_run(existing, identity)
            save_rows(out, existing)
    print(corpus, len(BATCH_KEYS) * PER_CALL, "questions written")


BATCH_KEYS = [(r, s) for r in range(1, REPEATS + 1) for s in range(0, 100, PER_CALL)]


def validate_batches(rows: list[dict], docs: list[dict]) -> dict[tuple, dict]:
    indexed = unique_rows(rows, "repeat", "start")
    if set(indexed) - set(BATCH_KEYS):
        raise ValueError("Unexpected generated-question batch")
    for (repeat, start), batch in indexed.items():
        picked = random.Random(SEED + repeat).sample(docs, 100)[start : start + PER_CALL]
        if batch["model"] != WRITER_MODEL or len(batch["rows"]) != PER_CALL:
            raise ValueError(f"Invalid generated-question batch {(repeat, start)}")
        for row, doc in zip(batch["rows"], picked, strict=True):
            if (
                row["repeat"] != repeat
                or row["needed"] != [doc["id"]]
                or not isinstance(row["question"], str)
                or not row["question"].strip()
            ):
                raise ValueError(f"Invalid generated question for {doc['id']}")
    return indexed


def old_questions(path: Path, docs: list[dict]) -> list[dict]:
    """The 2025 questions name an article by the dataset's id, so match on the article title."""
    corpus_rows = map(json.loads, path.with_name("corpus.jsonl").open(encoding="utf-8"))
    by_title: dict[str, list[str]] = {}
    for d in docs:
        by_title.setdefault(" ".join(d["title"].split()), []).append(d["id"])
    needed = {}
    for row in corpus_rows:
        ids = by_title.get(" ".join(row["title"].split()), [])
        if len(ids) == 1:
            needed[row["id"]] = ids
    rows = [
        {"question": q["question"], "needed": needed[q["article_ids"][0]]}
        for q in map(json.loads, path.open(encoding="utf-8"))
        if q["article_ids"][0] in needed
    ]
    return random.Random(SEED).sample(rows, 400)


def score(corpus: str, old: Path | None) -> None:
    from search_index import Index

    index = Index(corpus)
    real = list(real_questions(corpus).values())
    sets = {"released questions": real}
    if corpus == "wixqa":
        sets["expert-written split"] = [q for q in real if "-expert-" in q["id"]]
        sets["simulated chat split"] = [q for q in real if "-chat-" in q["id"]]
    rows = read_rows(RESULTS / f"ai-questions-{corpus}.jsonl")
    check_run(rows, study_id(corpus, index.docs))
    batches = validate_batches(rows, index.docs)
    if set(batches) != set(BATCH_KEYS):
        raise ValueError(f"Generated questions are incomplete for {corpus}")
    written = [row for batch in batches.values() for row in batch["rows"]]
    sets["Claude Sonnet 5.6, all three repeats"] = written
    for repeat in range(1, REPEATS + 1):
        sets[f"Claude Sonnet 5.6, repeat {repeat}"] = [q for q in written if q["repeat"] == repeat]
    if old:
        sets["an AI in 2025"] = old_questions(old, index.docs)
    report = {}
    for name, questions in sets.items():
        recall = {"bm25": [], "dense": []}
        for q in questions:
            found = index.search(q["question"])
            for method, values in recall.items():
                values.append(recall_at_5(q["needed"], [index.ids[i] for i in found[method][:5]]))
        report[name] = {
            "keyword": round(sum(recall["bm25"]) / len(questions), 4),
            "meaning": round(sum(recall["dense"]) / len(questions), 4),
            "meaning_minus_keyword": paired_gap(recall["dense"], recall["bm25"]),
        }
        print(corpus, name, json.dumps(report[name]))
    (RESULTS / f"ai-questions-{corpus}.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "score"))
    parser.add_argument("corpus", choices=("wixqa", "techqa"))
    parser.add_argument("--old-questions", type=Path)
    args = parser.parse_args()
    with exclusive_run():
        write(args.corpus) if args.action == "write" else score(args.corpus, args.old_questions)
