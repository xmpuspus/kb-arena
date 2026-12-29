"""Write one answer per question from the five documents that a single search found.

    python answer_one_search.py wixqa      # needs `search_index.py score wixqa` first

Claude Haiku 5.5 writes the answers, the same model as the agent runs, so the answer grades differ
because of the documents and not because of the writer.
"""

from __future__ import annotations

import json
import subprocess
import sys

from common import (
    AGENT_MODEL,
    RESULTS,
    WHAT,
    WORK,
    StudyInterruptedError,
    check_run,
    claude,
    digest,
    exclusive_run,
    load_docs,
    read_rows,
    save_rows,
    study_id,
    study_sample,
    unique_rows,
    verify_started_timeout,
)

ARMS = ("bm25", "dense", "hybrid")
MAX_WORDS = 1500
PROMPT = (
    "These are {what}. A search found them for a customer's question.\n\n{documents}\n\n"
    "<question>\n{question}\n</question>\n\n"
    "Give a short answer based only on those documents. If they do not hold the answer, say so."
)
SCHEMA = json.dumps(
    {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
)


def main(corpus: str) -> None:
    docs = {d["id"]: d for d in load_docs(corpus)}
    identity = study_id(corpus, list(docs.values()))
    rankings = read_rows(RESULTS / f"one-search-{corpus}.jsonl")
    if not rankings or any(r.get("study_id") != identity for r in rankings):
        raise ValueError("Rerun single search on the current study inputs")
    found = {key[0]: row["found"] for key, row in unique_rows(rankings, "id").items()}
    out = RESULTS / f"one-search-answers-{corpus}.jsonl"
    rows = read_rows(out)
    check_run(rows, identity)
    rankings_id = digest(rankings)
    if any(r.get("rankings_id") != rankings_id for r in rows):
        raise ValueError("Single-search rankings changed since answer generation")
    done = unique_rows(rows, "id", "arm")
    if any(
        row["model"] != AGENT_MODEL or row["error"] not in (None, "timeout")
        for row in done.values()
    ):
        raise ValueError("Unexpected model or error in the answer checkpoint")
    folder = WORK / "exam" / corpus / "memory"
    folder.mkdir(parents=True, exist_ok=True)

    def answer(q: dict, arm: str) -> dict:
        documents = "\n\n".join(
            f"<document>\n{docs[i]['title']}\n{' '.join(docs[i]['text'].split()[:MAX_WORDS])}\n"
            "</document>"
            for i in found[q["id"]][arm]
        )
        prompt = PROMPT.format(what=WHAT[corpus], documents=documents, question=q["question"])
        row = {"id": q["id"], "arm": arm, "model": AGENT_MODEL, "answer": "", "error": None}
        try:
            run = claude(
                prompt, "--tools", "", "--json-schema", SCHEMA, cwd=folder, model=AGENT_MODEL
            )
        except subprocess.TimeoutExpired as exc:
            runtime = verify_started_timeout(exc, AGENT_MODEL)
            return {**row, "error": "timeout", **runtime}
        text = run["output"].get("answer")
        if not isinstance(text, str):
            raise StudyInterruptedError("Claude Code returned an invalid answer")
        return {
            **row,
            "answer": text,
            "list_price_usd": run["list_price_usd"],
            "resolved_model": run["resolved_model"],
            "cli_version": run["cli_version"],
        }

    jobs = [(q, arm) for q in study_sample(corpus) for arm in ARMS if (q["id"], arm) not in done]
    for q, arm in jobs:
        rows.append({**answer(q, arm), "study_id": identity, "rankings_id": rankings_id})
        check_run(rows, identity)
        save_rows(out, rows)
    rows = read_rows(out)
    print(corpus, len(rows), "answers,", sum(bool(r["error"]) for r in rows), "failed")


if __name__ == "__main__":
    with exclusive_run():
        main(sys.argv[1])
