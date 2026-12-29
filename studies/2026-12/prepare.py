"""Build the public replay from local rankings and the two downloaded question sets."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def baselines(folder):
    from kb_arena.benchmark.questions import load_questions

    for corpus in ("wixqa", "techqa"):
        questions = {q.id: q for q in load_questions(corpus)}
        for row in records(folder / f"one-search-{corpus}.jsonl"):
            q = questions.pop(row["id"])
            needed = sorted({ref.split("::")[0].lower() for ref in q.ground_truth.source_refs})
            found = {
                k: [doc.lower() for doc in row["found"][k]] for k in ("bm25", "dense", "hybrid")
            }
            for name, docs in found.items():
                score = len(set(needed).intersection(docs[:5])) / len(needed)
                if abs(score - row["recall5"][name]) > 1e-9:
                    raise ValueError(f"Saved score disagrees with source references for {q.id}")
            yield {"id": q.id, "needed": needed, **found}
        if questions:
            raise ValueError(f"{corpus} lacks {len(questions)} rankings")


def pilot(folder):
    arms = {}
    for arm in ("files", "index"):
        rows = list(records(folder / f"agent-{arm}-claude-haiku-5-5.jsonl"))
        arms[arm] = {row["n"]: row for row in rows}
        if len(arms[arm]) != len(rows):
            raise ValueError("Duplicate pilot question")
    if arms["files"].keys() != arms["index"].keys():
        raise ValueError("Unpaired pilot")
    for number, row in sorted(arms["files"].items()):
        other = arms["index"][number]
        if row["error"] or other["error"] not in (None, "timeout"):
            raise ValueError("Unexpected pilot error")
        if not other["error"] and row["gold"] != other["gold"]:
            raise ValueError("Different references within a pair")
        yield {
            "id": f"wixqa-expert-{number:03d}",
            "needed": row["gold"],
            "files": row["found"],
            "index": [] if other["error"] else other["found"],
            "timeout": other["error"] == "timeout",
        }


def export(results, archive, destination):
    rows = sorted(baselines(results), key=lambda row: row["id"])
    pairs = list(pilot(archive))
    for row in rows + pairs:
        for values in row.values():
            if isinstance(values, list) and any(
                not re.fullmatch(r"[\w-]+(?:\.md)?", value) for value in values
            ):
                raise ValueError("Unexpected document identifier")
    # The earlier synthetic run retained per-question scores only, in query order.
    exam = json.loads((archive / "self_exam.json").read_text())
    scores = {}
    for label, split in [("synthetic", "machine-written"), ("expert", "real, expert-written")]:
        scores[label] = {arm: [item[0] for item in exam[split][arm]] for arm in ("bm25", "dense")}
    data = {"one_search": rows, "pilot": pairs, "exam": scores}
    raw = (json.dumps(data, separators=(",", ":")) + "\n").encode()
    destination.write_bytes(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.results, args.pilot, args.destination)
