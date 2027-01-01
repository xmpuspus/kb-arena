"""Recompute the December comparisons from saved data. Only Python 3.11+ is needed."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import random
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).with_name("rankings.json.xz")
PACKED_SHA256 = "ec8f07185832ac485304149168735209f3c17795ccc35ea5db73c16bf533b0e8"
SHA256 = "af842b2baf7b83f30d16a27fa93e525f2571d979c2213c11f61950006f44ee29"
SEED = 20261222
METHODS = ("bm25", "dense", "hybrid")


def recall(row, arm):
    needed = set(row["needed"])
    return len(needed.intersection(row[arm][:5])) / len(needed)


def gap(left, right, draws=10_000):
    """Resample differences so both methods see the same questions in each draw."""
    delta = [x - y for x, y in zip(left, right, strict=True)]
    rng = random.Random(SEED)
    values = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(draws))
    return fmean(delta), values[draws // 40], values[-1 - draws // 40]


def load(path=DATA):
    with path.open("rb") as stream:
        packed = stream.read(68_504 + 1)
    if hashlib.sha256(packed).hexdigest() != PACKED_SHA256:
        raise ValueError("The saved rankings differ from the December snapshot.")
    try:
        raw = lzma.decompress(packed)
    except lzma.LZMAError as exc:
        raise ValueError("The saved rankings differ from the December snapshot.") from exc
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("The saved rankings differ from the December snapshot.")
    data = json.loads(raw)
    for key, count, arms in (("one_search", 1010, METHODS), ("pilot", 100, ("files", "index"))):
        rows = data[key]
        if len(rows) != count or len({row["id"] for row in rows}) != count:
            raise ValueError(f"Missing or repeated question in {key}")
        for row in rows:
            if not row["needed"] or any(len(row[arm]) > 5 for arm in arms):
                raise ValueError(f"Invalid ranking for {row['id']}")
    return data


def comparison(label, left, right):
    delta, low, high = gap(left, right)
    print(
        f"{label:<20} {len(left):>4}   {fmean(left):6.1%}   {fmean(right):6.1%}"
        f"   {100 * delta:+5.1f}   [{low * 100:+5.1f}, {high * 100:+5.1f}]"
    )


def collections(rows):
    for title, prefix in (
        ("Wix tickets", "wixqa-expert-"),
        ("Wix simulated chats", "wixqa-chat-"),
        ("TechQA", "techqa-"),
    ):
        yield title, [r for r in rows if r["id"].startswith(prefix)]


def show_changes(rows, before, after):
    print(f"Single search | Recall@5 per question | {before} -> {after}")
    for title, group in collections(rows):
        improved = 0
        worse = []
        for row in group:
            delta = recall(row, after) - recall(row, before)
            if delta > 0:
                improved += 1
            elif delta < 0:
                worse.append(row["id"])
        tied = len(group) - improved - len(worse)
        print(f"{title}: {improved} improved, {len(worse)} worse, {tied} tied")
        print("  Worse (inspect with --question):", " ".join(worse) or "-")


def report(data):
    rows = data["one_search"]
    print("Single search | Share of reference documents found in the first five")
    print("Collection              n     BM25      BGE   Fusion")
    for title, group in collections(rows):
        means = [fmean(recall(r, arm) for r in group) for arm in METHODS]
        print(f"{title:<20} {len(group):4}  " + "   ".join(f"{m:6.1%}" for m in means))
    print("\nWix agent pilot         n    Files    Index     Gap   95% range (points)")
    pairs = data["pilot"]
    for label, items in (
        ("Timeout as miss", pairs),
        ("Completed pairs", [r for r in pairs if not r["timeout"]]),
    ):
        comparison(label, [recall(r, "files") for r in items], [recall(r, "index") for r in items])
    print("\nWix question pilot      n      BGE     BM25     Gap   95% range (points)")
    for label, key in (("Tickets", "expert"), ("Synthetic", "synthetic")):
        scores = data["exam"][key]
        comparison(label, scores["dense"], scores["bm25"])
    print("\nThese pilots measure document retrieval. They do not grade answers.")


def inspect_question(row):
    print(row["id"])
    for arm in METHODS:
        ranks = [str(i) for i, item in enumerate(row[arm], 1) if item in row["needed"]]
        print(f"{arm:<8} recall {recall(row, arm):6.1%}    hits at ranks {', '.join(ranks) or '-'}")
        for doc in row[arm]:
            print("    ", "*" if doc in row["needed"] else " ", doc)
    print("* Reference documents:", ", ".join(row["needed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--changes",
        nargs=2,
        choices=METHODS,
        metavar=("BEFORE", "AFTER"),
        help="Compare recall@5 and list regressions between bm25, dense or hybrid",
    )
    mode.add_argument("--question", help="Inspect one saved ranking, e.g. wixqa-expert-000")
    args = parser.parse_args()
    data = load()
    if args.changes:
        show_changes(data["one_search"], *args.changes)
    elif args.question:
        questions = {r["id"]: r for r in data["one_search"]}
        if args.question not in questions:
            parser.error("Unknown question ID")
        inspect_question(questions[args.question])
    else:
        report(data)
