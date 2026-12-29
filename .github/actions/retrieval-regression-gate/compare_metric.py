"""Compare a fresh kb-arena retriever-lab run against a stored baseline.

Exits 1 when a named metric drops by more than the caller's threshold, so a
pull request that regresses retrieval quality fails its check instead of
merging silently. corpus, metric, and top_k are all checked against the
baseline file, not assumed, so a baseline never gets compared against a run
it was not recorded for.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import sys


def _load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _load_run(results_path: str) -> dict:
    matches = glob.glob(os.path.join(results_path, "run_*", "retriever_lab.json"))
    if len(matches) != 1:
        sys.exit(
            f"Expected exactly one retriever_lab.json under {results_path}, found {len(matches)}"
        )
    return _load_json(matches[0])


def _finite(raw: str, name: str) -> float:
    """One environment value as a real number, or a refusal.

    `float()` accepts `nan` and `inf`, and every comparison against NaN is
    false. A NaN threshold turned the gate green whatever the drop.
    """
    try:
        value = float(raw)
    except ValueError:
        sys.exit(f"{name} must be a number, got {raw!r}")
    if not math.isfinite(value):
        sys.exit(f"{name} must be a finite number, got {raw!r}")
    return value


INPUT_FIELDS = (
    "question_split",
    "question_count",
    "top_k",
    "question_set_fingerprint",
    "question_ids_fingerprint",
    "scored_question_ids_fingerprint",
    "qrels_fingerprint",
    "corpus_input_fingerprint",
    "chunk",
)


def _valid_identity_value(field: str, value: object) -> bool:
    if field == "qrels_fingerprint" and value is None:
        return True
    if field in ("question_count", "top_k"):
        return type(value) is int and value > 0
    if field == "chunk":
        return (
            isinstance(value, dict)
            and type(value.get("tokens")) is int
            and value["tokens"] > 0
            and type(value.get("overlap_tokens")) is int
            and 0 <= value["overlap_tokens"] < value["tokens"]
        )
    if not isinstance(value, str):
        return False
    if field == "question_split":
        return bool(value.strip())
    length = 64 if field == "corpus_input_fingerprint" or field.endswith("_ids_fingerprint") else 12
    return re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _check_input_identity(baseline: dict, run: dict, corpus: str, top_k: int) -> dict | None:
    required = os.environ.get("REQUIRE_INPUT_IDENTITY", "false")
    if required not in ("true", "false"):
        sys.exit("REQUIRE_INPUT_IDENTITY must be true or false")
    if "input_identity" not in baseline:
        if required == "true":
            sys.exit("Strict comparison requires baseline.input_identity; record a new baseline.")
        print("Warning: legacy baseline; evaluation input identity is unchecked.", file=sys.stderr)
        return None
    identity = baseline["input_identity"]
    if not isinstance(identity, dict):
        sys.exit("baseline.input_identity must be an object")
    manifests = run.get("manifests")
    manifest = manifests.get(corpus) if isinstance(manifests, dict) else None
    if not isinstance(manifest, dict):
        sys.exit("Fresh run does not carry a corpus manifest with input identity")
    for field in INPUT_FIELDS:
        if field not in identity or field not in manifest:
            sys.exit(f"Missing or invalid comparison input: {field}")
        old, new = identity.get(field), manifest.get(field)
        if not _valid_identity_value(field, old) or not _valid_identity_value(field, new):
            sys.exit(f"Missing or invalid comparison input: {field}")
        if old != new:
            sys.exit(f"Incomparable run: {field} differs from the baseline")
    if identity["top_k"] != top_k:
        sys.exit("Baseline input_identity.top_k does not match the gate")
    return identity


def _question_ids_fingerprint(ids: set[str]) -> str:
    # Same encoding as kb_arena.benchmark.manifest.question_ids_fingerprint,
    # with no dependency on the installed package version.
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _covers_questions(run: dict, corpus: str, strategy: str, count: int, identity: dict) -> bool:
    """Verify all row IDs and the subset used to calculate the strategy's scores."""
    rows = run.get("questions")
    if not isinstance(rows, list) or count < 1:
        return False
    seen: set[str] = set()
    scored: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or (row.get("corpus"), row.get("strategy")) != (
            corpus,
            strategy,
        ):
            continue
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            return False
        if row.get("execution_error") is not None:
            return False
        seen.add(qid)
        level = row.get("match_level")
        recall = row.get("recall_at_k")
        if level == "unscored":
            if recall is not None:
                return False
            continue
        if level not in ("chunk", "section", "document") or (
            type(recall) not in (int, float) or not 0 <= recall <= 1
        ):
            return False
        scored.add(qid)
    return (
        len(scored) == count
        and len(seen) == identity["question_count"]
        and _question_ids_fingerprint(seen) == identity["question_ids_fingerprint"]
        and _question_ids_fingerprint(scored) == identity["scored_question_ids_fingerprint"]
    )


def main() -> None:
    metric = os.environ["METRIC"]
    threshold = _finite(os.environ["THRESHOLD"], "THRESHOLD")
    corpus = os.environ["CORPUS"]
    top_k = int(os.environ["TOP_K"])
    baseline = _load_json(os.environ["BASELINE_PATH"])
    run = _load_run(os.environ["KB_ARENA_RESULTS_PATH"])

    for field, expected in (("corpus", corpus), ("metric", metric), ("top_k", top_k)):
        if baseline.get(field) != expected:
            sys.exit(
                f"Baseline records {field}={baseline.get(field)!r}, "
                f"the gate ran with {field}={expected!r}"
            )

    if run.get("stopped_by_cost_cap") is True:
        sys.exit("The fresh run was stopped by the cost cap, so it is not a complete run")
    identity = _check_input_identity(baseline, run, corpus, top_k)
    by_strategy = run.get("corpora", {}).get(corpus, {})
    failures = []
    # Every strategy the caller asked for has to be in the baseline. Walking
    # the baseline alone meant a newly added strategy could regress, or vanish
    # from the run, while the gate reported success over the ones it knew.
    requested = [
        name.strip() for name in os.environ.get("STRATEGIES", "").split(",") if name.strip()
    ]
    for name in requested:
        if name not in baseline["strategies"]:
            failures.append(f"{name}: the gate ran it and the baseline records no value for it")
    for strategy, baseline_value in baseline["strategies"].items():
        if type(baseline_value) not in (int, float) or not math.isfinite(baseline_value):
            # Python's JSON parser accepts NaN, and every comparison against it
            # is false, so a NaN baseline made the gate pass whatever the run did.
            failures.append(f"{strategy}: the baseline records {baseline_value!r}, not a number")
            continue
        strategy_result = by_strategy.get(strategy)
        if strategy_result is None:
            failures.append(f"{strategy}: missing from the fresh run")
            continue
        errors = strategy_result.get("execution_errors")
        count = strategy_result.get("questions")
        if errors is not None and (type(errors) is not int or errors != 0):
            failures.append(f"{strategy}: fresh run contains execution errors or an invalid count")
            continue
        if identity is not None and (
            errors is None
            or type(count) is not int
            or not _covers_questions(run, corpus, strategy, count, identity)
        ):
            failures.append(
                f"{strategy}: fresh run does not match the baseline's evaluation question IDs "
                f"or scored question IDs"
            )
            continue
        new_value = strategy_result.get(metric)
        if new_value is None:
            failures.append(f"{strategy}: {metric} missing from the fresh run")
            continue
        if type(new_value) not in (int, float) or not math.isfinite(new_value):
            # Every comparison against NaN is false, so an unusable number made
            # the gate pass rather than fail. A gate that cannot read its own
            # input has to say so.
            failures.append(f"{strategy}: {metric} read {new_value!r}, which is not a number")
            continue
        drop = baseline_value - new_value
        status = "REGRESSION" if drop > threshold else "ok"
        print(
            f"{strategy}: baseline={baseline_value:.4f} new={new_value:.4f} "
            f"drop={drop:.4f} [{status}]"
        )
        if drop > threshold:
            failures.append(
                f"{strategy}: {metric} dropped {drop:.4f}, over the {threshold} threshold"
            )

    if failures:
        sys.exit("Retrieval regression gate failed:\n" + "\n".join(failures))
    print("Retrieval regression gate passed.")


if __name__ == "__main__":
    main()
