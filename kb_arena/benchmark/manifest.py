"""Experiment manifest: what a run measured, so two runs can be compared honestly.

A leaderboard that averages runs made against different question sets,
different qrels, different judges, or different top_k values reports a
number that measured nothing. The manifest names each of those inputs and
folds the ones that must match into one compatibility key. Runs share a
row only when their keys match.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from kb_arena import __version__
from kb_arena.settings import settings

SCHEMA_VERSION = 2
LEGACY_KEY = "legacy"  # a result file written before manifests existed
# A run that names no version and no commit. Two of them are not one build.
UNRECORDED_BUILD = "unrecorded"


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[
        :12
    ]


def _question_record(q) -> dict:
    # The judge reads the ground-truth answer, the required entities, the
    # constraints, and the source refs. A change to any of them changes the
    # score, so the whole record goes into the fingerprint, not a few fields.
    if hasattr(q, "model_dump"):
        return q.model_dump(mode="json")
    return {k: v for k, v in vars(q).items() if not k.startswith("_")}


def question_set_fingerprint(questions) -> str:
    """Stable across file order and process runs. Changes when any field of a question changes."""
    rows = sorted((_question_record(q) for q in questions), key=lambda r: str(r.get("id")))
    return _digest(rows)


def question_ids_fingerprint(ids: Iterable[str]) -> str:
    """Identify a question sample using the IDs recorded in the result rows."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def qrels_fingerprint(corpus: str) -> str | None:
    """A digest of the parsed labels. A comment or a reflow in the YAML never moves it."""
    path = Path(settings.datasets_path) / corpus / "questions" / "expected_chunks.yaml"
    if not path.exists():
        return None
    try:
        parsed = yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        return _digest(path.read_bytes().hex())
    # A version 2 file wraps the labels with a record of the candidate pool.
    # The pool describes how the labels were made, so a change to
    # --n-candidates alone must not read as different ground truth.
    if isinstance(parsed, dict) and "labels" in parsed and "version" in parsed:
        return _digest(parsed["labels"])
    return _digest(parsed)


def corpus_input_fingerprint(corpus: str) -> str | None:
    """SHA-256 of the processed source snapshot, not of strategy-specific index files.

    Absolute workspace paths and generated index files are excluded. Record
    order inside each JSONL file is preserved because it can affect tie breaks.
    Missing, malformed, or unreadable inputs cannot produce comparable evidence.
    """
    root = Path(settings.datasets_path) / corpus / "processed"
    digest = hashlib.sha256()
    has_documents = False
    try:
        for path in sorted(root.glob("*.jsonl")):
            digest.update(json.dumps(path.name).encode())
            digest.update(b"\n")
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        return None
                    canonical = json.dumps(
                        record,
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    digest.update(canonical.encode())
                    digest.update(b"\n")
                    has_documents = True
    except (OSError, UnicodeError, ValueError):
        return None
    return digest.hexdigest() if has_documents else None


def judge_identity() -> dict[str, str]:
    """The provider and model that grade answers. The judge can sit on its own provider."""
    provider = settings.judge_provider or settings.llm_provider
    model = {
        "anthropic": settings.judge_model,
        "openai": settings.openai_judge_model,
        "ollama": settings.ollama_judge_model,
    }.get(provider, "")
    return {"provider": provider, "model": model}


def generation_identity() -> dict[str, str]:
    """The provider and model that answer the questions. A different answerer is a different run."""
    provider = settings.llm_provider
    model = {
        "anthropic": settings.generate_model,
        "openai": settings.openai_generate_model,
        "ollama": settings.ollama_generate_model,
    }.get(provider, "")
    return {"provider": provider, "model": model}


def retrieval_identity() -> dict[str, Any]:
    """Record retrieval settings that can change the ranking between runs."""
    provider = settings.llm_provider
    routing_model = {
        "anthropic": settings.fast_model,
        "openai": settings.openai_fast_model,
        "ollama": settings.ollama_fast_model,
    }.get(provider, "")
    return {
        "hybrid_router": {"provider": provider, "model": routing_model},
        "multi_query_n": settings.multi_query_n,
        "sqr_fanout": settings.sqr_fanout,
        "sqr_n_qubits": settings.sqr_n_qubits,
        "sqr_shots": settings.sqr_shots,
        "late_interaction_fanout": settings.late_interaction_fanout,
        "late_interaction_model": settings.late_interaction_model,
        "splade_model": settings.splade_model,
        "splade_top_terms": settings.splade_top_terms,
        "reranker_backend": settings.reranker_backend,
        "reranker_model": settings.reranker_model,
        "qiss": {
            "fanout": max(settings.qiss_fanout, 1),
            "decompose": settings.qiss_decompose,
            "max_subqueries": settings.qiss_max_subqueries if settings.qiss_decompose else None,
        },
    }


def embedding_identity() -> dict[str, str]:
    provider = settings.embedding_provider
    model = {
        "openai": settings.embedding_model,
        "ollama": settings.ollama_embedding_model,
        "bge": "BAAI/bge-large-en-v1.5",
    }.get(provider, settings.embedding_model)
    return {"provider": provider, "model": model}


def git_sha() -> str | None:
    """Best effort. A wheel install has no repository, and that is fine.

    The whole commit, not the abbreviation. `kb-arena variance` compares this
    value for equality when it decides whether two runs came from one build,
    and an abbreviation is a prefix rather than an identity.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.strip()
    if not sha:
        return None
    # An uncommitted change is not the commit it sits on. Without this, a
    # developer comparing a local edit against the last commit would see the
    # two runs called one build and their difference reported as noise.
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            capture_output=True,
            text=True,
            timeout=2,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if dirty.returncode != 0:
        return None
    if dirty.stdout.strip():
        # Two different working trees on one commit are two different builds,
        # so a bare "-dirty" would call them repeats of each other. The digest
        # of the uncommitted diff tells them apart.
        try:
            diff = subprocess.run(
                ["git", "diff", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=Path(__file__).resolve().parents[2],
            )
        except (OSError, subprocess.SubprocessError):
            return f"{sha}-dirty"
        if diff.returncode != 0:
            return f"{sha}-dirty"
        return f"{sha}-dirty-{_digest(diff.stdout)[:8]}"
    return sha


# The fields that decide whether two runs compare. The reader recomputes the
# key from these, so a stale or edited stored key can never group two runs
# that differ in one of them.
CORE_FIELDS = (
    "schema_version",
    "corpus",
    "question_split",
    "question_set_fingerprint",
    "qrels_fingerprint",
    "generation",
    "scoring",
    "judge",
    "embedding",
    "chunk",
    "top_k",
)


def core_of(manifest: dict) -> dict:
    core = {field: manifest.get(field) for field in CORE_FIELDS}
    # Preserve the digest of older results. Their unknown retrieval setup is
    # kept separate from runs that record these settings.
    if "retrieval" in manifest:
        core["retrieval"] = manifest["retrieval"]
    return core


def build_manifest(
    corpus: str,
    questions,
    *,
    top_k: int,
    split: str,
    reference_free: bool,
    seed_covers_whole_run: bool = True,
) -> dict:
    """The record a result file carries. The compatibility key covers the core."""
    core = {
        "schema_version": SCHEMA_VERSION,
        "corpus": corpus,
        "question_split": split or "all",
        "question_set_fingerprint": question_set_fingerprint(questions),
        "qrels_fingerprint": qrels_fingerprint(corpus),
        "generation": generation_identity(),
        "retrieval": retrieval_identity(),
        # RAGAS adds judge calls and changes the recorded scores and cost.
        "scoring": {
            "reference_free": reference_free,
            "ragas": bool(settings.benchmark_enable_ragas),
        },
        # A reference-free run never calls the judge, so its identity must
        # not split runs that scored the same way.
        "judge": None if reference_free else judge_identity(),
        "embedding": embedding_identity(),
        "chunk": {"tokens": settings.chunk_tokens, "overlap_tokens": settings.chunk_overlap_tokens},
        "top_k": top_k,
    }
    return {
        **core,
        # Deliberately outside the core: two runs that differ only by seed
        # measured the same experiment, so they must group together and give
        # a spread instead of splitting into two keys of one run each.
        "seed": seed_identity(covers_whole_run=seed_covers_whole_run),
        "question_count": len(questions),
        "code_version": __version__,
        "git_sha": git_sha(),
        "compatibility_key": _digest(core_of(core)),
    }


def build_identity(run: dict) -> str:
    """The build a stored result came from, for grouping repeats.

    A compatibility key says two runs measured the same experiment. It leaves
    the code version out on purpose, so a reader can compare across releases.
    That makes it the wrong key for a spread or a mean: two runs from different
    commits differ by a code change, and averaging them reports that change as
    noise. Several commits share one unreleased version during development, so
    the commit decides.

    Every surface that groups runs calls this, so `kb-arena variance` and the
    leaderboard cannot disagree about what a repeat is.
    """
    manifest = run.get("manifest")
    manifest = manifest if isinstance(manifest, dict) else {}
    version = manifest.get("code_version")
    sha = manifest.get("git_sha")
    if not version and not sha:
        return UNRECORDED_BUILD
    label = str(version) if version else UNRECORDED_BUILD
    return f"{label}@{sha}" if sha else label


def seed_identity(covers_whole_run: bool = True) -> dict:
    """The seed a run sets, and what that seed does and does not control.

    Nothing in KB Arena samples from a strategy today, and the judge runs at
    temperature 0, so a repeat still moves through provider-side variation
    this seed cannot reach. Saying so is the point: a reader must not read a
    captured seed as a promise of an identical run.
    """
    return {
        "value": int(settings.run_seed),
        # A resume of a checkpoint written before seeds existed inherits
        # records scored under an unknown seed. The reader is told, rather than
        # left to assume the value below covers the whole run.
        "covers_whole_run": bool(covers_whole_run),
        # Only what code in this package actually reads. A claim here that no
        # consumer honours is a record of work that never happened.
        "controls": ["optimize trial order", "bootstrap resampling"],
        "does_not_control": [
            "provider-side model sampling",
            "retrieval tie order",
            "judge output",
        ],
    }


def judge_provider_of(manifest: dict) -> str:
    """The judge provider a manifest names, or empty when the run never judged."""
    judge = manifest.get("judge") if isinstance(manifest, dict) else None
    return str(judge.get("provider", "")) if isinstance(judge, dict) else ""


def compatibility_key(data: dict) -> str:
    """The key a stored result groups under. A file without a manifest is legacy."""
    manifest = data.get("manifest")
    if not isinstance(manifest, dict):
        return LEGACY_KEY
    # A stamped manifest names its question set. Recompute the key from the
    # core fields instead of trusting the stored one, so a stale, edited, or
    # blank key can never group runs that differ.
    fingerprint = manifest.get("question_set_fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        key = _digest(core_of(manifest))
        # A run the cost cap stopped scored fewer questions than its manifest
        # names. It never blends with a full run of the same experiment.
        scored = _scored_count(data)
        if scored is not None:
            # A partial run of 10 questions and one of 70 are not repeats of
            # one experiment. Neither are two runs of 10 that scored different
            # questions, so the suffix names which ones, not only how many.
            return f"{key}-partial-{scored}-{_scored_fingerprint(data)}"
        return key
    return LEGACY_KEY


def question_digest(ids: list[str]) -> str:
    """A short, stable digest of a question id list.

    `variance` needs the same digest for a lab run, and two copies of this rule
    would drift. Then the two surfaces would disagree about whether two short
    runs covered the same questions.
    """
    return _digest(sorted(ids))[:8]


def _scored_fingerprint(data: dict) -> str:
    """A short digest of which questions a partial run scored."""
    records = data.get("records")
    if not isinstance(records, list):
        return "none"
    ids = sorted(
        str(r.get("question_id") or r.get("id") or "") for r in records if isinstance(r, dict)
    )
    return _digest(ids)[:8] if ids else "none"


def _scored_count(data: dict) -> int | None:
    """How many questions a partial run scored, or None when the run is whole.

    A run the cost cap stopped scored fewer questions than its manifest names.
    It never blends with a full run, and it never blends with a partial run of
    a different size either.
    """
    manifest = data.get("manifest")
    manifest = manifest if isinstance(manifest, dict) else {}
    records = data.get("records")
    count = len(records) if isinstance(records, list) else None
    expected = manifest.get("question_count")
    whole = isinstance(expected, int) and count is not None and count >= expected
    if whole:
        # The cap stopped the run after the last question, so nothing is
        # missing and the run compares with every other whole run.
        return None
    if data.get("stopped_by_cost_cap") is True:
        return count if count is not None else -1
    if isinstance(expected, int) and count is not None and count < expected:
        return count
    return None


def _is_partial(data: dict, manifest: dict) -> bool:
    """Kept for readers outside this module. The key uses `_scored_count`."""
    return _scored_count(data) is not None


def manifest_summary(data: dict) -> dict:
    """The few manifest fields a leaderboard row shows next to its numbers."""
    manifest = data.get("manifest") if isinstance(data.get("manifest"), dict) else {}
    # A v1 file dumped through the v2 model carries an empty manifest. That
    # is still a legacy file, and a summary of nulls would say otherwise.
    fingerprint = manifest.get("question_set_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        return {}
    judge = manifest.get("judge") if isinstance(manifest.get("judge"), dict) else {}
    return {
        "schema_version": manifest.get("schema_version", 1),
        "question_split": manifest.get("question_split"),
        "question_set_fingerprint": manifest.get("question_set_fingerprint"),
        "qrels_fingerprint": manifest.get("qrels_fingerprint"),
        "judge_model": judge.get("model"),
        "top_k": manifest.get("top_k"),
    }
