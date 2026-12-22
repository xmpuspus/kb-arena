"""Acceptance: a keyless retriever-lab run gives an honest score without chunk labels.

On 2026-11-01 a fresh 0.11.0 install scored a correct BM25 hit as 0.0. The question
carried `source_refs: ["methodology::retrieval-only"]` and no `expected_chunks`.
BM25 returned that exact section at rank 4, and the doc-level fallback compared
the chunk's `doc_id` ("methodology") with the section reference, so nothing matched.

The contract these tests hold:

- A section-form reference matches the retrieved section and any chunk inside it,
  never a sibling section and never a document whose id only starts with the same text.
- A document-form reference still matches any section of that document.
- Each per-question record in retriever_lab.json names its `match_level`:
  "chunk", "section", "document" or "unscored".
- A question with no expected chunks and no source refs is "unscored". It stays
  out of the means, and the strategy summary counts it under "unscored".
- The console says "scored without chunk labels" when any question used a fallback.
- When no question can be scored, the command prints "cannot score" and exits 3.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kb_arena.benchmark.ir_metrics import compute_all
from kb_arena.models.retrieval import RetrievedChunk


def _chunk(chunk_id: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("::", 1)[0],
        content="x",
        score=1.0,
        rank=rank,
        source_strategy="bm25",
    )


def test_a_section_reference_matches_the_retrieved_section():
    retrieved = [
        _chunk("methodology::fair-comparisons", 1),
        _chunk("methodology::retrieval-only", 2),
    ]
    m = compute_all(
        retrieved=retrieved,
        expected_ids=set(),
        k=5,
        expected_doc_ids={"methodology::retrieval-only"},
    )
    assert m.hit_at_k == 1
    assert m.recall_at_k == pytest.approx(1.0)
    assert m.mrr == pytest.approx(0.5)


def test_a_section_reference_matches_a_chunk_inside_that_section():
    m = compute_all(
        retrieved=[_chunk("methodology::retrieval-only::3", 1)],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"methodology::retrieval-only"},
    )
    assert m.recall_at_k == pytest.approx(1.0)
    assert m.mrr == pytest.approx(1.0)


def test_a_section_reference_does_not_match_a_sibling_section():
    m = compute_all(
        retrieved=[
            _chunk("methodology::fair-comparisons", 1),
            _chunk("methodology::evidence-record", 2),
        ],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"methodology::retrieval-only"},
    )
    assert m.hit_at_k == 0
    assert m.recall_at_k == pytest.approx(0.0)


def test_a_reference_does_not_match_a_document_that_only_shares_a_prefix():
    m = compute_all(
        retrieved=[_chunk("methodology::retrieval-only", 1)],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"method"},
    )
    assert m.recall_at_k == pytest.approx(0.0)


def test_a_document_reference_still_matches_any_section_of_that_document():
    m = compute_all(
        retrieved=[_chunk("lambda/welcome::s1::0", 1)],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"lambda/welcome"},
    )
    assert m.recall_at_k == pytest.approx(1.0)


def test_mixed_document_and_section_references_each_count_once():
    m = compute_all(
        retrieved=[
            _chunk("getting-started::create-a-corpus", 1),
            _chunk("methodology::retrieval-only", 2),
            _chunk("getting-started::evaluate", 3),
        ],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"methodology::retrieval-only", "getting-started"},
    )
    assert m.recall_at_k == pytest.approx(1.0)


DOCS = {
    "billing.md": (
        "# Billing\n\n"
        "## Plan limits\n\nThe free plan allows three projects and one seat per workspace.\n\n"
        "## Invoices\n\nInvoices are emailed on the first day of each month as PDF files.\n\n"
        "## Refunds\n\nRefunds are possible within fourteen days of a charge.\n"
    ),
    "security.md": (
        "# Security\n\n"
        "## Audit log retention\n\nAudit logs are retained for ninety days before deletion.\n\n"
        "## Single sign-on\n\nSingle sign-on supports SAML and OpenID Connect providers.\n\n"
        "## Encryption\n\nAll stored data is encrypted with AES-256 keys rotated yearly.\n"
    ),
    "exports.md": (
        "# Exports\n\n"
        "## Nightly CSV export\n\nReports export as CSV files every night at midnight UTC.\n\n"
        "## Webhooks\n\nWebhooks retry a failed delivery five times with backoff.\n\n"
        "## Regions\n\nCustomer data stays in the region chosen at signup.\n"
    ),
}


def _question(qid: str, text: str, refs: list[str]) -> dict:
    return {
        "id": qid,
        "tier": 1,
        "type": "factoid",
        "hops": 1,
        "split": "development",
        "question": text,
        "ground_truth": {"answer": "see docs", "source_refs": refs},
    }


REPO_ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env["PYTHONNOUSERSITE"] = "1"
    # The command runs from a temp folder, so put this checkout's code first.
    # An editable install elsewhere would otherwise answer the import.
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def _kb(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "kb_arena.cli", *args],
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )


def _build_corpus(root: Path, questions: list[dict]) -> None:
    raw = root / "datasets" / "helpdesk" / "raw"
    raw.mkdir(parents=True)
    for name, body in DOCS.items():
        (raw / name).write_text(body)
    qdir = root / "datasets" / "helpdesk" / "questions"
    qdir.mkdir(parents=True)
    import yaml

    (qdir / "tier1_factoid.yaml").write_text(yaml.safe_dump(questions, sort_keys=False))
    ingest = _kb(["ingest", "datasets/helpdesk/raw", "--corpus", "helpdesk"], root)
    assert ingest.returncode == 0, ingest.stdout + ingest.stderr
    build = _kb(["build-vectors", "--corpus", "helpdesk", "--strategy", "bm25"], root)
    assert build.returncode == 0, build.stdout + build.stderr


def _section_ids(root: Path) -> set[str]:
    path = root / "datasets" / "helpdesk" / "processed" / "documents.jsonl"
    ids = set()
    for line in path.read_text().splitlines():
        doc = json.loads(line)
        for section in doc.get("sections", []):
            ids.add(f"{doc['id']}::{section['id']}")
    return ids


def _latest_lab(root: Path) -> dict:
    runs = sorted(
        (root / "results").glob("run_*/retriever_lab.json"), key=lambda p: p.stat().st_mtime
    )
    assert runs, "retriever-lab wrote no retriever_lab.json"
    return json.loads(runs[-1].read_text())


def test_keyless_bm25_run_scores_section_hits_and_names_the_match_level(tmp_path):
    questions = [
        _question(
            "hd-001",
            "How long are audit logs retained before deletion?",
            ["security::audit-log-retention"],
        ),
        _question(
            "hd-002",
            "How many projects does the free plan allow?",
            ["billing::plan-limits"],
        ),
        _question(
            "hd-003",
            "When do reports export as CSV files?",
            ["exports::nightly-csv-export"],
        ),
        _question("hd-004", "Which colour is the logo?", []),
    ]
    _build_corpus(tmp_path, questions)
    sections = _section_ids(tmp_path)
    for ref in (
        "security::audit-log-retention",
        "billing::plan-limits",
        "exports::nightly-csv-export",
    ):
        assert ref in sections, f"fixture section id {ref} not in {sorted(sections)}"

    lab = _kb(
        ["retriever-lab", "--corpus", "helpdesk", "--strategies", "bm25", "--top-k", "5"],
        tmp_path,
    )
    output = lab.stdout + lab.stderr
    assert lab.returncode == 0, output
    assert "scored without chunk labels" in output

    data = _latest_lab(tmp_path)
    summary = data["corpora"]["helpdesk"]["bm25"]
    assert summary["unscored"] == 1
    assert summary["questions"] == 3
    assert summary["mean_recall_at_k"] == pytest.approx(1.0)

    records = {
        r["question_id"]: r
        for r in data["questions"]
        if r.get("strategy") == "bm25" and r.get("corpus") == "helpdesk"
    }
    assert records["hd-001"]["match_level"] == "section"
    assert records["hd-001"]["recall_at_k"] == pytest.approx(1.0)
    assert records["hd-004"]["match_level"] == "unscored"


def test_a_run_with_nothing_to_score_says_cannot_score_and_exits_3(tmp_path):
    questions = [
        _question("hd-101", "How long are audit logs retained?", []),
        _question("hd-102", "How many projects does the free plan allow?", []),
    ]
    _build_corpus(tmp_path, questions)

    lab = _kb(["retriever-lab", "--corpus", "helpdesk", "--strategies", "bm25"], tmp_path)
    output = lab.stdout + lab.stderr
    assert lab.returncode == 3, output
    assert "cannot score" in output.lower()
    assert "0.000" not in output
