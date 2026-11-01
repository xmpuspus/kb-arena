"""Fixes from the independent review of the section-reference scoring repair.

Each test names the input the review used to break the repair, and the result
the repair now gives on it. No model, embedding provider or database runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kb_arena.benchmark.ir_metrics import compute_all
from kb_arena.benchmark.variance import _lab_sample_suffix
from kb_arena.models.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


def _chunk(chunk_id: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("::", 1)[0],
        content="x",
        score=1.0,
        rank=rank,
        source_strategy="t",
    )


ORDER = ["x::1", "a::s1", "y::1", "z::1", "a::s2", "a::s3"]
REFS = {"a::s1", "a::s2", "a::s3"}


def test_section_fallback_bpref_matches_chunk_level_bpref_on_the_same_ranking():
    retrieved = [_chunk(c, i + 1) for i, c in enumerate(ORDER)]

    fallback = compute_all(retrieved=retrieved, expected_ids=set(), k=6, expected_doc_ids=REFS)
    chunk_level = compute_all(retrieved=retrieved, expected_ids=REFS, k=6)

    assert fallback.fallback_doc_level is True
    assert fallback.bpref == pytest.approx(chunk_level.bpref)
    assert fallback.bpref > 0.0


def test_a_miss_id_never_collides_with_a_reference_that_starts_with_underscores():
    refs = {"_0", "__0", "a::s1"}
    retrieved = [_chunk("x::1", 1), _chunk("a::s1", 2)]

    m = compute_all(retrieved=retrieved, expected_ids=set(), k=5, expected_doc_ids=refs)

    assert m.hits == ["a::s1"]
    assert 0.0 <= m.bpref <= 1.0


def test_a_document_ref_beside_a_section_ref_of_it_asks_for_that_section():
    m = compute_all(
        retrieved=[_chunk("a::s::0", 1)],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"a", "a::s"},
    )

    assert m.recall_at_k == pytest.approx(1.0)


def test_a_document_ref_alone_still_matches_any_section_of_it():
    m = compute_all(
        retrieved=[_chunk("b::other", 1)],
        expected_ids=set(),
        k=5,
        expected_doc_ids={"a::s", "b"},
    )

    assert m.recall_at_k == pytest.approx(0.5)


def _lab_record(questions: int, unscored: object, expected: int) -> dict:
    return {
        "source": "retriever_lab",
        "lab_status": "complete",
        "scored_fingerprint": "abc123",
        "questions": questions,
        "unscored": unscored,
        "manifest": {"question_count": expected},
    }


def test_a_run_whose_rest_are_unscored_questions_keys_as_whole():
    assert "partial" not in _lab_sample_suffix(_lab_record(3, 1, 4))


@pytest.mark.parametrize("unscored", [None, "1", True, -1])
def test_an_unscored_count_of_the_wrong_type_counts_as_zero(unscored):
    assert "partial-3-" in _lab_sample_suffix(_lab_record(3, unscored, 4))


def test_a_run_that_scored_fewer_questions_still_keys_as_partial():
    assert "partial-2-" in _lab_sample_suffix(_lab_record(2, 1, 4))


def test_an_unscored_question_adds_nothing_to_the_match_class_tally(tmp_path):
    from tests.test_keyless_scoring_acceptance import _build_corpus, _kb, _latest_lab, _question

    _build_corpus(
        tmp_path,
        [
            _question(
                "hd-1", "How long are audit logs retained?", ["security::audit-log-retention"]
            ),
            _question("hd-2", "Which colour is the logo?", []),
        ],
    )
    lab = _kb(["retriever-lab", "--corpus", "helpdesk", "--strategies", "bm25"], tmp_path)
    assert lab.returncode == 0, lab.stdout + lab.stderr

    summary = _latest_lab(tmp_path)["corpora"]["helpdesk"]["bm25"]
    retrieved_by_scored = sum(summary["match_classes"].values())
    assert summary["unscored"] == 1
    assert retrieved_by_scored <= 5


def test_a_run_with_nothing_scored_does_not_print_a_success_line(tmp_path):
    from tests.test_keyless_scoring_acceptance import _build_corpus, _kb, _question

    _build_corpus(tmp_path, [_question("hd-9", "Which colour is the logo?", [])])
    lab = _kb(["retriever-lab", "--corpus", "helpdesk", "--strategies", "bm25"], tmp_path)

    assert lab.returncode == 3
    assert "with no scored question" in lab.stdout
    assert "[green]" not in lab.stdout


def test_the_lab_page_renders_null_metrics_and_unscored_rows_without_calling_tofixed():
    page = (ROOT / "web" / "app" / "retriever-lab" / "page.tsx").read_text()

    assert 'typeof v === "number" ? v.toFixed(3) : "n/a"' in page
    assert 'row.match_level === "unscored"' in page
    assert "recall_at_k: number | null;" in page
