"""The review findings on the section-reference scoring and retrieval-time calls.

No model, embedding provider or database runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kb_arena.benchmark import optimizer, retriever_lab, runner, variance
from kb_arena.benchmark.evidence import _measurement_problems
from kb_arena.benchmark.ir_metrics import compute_all, match_class
from kb_arena.benchmark.manifest import question_ids_fingerprint
from kb_arena.benchmark.result_schema import read_lab_run
from kb_arena.chatbot.router import IntentRouter
from kb_arena.llm.client import LLMClient, LLMResponse, _compute_cost
from kb_arena.models.benchmark import GroundTruth, Question
from kb_arena.models.retrieval import RetrievalTrace, RetrievedChunk
from kb_arena.settings import settings
from kb_arena.strategies.base import AnswerResult
from kb_arena.strategies.hybrid import HybridStrategy
from kb_arena.strategies.quantum.qiss import QISSStrategy

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / ".github/actions/retrieval-regression-gate/compare_metric.py"
# The keyword scan finds nothing in this question, so the router asks the model.
UNKEYED = "Lambda memory ceiling"


def _question(qid: str, refs: list[str]) -> Question:
    return Question(
        id=qid,
        tier=1,
        type="factoid",
        hops=1,
        question=f"q for {qid}",
        ground_truth=GroundTruth(answer="a", source_refs=refs),
    )


def _chunk(chunk_id: str, doc_id: str = "doc", metadata: dict | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        content="x",
        rank=1,
        source_strategy="t",
        metadata=metadata or {},
    )


class _Paid:
    """A strategy whose retrieval costs `price` and fails for the named questions."""

    def __init__(self, name="paid", price=1.0, fails=()):
        self.name = name
        self.price = price
        self.fails = set(fails)
        self.seen: list[str] = []

    async def query(self, question, top_k, corpus="all"):
        self.seen.append(question)
        client = object.__new__(LLMClient)
        client.price = self.price
        await client.generate(question, "", "rewrite", purpose="retrieval")
        if question in self.fails:
            raise ValueError("empty hypothetical document")
        return AnswerResult(
            answer="",
            strategy=self.name,
            retrieval=RetrievalTrace(query=question, retrieved=[_chunk("doc::sec")]),
        )


@pytest.fixture
def priced(monkeypatch):
    async def fake_call(self, model_key, system, user, *args, **kwargs):
        return LLMResponse(text="x", input_tokens=10, output_tokens=5, cost_usd=self.price)

    monkeypatch.setattr(LLMClient, "_call", fake_call)


async def _lab(monkeypatch, tmp_path, strategies, questions, cap):
    monkeypatch.setattr(runner, "_load_strategies", lambda f: strategies)
    monkeypatch.setattr(retriever_lab, "load_questions", lambda c, split="": questions)
    monkeypatch.setattr(settings, "results_path", str(tmp_path))
    monkeypatch.setattr(settings, "benchmark_cost_cap_usd", cap)
    monkeypatch.setattr(settings, "benchmark_max_concurrent", 1)
    code = await retriever_lab.run_retriever_lab("demo", "paid", top_k=5)
    path = next(tmp_path.glob("run_*/retriever_lab.json"))
    return code, json.loads(path.read_text())


def _three():
    return [_question(f"q{i}", ["doc::sec"]) for i in range(1, 4)]


async def test_the_lab_stops_at_the_cost_cap_and_says_so(monkeypatch, tmp_path, priced, capsys):
    first, second = _Paid("one", fails={"q for q1"}), _Paid("two")
    code, data = await _lab(monkeypatch, tmp_path, [first, second], _three(), cap=2.0)

    assert code == 1
    assert first.seen == ["q for q1", "q for q2"]
    assert second.seen == []
    assert data["stopped_by_cost_cap"] is True
    assert data["status"] == "incomplete"
    assert data["retrieval_cost_usd"] == pytest.approx(2.0)
    assert data["corpora"]["demo"]["one"]["questions"] == 1
    assert data["corpora"]["demo"]["two"]["questions"] == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "cost cap" in out
    assert "$2.0000" in out


async def test_a_failed_question_keeps_what_it_spent(monkeypatch, tmp_path, priced):
    _, data = await _lab(monkeypatch, tmp_path, [_Paid(fails={"q for q1"})], _three()[:1], cap=0.0)

    row = data["questions"][0]
    assert row["execution_error"]["type"] == "ValueError"
    assert row["retrieval_cost_usd"] == pytest.approx(1.0)
    assert row["retrieval_tokens"] == 15


@pytest.mark.parametrize("cap", [0.0, 3.0], ids=["no cap", "cap reached on the last question"])
async def test_a_run_that_ran_every_question_is_not_stopped(monkeypatch, tmp_path, priced, cap):
    code, data = await _lab(monkeypatch, tmp_path, [_Paid()], _three(), cap=cap)

    assert code == 0
    assert data["stopped_by_cost_cap"] is False
    assert data["status"] == "complete"
    assert data["retrieval_cost_usd"] == pytest.approx(3.0)


async def test_optimize_stops_at_the_cost_cap(monkeypatch, tmp_path, priced, capsys):
    strategy = _Paid("bm25")
    monkeypatch.setattr("kb_arena.strategies.get_strategy", lambda name: strategy)
    monkeypatch.setattr(optimizer, "load_documents", lambda corpus, **kwargs: [])
    monkeypatch.setattr(optimizer, "load_questions", lambda corpus: _three())
    monkeypatch.setattr(settings, "benchmark_cost_cap_usd", 2.0)

    code = await optimizer.run_optimize("demo", "bm25", top_ks=[5], out_dir=str(tmp_path))

    assert code == 1
    assert len(strategy.seen) == 2
    report = json.loads((tmp_path / "optimize.json").read_text())
    assert report["stopped_by_cost_cap"] is True
    assert report["strategies"] == {}
    assert report["retrieval_cost_usd"] == pytest.approx(2.0)
    out = " ".join(capsys.readouterr().out.split())
    assert "cost cap" in out
    assert "$2.0000" in out


@pytest.mark.parametrize("method", ["classify", "extract"])
async def test_an_unmarked_classify_or_extract_is_skipped_in_the_lab(monkeypatch, method):
    call = AsyncMock(side_effect=AssertionError("an unmarked call reached the provider"))
    monkeypatch.setattr(LLMClient, "_call", call)
    client = object.__new__(LLMClient)

    with retriever_lab._PatchLLMClient():
        result = await getattr(client, method)("q", "system")

    assert (result if method == "classify" else result.text) == ""
    call.assert_not_awaited()


def _hybrid(llm):
    hybrid = HybridStrategy(router=IntentRouter(llm=llm))

    async def query(question, top_k, corpus="all"):
        intent = await hybrid._classify(question)
        return AnswerResult(
            answer=intent, strategy="hybrid", retrieval=RetrievalTrace(query=question)
        )

    hybrid.query = query
    return hybrid


async def test_the_hybrid_router_call_runs_in_the_lab(monkeypatch):
    call = AsyncMock(return_value=LLMResponse(text="relational", input_tokens=4, cost_usd=0.01))
    monkeypatch.setattr(LLMClient, "_call", call)
    hybrid = _hybrid(object.__new__(LLMClient))

    with retriever_lab._PatchLLMClient():
        trace = await retriever_lab._retrieve_only(hybrid, UNKEYED, 5)

    call.assert_awaited_once()
    assert trace.retrieval_cost_usd == pytest.approx(0.01)


async def test_a_failed_router_call_is_an_error_only_inside_the_lab(monkeypatch):
    monkeypatch.setattr(LLMClient, "_call", AsyncMock(side_effect=PermissionError("bad key")))
    hybrid = _hybrid(object.__new__(LLMClient))

    with (
        retriever_lab._PatchLLMClient(),
        pytest.raises(retriever_lab.RetrievalExecutionError, match="bad key"),
    ):
        await retriever_lab._retrieve_only(hybrid, UNKEYED, 5)

    assert await IntentRouter(llm=object.__new__(LLMClient)).classify(UNKEYED) == "factoid"


async def test_a_failed_qiss_split_is_an_error_only_inside_the_lab(monkeypatch):
    monkeypatch.setattr(LLMClient, "_call", AsyncMock(side_effect=PermissionError("bad key")))
    monkeypatch.setattr(settings, "qiss_decompose", True)
    qiss = QISSStrategy(llm_client=object.__new__(LLMClient))

    with retriever_lab._PatchLLMClient(), pytest.raises(PermissionError):
        await qiss._maybe_decompose("multi-hop question")

    assert await qiss._maybe_decompose("multi-hop question") == ["multi-hop question"]


# Every chunk id form a strategy emits, with the doc id and metadata beside it.
SECTION_FORMS = {
    "naive, contextual, temporal, metadata_filtered": ("doc::sec::0", {}),
    "bm25, splade": ("doc::sec", {}),
    "raptor leaf": ("L0:doc::sec::0", {}),
    "qna_pairs": ("qna:qna::doc::sec::7", {}),
    "knowledge_graph, lightrag": ("graph:doc::sec", {}),
    "pageindex": ("pageindex:doc::sec", {}),
    "http_retriever": ("vendor-8f3a", {"source_section_id": "sec"}),
}
# These name no section, so a section reference cannot match them.
SECTIONLESS_FORMS = {
    "raptor summary": "L1:L1_cluster_0",
    "graph without provenance": "graph:aws.lambda",
    "bm25 index without chunk ids": "doc::passage-0",
    "http_retriever without a section": "vendor-8f3a",
}


def _score(chunk: RetrievedChunk, refs: set[str]):
    return compute_all(retrieved=[chunk], expected_ids=set(), k=5, expected_doc_ids=refs)


@pytest.mark.parametrize("form", SECTION_FORMS)
def test_each_id_form_matches_its_section_and_not_a_sibling(form):
    chunk_id, metadata = SECTION_FORMS[form]
    chunk = _chunk(chunk_id, metadata=metadata)

    assert _score(chunk, {"doc::sec"}).recall_at_k == 1.0
    assert _score(chunk, {"doc::other"}).recall_at_k == 0.0
    assert _score(chunk, {"doc::se"}).recall_at_k == 0.0
    assert match_class(chunk_id, {"doc::sec"}, doc_level=True, doc_id="doc", metadata=metadata) in (
        "strict",
        "parent",
    )


@pytest.mark.parametrize("form", SECTIONLESS_FORMS)
def test_an_id_without_a_section_matches_no_section_reference(form):
    chunk = _chunk(SECTIONLESS_FORMS[form])

    assert _score(chunk, {"doc::sec"}).recall_at_k == 0.0
    assert _score(chunk, {"doc"}).recall_at_k == 1.0


def test_a_qna_pair_number_is_not_read_as_a_chunk_number():
    chunk = _chunk("qna:qna::doc::sec::0")

    assert compute_all(retrieved=[chunk], expected_ids={"doc::sec::0"}, k=5).recall_at_k == 0.0
    assert compute_all(retrieved=[chunk], expected_ids={"qna::doc::sec::0"}, k=5).recall_at_k == 1
    assert _score(chunk, {"doc::sec::0"}).recall_at_k == 0.0


QNA = _chunk("qna:qna::doc::sec::0")
OPAQUE = _chunk("vendor-8f3a", metadata={"source_section_id": "sec"})


@pytest.mark.parametrize("chunk", [QNA, OPAQUE], ids=["qna pair", "http retriever"])
def test_a_chunk_label_matches_the_section_a_chunk_came_from(chunk):
    found = compute_all(retrieved=[chunk], expected_ids={"doc::sec"}, k=5)
    sibling = compute_all(retrieved=[chunk], expected_ids={"doc::other"}, k=5)

    assert (found.recall_at_k, found.mrr, found.hits) == (1.0, 1.0, ["doc::sec"])
    assert sibling.recall_at_k == 0.0
    kind = {"doc_id": "doc", "metadata": chunk.metadata}
    assert match_class(chunk.chunk_id, {"doc::sec"}, **kind) == "strict"
    assert match_class(chunk.chunk_id, {"doc::other"}, **kind) == "unmapped"


def test_a_judged_negative_counts_against_the_section_a_chunk_came_from():
    miss = _chunk("vendor-1", metadata={"source_section_id": "bad"})
    m = compute_all(
        retrieved=[miss, OPAQUE], expected_ids={"doc::sec"}, k=5, judged_nonrelevant={"doc::bad"}
    )
    assert m.bpref == 0.0


def test_http_chunk_keeps_ancestors_within_its_reported_section():
    labels = {"doc::sec::passage"}
    metadata = {"source_doc_id": "doc", "source_section_id": "sec"}
    chunk = _chunk("doc::sec::passage::7", metadata=metadata)
    assert compute_all([chunk], labels, k=1).hits == ["doc::sec::passage"]
    assert match_class(chunk.chunk_id, labels, doc_id="doc", metadata=metadata) == "parent"

    conflicting = {**metadata, "source_section_id": "other"}
    chunk = _chunk("doc::sec::passage::7", metadata=conflicting)
    assert compute_all([chunk], labels, k=1).hits == []


@pytest.mark.parametrize("rejected_id", ["vendor-rejected", "doc::sec::rejected"])
async def test_lab_row_agrees_with_scoring_for_explicitly_rejected_http_chunk(
    monkeypatch, tmp_path, rejected_id
):
    negative = _chunk(rejected_id, metadata={"source_section_id": "sec"})
    relevant = OPAQUE.model_copy(update={"rank": 2})
    question = _three()[0]
    question.expected_chunks = ["doc::sec"]
    question.judged_negatives = [negative.chunk_id]
    strategy = SimpleNamespace(
        name="paid",
        query=AsyncMock(
            return_value=AnswerResult(
                answer="",
                strategy="paid",
                retrieval=RetrievalTrace(query=question.question, retrieved=[negative, relevant]),
            )
        ),
    )

    code, data = await _lab(monkeypatch, tmp_path, [strategy], [question], cap=0.0)

    assert code == 0
    row = data["questions"][0]
    assert row["precision_at_k"] == pytest.approx(0.5)
    assert [chunk["is_hit"] for chunk in row["retrieved"]] == [False, True]
    assert row["match_classes"] == {"strict": 1, "parent": 0, "doc": 0, "unmapped": 1}


async def test_lab_keeps_separate_matches_for_repeated_chunk_ids(monkeypatch, tmp_path):
    relevant = _chunk("reused-id", metadata={"source_section_id": "sec"})
    wrong_section = _chunk("reused-id", metadata={"source_section_id": "other"})
    question = _three()[0]
    strategy = SimpleNamespace(
        name="paid",
        query=AsyncMock(
            return_value=AnswerResult(
                answer="",
                strategy="paid",
                retrieval=RetrievalTrace(
                    query=question.question, retrieved=[relevant, wrong_section]
                ),
            )
        ),
    )

    code, data = await _lab(monkeypatch, tmp_path, [strategy], [question], cap=0.0)

    assert code == 0
    row = data["questions"][0]
    assert row["precision_at_k"] == pytest.approx(0.5)
    assert [chunk["is_hit"] for chunk in row["retrieved"]] == [True, False]
    assert row["match_classes"] == {"strict": 1, "parent": 0, "doc": 0, "unmapped": 1}


async def test_lab_counts_only_the_requested_ranks(monkeypatch, tmp_path):
    question = _three()[0]
    question.expected_chunks = ["hit"]
    trace = RetrievalTrace(
        query="q", retrieved=[_chunk(str(i)) for i in range(5)] + [_chunk("hit")]
    )
    answer = AnswerResult(answer="", strategy="paid", retrieval=trace)
    strategy = SimpleNamespace(name="paid", query=AsyncMock(return_value=answer))
    _, data = await _lab(monkeypatch, tmp_path, [strategy], [question], cap=0.0)
    row = data["questions"][0]
    assert len(row["retrieved"]) == 5
    assert not row["recall_at_k"] and not row["match_classes"]["strict"]


def test_blank_judgments_and_invalid_plugin_costs():
    data = _question("q", []).model_dump()
    question = Question(**{**data, "expected_chunks": [""], "judged_negatives": [" "]})
    assert retriever_lab._match_level(question) == "unscored"
    with pytest.raises(ValueError):
        RetrievalTrace(query="q", retrieval_cost_usd=float("inf"))


def test_specific_negative_beats_an_ancestor_with_a_strategy_prefix():
    chunk = _chunk("L0:doc::sec::passage::7")
    result = compute_all([chunk], {"L0:doc::sec"}, k=1, judged_nonrelevant={"doc::sec::passage"})
    assert not result.recall_at_k


def test_a_stored_label_with_the_qna_prefix_still_matches():
    m = compute_all(retrieved=[QNA], expected_ids={"qna::doc::sec::0"}, k=5)
    assert m.recall_at_k == 1.0


def test_a_graded_pair_label_takes_precedence_over_its_section():
    labels = {"qna::doc::sec::0": 2.0, "doc::sec": 1.0}
    m = compute_all(retrieved=[QNA], expected_ids=set(labels), expected_relevance=labels, k=1)
    assert m.hits == ["qna::doc::sec::0"]
    assert m.ndcg_at_k == 1.0


def test_source_refs_follow_provenance_when_a_vendor_id_looks_like_a_section():
    chunk = _chunk("other::wrong", metadata={"source_section_id": "sec"})
    assert _score(chunk, {"other::wrong"}).recall_at_k == 0.0
    assert _score(chunk, {"doc::sec"}).recall_at_k == 1.0
    assert compute_all(retrieved=[chunk], expected_ids={"other::wrong"}, k=1).hits == [
        "other::wrong"
    ]
    args = {"doc_level": True, "doc_id": chunk.doc_id, "metadata": chunk.metadata}
    assert match_class(chunk.chunk_id, {"other::wrong"}, **args) == "unmapped"


def test_variance_names_the_cost_cap_as_the_reason_a_run_is_incomplete():
    run = read_lab_run({**_lab_file(unscored=0, scored=3, stopped=True), "status": "incomplete"})
    assert "cost cap" in run.failure_reason


def test_a_ref_with_a_trailing_separator_counts_as_the_document():
    assert _score(_chunk("doc::sec"), {"doc", "doc::"}).recall_at_k == 1.0


@pytest.mark.parametrize(
    ("refs", "level"),
    [
        (["doc", "doc::sec"], "section"),
        (["doc::sec", "other"], "document"),
        (["doc::"], "document"),
        (["::"], "unscored"),
        (["  "], "unscored"),
    ],
)
def test_the_match_level_reads_the_refs_that_scoring_reads(refs, level):
    assert retriever_lab._match_level(_question("q", refs)) == level


def test_an_empty_ref_beside_a_section_ref_adds_nothing_to_find():
    assert _score(_chunk("doc::sec"), {"", "doc::sec"}).recall_at_k == 1.0


async def test_a_paid_question_row_carries_its_tokens_and_cost(monkeypatch, tmp_path, priced):
    _, data = await _lab(monkeypatch, tmp_path, [_Paid()], _three()[:1], cap=0.0)

    row = data["questions"][0]
    assert row["retrieval_tokens"] == 15
    assert row["retrieval_cost_usd"] == pytest.approx(1.0)


async def test_a_question_with_only_judged_negatives_is_scored_by_chunk(
    monkeypatch, tmp_path, priced
):
    judged = _question("q1", ["doc::sec"])
    judged.judged_negatives = ["doc::no"]
    _, data = await _lab(monkeypatch, tmp_path, [_Paid()], [judged], cap=0.0)

    assert data["questions"][0]["match_level"] == "chunk"
    assert data["corpora"]["demo"]["paid"]["questions"] == 1


async def test_an_unscored_row_carries_no_metric(monkeypatch, tmp_path, priced):
    _, data = await _lab(monkeypatch, tmp_path, [_Paid()], [_question("q1", [])], cap=0.0)

    row = data["questions"][0]
    for name in ("recall_at_k", "precision_at_k", "hit_at_k", "mrr", "ndcg_at_k"):
        assert row[name] is None, name


async def test_a_run_with_no_selected_question_says_cannot_score(monkeypatch, tmp_path, capsys):
    code, _ = await _lab(monkeypatch, tmp_path, [_Paid()], [], cap=0.0)

    assert code == 3
    # The per-strategy progress line prints only off a terminal. This one always prints.
    assert "cannot score: no scored questions in this run" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["raptor", "qna_pairs"])
def test_optimize_never_rebuilds_a_model_built_index(name):
    trials = optimizer.build_trials(
        name,
        top_ks=[3, 5],
        chunk_sizes=[256, 1024],
        embedding_providers=["openai", "bge"],
        reranker_backends=[],
        baseline=optimizer.baseline_config(name),
    )

    base = optimizer.baseline_config(name)
    assert not any(optimizer.needs_rebuild(trial, base) for trial in trials)


def test_every_lab_card_mean_goes_through_the_null_safe_formatter():
    page = (ROOT / "web" / "app" / "retriever-lab" / "page.tsx").read_text()

    assert page.count("m.mean_") == page.count("metric(m.mean_") == 5


async def test_the_summary_counts_each_match_level(monkeypatch, tmp_path, priced, capsys):
    questions = [_question("q1", ["doc::sec"]), _question("q2", ["doc"])]
    _, data = await _lab(monkeypatch, tmp_path, [_Paid()], questions, cap=0.0)

    levels = data["corpora"]["demo"]["paid"]["match_levels"]
    assert levels == {"chunk": 0, "section": 1, "document": 1}
    assert "match levels: section=1, document=1" in capsys.readouterr().out


async def test_an_ollama_call_costs_nothing(monkeypatch):
    client = object.__new__(LLMClient)
    client._models = {"generate": "deepseek-r1:8b"}
    provider = SimpleNamespace(
        complete=AsyncMock(
            return_value=SimpleNamespace(
                text="x",
                input_tokens=1000,
                output_tokens=1000,
                cache_creation_tokens=0,
                cache_read_tokens=0,
            )
        )
    )
    client._provider_for = lambda key: (provider, "ollama")

    response = await client._call_once("generate", "s", "u")

    assert _compute_cost("deepseek-r1:8b", 1000, 1000) > 0
    assert response.cost_usd == 0.0


def _lab_file(unscored: int, scored: int, stopped: bool = False) -> dict:
    rows = [
        {
            "corpus": "demo",
            "strategy": "bm25",
            "question_id": f"q{i}",
            "match_level": "section",
            "recall_at_k": 1.0,
        }
        for i in range(scored)
    ] + [
        {"corpus": "demo", "strategy": "bm25", "question_id": f"u{i}", "match_level": "unscored"}
        for i in range(unscored)
    ]
    return {
        "status": "incomplete" if stopped else "complete",
        "stopped_by_cost_cap": stopped,
        "manifests": {"demo": {"question_count": 3, "question_set_fingerprint": "a" * 12}},
        "corpora": {
            "demo": {
                "bm25": {
                    "questions": scored,
                    "unscored": unscored,
                    "execution_errors": 0,
                    "recall": 1.0,
                }
            }
        },
        "questions": rows,
    }


def _problems(tmp_path, data, live=None):
    (tmp_path / "retriever_lab.json").write_text(json.dumps(data))
    bundle = {"corpus": "demo", "results": ["retriever_lab.json"]}
    return _measurement_problems(bundle, tmp_path, live)


@pytest.mark.parametrize(("index", "value"), [(0, None), (0, True), (-1, 0.0)])
def test_evidence_rejects_inconsistent_recall(tmp_path, index, value):
    data = _lab_file(unscored=1, scored=2)
    data["questions"][index]["recall_at_k"] = value
    assert "match level" in _problems(tmp_path, data)[0]


def test_the_evidence_bundle_accepts_a_whole_run_with_an_unscored_question(tmp_path):
    assert _problems(tmp_path, _lab_file(unscored=1, scored=2)) == []
    assert "scored 2 of the 3" in _problems(tmp_path, _lab_file(unscored=0, scored=2))[0]


def test_the_evidence_bundle_rejects_omitting_a_labeled_question_from_scores(tmp_path):
    data = _lab_file(unscored=1, scored=2)
    questions = [_question("q0", ["doc::sec"]), _question("q1", ["doc::sec"]), _question("u0", [])]
    live = ("a" * 12, {}, questions)
    assert _problems(tmp_path, data, live) == []
    questions[2].judged_negatives = ["doc::sec"]
    assert (
        "different set of questions than the reviewed labels" in _problems(tmp_path, data, live)[0]
    )


def test_the_evidence_bundle_refuses_strategies_scoring_different_question_ids(tmp_path):
    data = _lab_file(unscored=1, scored=2)
    data["corpora"]["demo"]["hybrid"] = data["corpora"]["demo"]["bm25"]
    rows = [{**row, "strategy": "hybrid"} for row in data["questions"]]
    data["questions"].extend(rows)
    assert _problems(tmp_path, data) == []
    rows[0]["match_level"], rows[-1]["match_level"] = (
        rows[-1]["match_level"],
        rows[0]["match_level"],
    )
    rows[-1]["recall_at_k"] = rows[0].pop("recall_at_k")
    assert "different question IDs" in _problems(tmp_path, data)[0]


def test_the_evidence_bundle_refuses_a_run_the_cap_stopped(tmp_path):
    from kb_arena.benchmark.evidence import check_bundle

    problems = _problems(tmp_path, _lab_file(unscored=0, scored=3, stopped=True))
    issues = check_bundle({"results": ["retriever_lab.json"], "citable": False}, tmp_path)
    assert any("cost cap" in issue for issue in issues)

    assert "cost cap" in problems[0]


def _gate(tmp_path, data, *, qrels_fingerprint="b" * 12, omit=()):
    identity = {
        "question_split": "all",
        "question_count": 3,
        "top_k": 5,
        "question_set_fingerprint": "a" * 12,
        "qrels_fingerprint": qrels_fingerprint,
        "question_ids_fingerprint": question_ids_fingerprint(["q0", "q1", "u0"]),
        "scored_question_ids_fingerprint": question_ids_fingerprint(["q0", "q1"]),
        "corpus_input_fingerprint": "c" * 64,
        "chunk": {"tokens": 500, "overlap_tokens": 50},
    }
    for field in omit:
        del identity[field]
    data["manifests"]["demo"] = identity
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "corpus": "demo",
                "top_k": 5,
                "metric": "recall",
                "strategies": {"bm25": 1.0},
                "input_identity": identity,
            }
        )
    )
    (tmp_path / "run_one").mkdir(exist_ok=True)
    (tmp_path / "run_one" / "retriever_lab.json").write_text(json.dumps(data))
    env = {
        **os.environ,
        "METRIC": "recall",
        "THRESHOLD": "0.01",
        "CORPUS": "demo",
        "TOP_K": "5",
        "STRATEGIES": "bm25",
        "BASELINE_PATH": str(baseline),
        "KB_ARENA_RESULTS_PATH": str(tmp_path),
        "REQUIRE_INPUT_IDENTITY": "true",
    }
    return subprocess.run([sys.executable, str(GATE)], env=env, capture_output=True, text=True)


def test_the_gate_accepts_a_whole_run_with_an_unscored_question(tmp_path):
    result = _gate(tmp_path, _lab_file(unscored=1, scored=2))
    assert result.returncode == 0, result.stderr

    short = _lab_file(unscored=0, scored=2)
    # The rows are the witness, so a summary that only claims the third one fails.
    short["corpora"]["demo"]["bm25"]["unscored"] = 1
    assert "evaluation question IDs" in _gate(tmp_path, short).stderr


def test_the_gate_rejects_a_question_outside_the_baseline(tmp_path):
    data = _lab_file(unscored=1, scored=2)
    data["questions"][0]["question_id"] = "different"
    assert "evaluation question IDs" in _gate(tmp_path, data).stderr


def test_the_gate_rejects_a_different_scored_subset(tmp_path):
    data = _lab_file(unscored=1, scored=2)
    data["questions"][0]["match_level"] = "unscored"
    data["questions"][0]["recall_at_k"] = None
    data["questions"][-1]["match_level"] = "section"
    data["questions"][-1]["recall_at_k"] = 1.0
    assert "scored question IDs" in _gate(tmp_path, data).stderr


def test_the_gate_accepts_inline_judgments_without_an_external_qrels_file(tmp_path):
    result = _gate(tmp_path, _lab_file(unscored=1, scored=2), qrels_fingerprint=None)
    assert result.returncode == 0, result.stderr
    result = _gate(tmp_path, _lab_file(unscored=1, scored=2), omit=("qrels_fingerprint",))
    assert "Missing or invalid comparison input: qrels_fingerprint" in result.stderr


def test_the_gate_rejects_an_identity_missing_its_question_ids_fingerprint(tmp_path):
    result = _gate(tmp_path, _lab_file(unscored=1, scored=2), omit=("question_ids_fingerprint",))
    assert "Missing or invalid comparison input: question_ids_fingerprint" in result.stderr


@pytest.mark.parametrize("qid", ["q0", None, " "])
def test_the_gate_rejects_unscored_rows_without_distinct_question_ids(tmp_path, qid):
    data = _lab_file(unscored=1, scored=2)
    data["questions"][-1]["question_id"] = qid
    assert _gate(tmp_path, data).returncode != 0


def test_the_gate_rejects_a_short_run_with_only_a_summary_claim(tmp_path):
    data = _lab_file(unscored=1, scored=2)
    del data["questions"]
    assert _gate(tmp_path, data).returncode != 0


def test_variance_counts_only_distinct_unscored_ids_from_question_rows():
    data = _lab_file(unscored=1, scored=2)
    (record,) = variance._flatten_lab_run(data, "demo")
    assert variance._lab_sample_suffix(record) == "-lab"
    data["questions"][-1]["question_id"] = data["questions"][0]["question_id"]
    (record,) = variance._flatten_lab_run(data, "demo")
    assert "partial-2" in variance._lab_sample_suffix(record)


def test_the_gate_refuses_a_run_the_cap_stopped(tmp_path):
    result = _gate(tmp_path, _lab_file(unscored=0, scored=3, stopped=True))

    assert result.returncode != 0
    assert "cost cap" in result.stderr
