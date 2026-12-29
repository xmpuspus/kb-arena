"""Retriever Lab scoring, model usage, and answer-generation regressions."""

from __future__ import annotations

import asyncio
import importlib
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from kb_arena.benchmark import retriever_lab, runner
from kb_arena.benchmark.ir_metrics import compute_all
from kb_arena.benchmark.reporter import _build_markdown
from kb_arena.benchmark.retriever_lab import _PatchLLMClient
from kb_arena.llm.client import LLMClient, LLMResponse
from kb_arena.models.benchmark import (
    AnswerRecord,
    BenchmarkResult,
    GroundTruth,
    Question,
    Score,
)
from kb_arena.models.retrieval import RetrievalTrace, RetrievedChunk
from kb_arena.settings import settings
from kb_arena.strategies import STRATEGY_REGISTRY
from kb_arena.strategies.base import AnswerResult
from kb_arena.strategies.http_retriever import HTTPRetrieverStrategy, RetrievedChunkPayload


def _question(qid: str, expected: list[str]) -> Question:
    return Question(
        id=qid,
        tier=1,
        type="factoid",
        hops=1,
        question=f"q for {qid}",
        ground_truth=GroundTruth(answer="a", source_refs=expected),
    )


def _retrieved(chunk_ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=cid,
            doc_id=cid.split("::", 1)[0],
            content="x",
            score=1.0,
            rank=i + 1,
            source_strategy="fake",
        )
        for i, cid in enumerate(chunk_ids)
    ]


def test_compute_all_doc_level_match_for_aws_style_refs():
    """ground_truth.source_refs uses doc paths; doc-level fallback should match."""
    retrieved = _retrieved(["lambda/welcome::s1::0", "ec2/instance::s1::0"])
    # Simulate runner contract: expected_chunks empty, expected_doc_ids from source_refs
    metrics = compute_all(
        retrieved=retrieved,
        expected_ids=set(),
        k=5,
        expected_doc_ids={"lambda/welcome", "s3/welcome"},
    )
    assert metrics.fallback_doc_level is True
    # Wait — chunk_id has doc path embedded but doc_id was set to the prefix split
    # Verify that doc1 actually matched
    assert metrics.recall_at_k == 0.5  # 1 of 2 expected docs surfaced


def test_reporter_renders_ir_table_when_metrics_populated():
    bench = BenchmarkResult(
        corpus="test",
        strategy="vec",
        records=[
            AnswerRecord(question_id="q1", strategy="vec", answer="a", score=Score(accuracy=0.8))
        ],
        mean_recall_at_k=0.65,
        mean_precision_at_k=0.4,
        mean_hit_at_k=0.9,
        mean_mrr=0.55,
        mean_ndcg_at_k=0.62,
        ir_top_k=5,
    )
    md = _build_markdown([bench])
    assert "Retrieval Quality (top-5)" in md
    assert "Recall@5" in md
    assert "65.0%" in md
    assert "0.550" in md  # MRR
    assert "0.620" in md  # NDCG


def test_reporter_skips_ir_table_when_metrics_zero():
    bench = BenchmarkResult(
        corpus="test",
        strategy="vec",
        records=[
            AnswerRecord(question_id="q1", strategy="vec", answer="a", score=Score(accuracy=0.8))
        ],
    )
    md = _build_markdown([bench])
    assert "Retrieval Quality" not in md


@pytest.mark.asyncio
async def test_runner_attaches_retrieval_metrics(monkeypatch, tmp_path):
    """End-to-end: _run_one populates AnswerRecord.retrieval_metrics."""
    from kb_arena.benchmark.runner import _run_one

    fake_strategy = AsyncMock()
    fake_strategy.name = "fake"
    fake_strategy.query = AsyncMock(
        return_value=AnswerResult(
            answer="answer",
            sources=["doc1"],
            retrieval=RetrievalTrace(
                query="q",
                top_k=5,
                retrieved=_retrieved(["doc1::s1::0", "doc1::s1::1"]),
            ),
            strategy="fake",
        )
    )

    fake_llm = AsyncMock()
    # evaluate() uses LLM judge - mock it to avoid real call
    evaluate_mock = AsyncMock(return_value=Score(accuracy=1.0, faithfulness=1.0))
    monkeypatch.setattr("kb_arena.benchmark.runner.evaluate", evaluate_mock)

    import asyncio as _aio

    sem = _aio.Semaphore(1)
    record = await _run_one(
        fake_strategy,
        question_id="q1",
        question_text="test q",
        ground_truth=GroundTruth(answer="a", source_refs=["doc1"]),
        constraints=None,
        expected_chunks=["doc1::s1::0"],
        llm=fake_llm,
        semaphore=sem,
        top_k=5,
        reference_free=True,
    )

    assert record.retrieval_metrics is not None
    assert record.retrieval_metrics.k == 5
    # Expected chunk-level: ["doc1::s1::0"] — retrieved at rank 1
    assert record.retrieval_metrics.recall_at_k == 1.0
    assert record.retrieval_metrics.hit_at_k == 1
    assert record.retrieval_metrics.mrr == 1.0
    assert evaluate_mock.await_args.kwargs["context_chunks"] == ["x", "x"]
    assert evaluate_mock.await_args.kwargs["reference_free"] is True


def _scoring_question(qid, refs, chunks=()):
    return SimpleNamespace(
        id=qid,
        question=qid,
        tier=1,
        expected_chunks=list(chunks),
        ground_truth=SimpleNamespace(source_refs=refs),
    )


class _Retriever:
    name = "bm25"

    async def query(self, question, top_k, corpus="all"):
        return AnswerResult(
            answer="",
            strategy=self.name,
            retrieval=RetrievalTrace(
                query=question,
                top_k=top_k,
                retrieved=[
                    RetrievedChunk(
                        chunk_id="doc::section::0",
                        doc_id="doc",
                        content="passage",
                        rank=1,
                        source_strategy=self.name,
                    )
                ],
            ),
        )


@pytest.mark.asyncio
async def test_unscored_questions_are_excluded_from_tiers_ci_and_ceiling(monkeypatch, tmp_path):
    questions = [
        _scoring_question("chunk", [], ["doc::section::0"]),
        _scoring_question("section", ["doc::section"]),
        _scoring_question("document", ["doc"]),
        _scoring_question("unscored", []),
    ]
    monkeypatch.setattr(retriever_lab, "load_questions", lambda corpus, split="": questions)
    monkeypatch.setattr(runner, "_load_strategies", lambda _: [_Retriever()])
    monkeypatch.setattr("kb_arena.strategies.get_strategy", lambda _: _Retriever())
    monkeypatch.setattr(settings, "results_path", str(tmp_path))

    code = await retriever_lab.run_retriever_lab(corpus="test", ceiling_k=20)

    assert code == 0
    data = json.loads(next(tmp_path.glob("run_*/retriever_lab.json")).read_text())
    summary = data["corpora"]["test"]["bm25"]
    assert summary["questions"] == summary["by_tier"]["1"]["questions"] == 3
    assert summary["unscored"] == 1
    assert summary["ci_recall_at_k"] == [1.0, 1.0]
    assert all(v == 1.0 for key, v in summary.items() if key.startswith("mean_"))
    assert data["retrieval_ceiling"]["test"]["questions"] == 3
    rows = {r["question_id"]: r for r in data["questions"]}
    assert {qid: row["match_level"] for qid, row in rows.items()} == {qid: qid for qid in rows}
    assert rows["section"]["retrieved"][0]["is_hit"] is True
    assert rows["section"]["retrieved"][0]["match"] == "parent"
    assert rows["unscored"]["recall_at_k"] is None
    assert rows["section"]["retrieval_tokens"] == 0
    assert rows["section"]["retrieval_cost_usd"] == 0.0
    from kb_arena.benchmark.manifest import question_ids_fingerprint
    from kb_arena.benchmark.result_schema import read_lab_run

    manifest = data["manifests"]["test"]
    assert manifest["question_ids_fingerprint"] == question_ids_fingerprint(rows)
    assert manifest["scored_question_ids_fingerprint"] == question_ids_fingerprint(
        ["document", "section", "chunk"]
    )
    record = read_lab_run(data).results[0]
    assert record.row_count == 3
    assert record.proven


def test_empty_summaries_have_no_numeric_mean_or_confidence_interval():
    summary = retriever_lab._summarize_with_tiers([])
    assert all(v is None for key, v in summary.items() if key.startswith(("mean_", "ci_")))


@pytest.mark.asyncio
async def test_failed_retrieval_records_keep_the_question_match_level(monkeypatch, tmp_path):
    class FailingRetriever(_Retriever):
        async def query(self, question, top_k, corpus="all"):
            raise RuntimeError("retrieval failed")

    questions = [_scoring_question("failed", ["doc::section"])]
    monkeypatch.setattr(retriever_lab, "load_questions", lambda corpus, split="": questions)
    monkeypatch.setattr(runner, "_load_strategies", lambda _: [FailingRetriever()])
    monkeypatch.setattr(settings, "results_path", str(tmp_path))

    code = await retriever_lab.run_retriever_lab(corpus="test")

    assert code == 1
    data = json.loads(next(tmp_path.glob("run_*/retriever_lab.json")).read_text())
    assert data["questions"][0]["match_level"] == "section"
    assert data["questions"][0]["execution_error"]["type"] == "RuntimeError"
    assert "recall_at_k" not in data["questions"][0]
    assert data["corpora"]["test"]["bm25"]["questions"] == 0


@pytest.mark.asyncio
async def test_live_progress_excludes_unscored_questions_before_the_summary(monkeypatch, tmp_path):
    questions = [
        _scoring_question("scored", ["doc::section"]),
        _scoring_question("unscored", []),
    ]
    monkeypatch.setattr(retriever_lab, "load_questions", lambda corpus, split="": questions)
    monkeypatch.setattr(runner, "_load_strategies", lambda _: [_Retriever()])
    monkeypatch.setattr(settings, "results_path", str(tmp_path))
    monkeypatch.setattr(retriever_lab.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(retriever_lab, "Live", MagicMock())
    observations = []
    build_table = retriever_lab._build_table

    def observe_table(title, top_k, strategies, rows):
        metrics = rows["bm25"]
        observations.append((len(metrics), [m.recall_at_k for m in metrics]))
        return build_table(title, top_k, strategies, rows)

    monkeypatch.setattr(retriever_lab, "_build_table", observe_table)

    code = await retriever_lab.run_retriever_lab(corpus="test")

    assert code == 0
    assert (1, [1.0]) in observations
    assert all(count <= 1 for count, _ in observations)
    assert all(recall == 1.0 for _, recalls in observations for recall in recalls)


@pytest.mark.parametrize("field", ["retrieval_tokens", "retrieval_cost_usd"])
def test_retrieval_usage_cannot_be_negative(field):
    with pytest.raises(ValidationError):
        RetrievalTrace(query="q", **{field: -1})


@pytest.mark.asyncio
async def test_plugin_trace_usage_survives_without_llm_client():
    class PluginRetriever(_Retriever):
        async def query(self, question, top_k, corpus="all"):
            result = await super().query(question, top_k, corpus)
            result.retrieval.retrieval_tokens = 15
            result.retrieval.retrieval_cost_usd = 0.001
            return result

    with retriever_lab._PatchLLMClient():
        trace = await retriever_lab._retrieve_only(PluginRetriever(), "q", 5)

    assert trace.retrieval_tokens == 15
    assert trace.retrieval_cost_usd == 0.001


@pytest.mark.asyncio
async def test_retrieval_usage_is_per_question_and_includes_parallel_subcalls(monkeypatch):
    async def fake_call(self, model_key, system, user, **kwargs):
        await asyncio.sleep(0)
        count = 2 if "two" in user else 1
        return LLMResponse(
            text="factoid", input_tokens=count, output_tokens=count, cost_usd=count / 1000
        )

    monkeypatch.setattr(LLMClient, "_call", fake_call)
    llm = object.__new__(LLMClient)

    class ModelRetriever(_Retriever):
        async def query(self, question, top_k, corpus="all"):
            await asyncio.gather(
                llm.generate(question, "", "rewrite", purpose="retrieval"),
                llm.extract(question, "extract query entities", purpose="retrieval"),
                llm.classify(question, "route query", purpose="retrieval"),
            )
            await llm.generate(question, "passage", "answer", purpose="answer")
            return await super().query(question, top_k, corpus)

    with retriever_lab._PatchLLMClient():
        one, two = await asyncio.gather(
            retriever_lab._retrieve_only(ModelRetriever(), "one", 5),
            retriever_lab._retrieve_only(ModelRetriever(), "two", 5),
        )
    assert one.retrieval_tokens == 6
    assert two.retrieval_tokens == 12
    assert one.retrieval_cost_usd == pytest.approx(0.003)
    assert two.retrieval_cost_usd == pytest.approx(0.006)
    from kb_arena.llm.client import _retrieval_usage

    assert _retrieval_usage.get() is None
    with retriever_lab._PatchLLMClient():
        sequential = await retriever_lab._retrieve_only(ModelRetriever(), "one", 5)
    assert sequential.retrieval_tokens == 6
    assert _retrieval_usage.get() is None


@pytest.mark.asyncio
async def test_unmarked_generate_is_skipped_in_retrieval_only_mode(monkeypatch):
    call = AsyncMock(side_effect=AssertionError("an unmarked call reached the provider"))
    monkeypatch.setattr(LLMClient, "_call", call)
    client = object.__new__(LLMClient)

    with _PatchLLMClient():
        response = await client.generate(query="q", context="passage", system_prompt="answer")

    assert response.text == ""
    assert response.total_tokens == 0
    assert response.cost_usd == 0.0
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieval_index_summaries_and_navigation_keep_their_model_calls(monkeypatch):
    from kb_arena.strategies.pageindex import TreeNode, _beam_traverse, _generate_summaries
    from kb_arena.strategies.raptor import RaptorStrategy

    call = AsyncMock(
        return_value=LLMResponse(text="1", input_tokens=10, output_tokens=5, cost_usd=0.001)
    )
    monkeypatch.setattr(LLMClient, "_call", call)
    client = object.__new__(LLMClient)
    raptor = RaptorStrategy()
    raptor._llm = client
    leaf = TreeNode(id="leaf", title="Leaf", content="passage " * 20, level=2)
    root = TreeNode(id="root", title="Root", children=[leaf], level=1)

    with _PatchLLMClient():
        summary = await raptor._summarize_cluster(["passage"])
        calls = await _generate_summaries(root, client)
        leaves, cost = await _beam_traverse([root], "question", client, 1, 2)

    assert summary == root.summary == leaf.summary == "1"
    assert calls == 2
    assert leaves == [leaf]
    assert cost == pytest.approx(0.001)
    assert call.await_count == 4


@pytest.mark.asyncio
async def test_qiss_decomposition_runs_and_is_counted_in_the_lab(monkeypatch):
    call = AsyncMock(
        return_value=LLMResponse(
            text="first subquery\nsecond subquery", input_tokens=10, output_tokens=5, cost_usd=0.001
        )
    )
    monkeypatch.setattr(LLMClient, "_call", call)
    strategy = _strategy("qiss", monkeypatch)
    strategy._llm = object.__new__(LLMClient)
    monkeypatch.setattr(settings, "qiss_decompose", True)

    with _PatchLLMClient():
        trace = await retriever_lab._retrieve_only(strategy, "multi-hop question", 1)

    assert trace.retrieved
    assert trace.retrieval_tokens == 15
    assert trace.retrieval_cost_usd == pytest.approx(0.001)
    call.assert_awaited_once()


ROW = {
    "ids": [["doc::section::0"]],
    "documents": [["documentation passage"]],
    "metadatas": [
        [
            {
                "source_id": "doc",
                "chunk_id": "doc::section::0",
                "answer": "stored answer",
                "document_family": "doc",
                "version": 1,
                "effective_date": "2025-01-01",
            }
        ]
    ],
    "distances": [[0.1]],
}


def _candidate():
    return AnswerResult(
        answer="",
        strategy="naive_vector",
        retrieval=RetrievalTrace(
            query="q",
            retrieved=[
                RetrievedChunk(
                    chunk_id="doc::section::0",
                    doc_id="doc",
                    content="documentation passage",
                    rank=1,
                    source_strategy="naive_vector",
                    score=0.9,
                )
            ],
        ),
    )


def _strategy(name, monkeypatch):
    if name == "http_retriever":
        strategy = HTTPRetrieverStrategy("https://retriever.example/query")
        monkeypatch.setattr(
            strategy,
            "_fetch_chunks",
            lambda *args: [
                RetrievedChunkPayload(
                    chunk_id="doc::section::0",
                    source_doc_id="doc",
                    source_section_id="section",
                    content="documentation passage",
                )
            ],
        )
        return strategy

    strategy = STRATEGY_REGISTRY[name]()
    module = importlib.import_module(type(strategy).__module__)
    if name in {"naive_vector", "contextual_vector", "qna_pairs", "metadata_filtered", "temporal"}:
        monkeypatch.setattr(strategy, "_get_collection", lambda: object())
        monkeypatch.setattr(module, "query_in_thread", AsyncMock(return_value=ROW))
    elif name == "bm25":
        strategy._activate_index(
            {
                "texts": ["documentation passage"],
                "sources": ["doc"],
                "chunk_ids": ["doc::section::0"],
            },
            "all",
        )
    elif name == "splade":
        strategy._activate_index(
            ["documentation passage"], ["doc"], ["doc::section::0"], [{1: 1.0}], "all"
        )
        strategy._encoder = SimpleNamespace(encode=lambda texts: [{1: 1.0} for _ in texts])
    elif name == "raptor":
        collection = MagicMock()
        collection.count.return_value = 1
        collection.query.return_value = ROW
        monkeypatch.setattr(strategy, "_get_collection", lambda level: collection)
    elif name in {"knowledge_graph", "lightrag"}:
        strategy._driver = object()
        records = [
            {
                "name": "Doc",
                "fqn": "doc",
                "type": "Component",
                "description": "passage",
                "source_doc_id": "doc",
                "source_section_id": "section",
                "score": 0.9,
            }
        ]
        strategy._run_cypher = AsyncMock(return_value=records)
        if name == "lightrag":
            strategy._local_retrieval = AsyncMock(return_value=records)
            strategy._global_retrieval = AsyncMock(return_value=records)
    elif name == "hybrid":
        strategy._classify = AsyncMock(return_value="procedural")
        strategy._vector_strategy = SimpleNamespace(
            query=AsyncMock(side_effect=lambda *a, **k: _candidate())
        )
        strategy._graph_strategy = SimpleNamespace(
            query=AsyncMock(side_effect=lambda *a, **k: _candidate())
        )
    elif name == "pageindex":
        leaf = module.TreeNode(
            id="section", title="Doc", level=2, content="passage", source_doc="doc"
        )
        monkeypatch.setattr(
            strategy, "_load_all_trees", lambda: [SimpleNamespace(documents=[leaf])]
        )
        monkeypatch.setattr(module, "_beam_traverse", AsyncMock(return_value=([leaf], 0.0)))
    else:
        strategy._base.query = AsyncMock(side_effect=lambda *a, **k: _candidate())
        if name == "rerank_vector":
            strategy._reranker = SimpleNamespace(score=lambda q, texts: [0.9] * len(texts))
        elif name == "late_interaction":
            strategy._encoder = SimpleNamespace(
                encode=lambda texts: [np.array([[1.0, 0.0]]) for _ in texts]
            )
        else:
            strategy._embed_fn = lambda texts: [[1.0, 0.0] for _ in texts]
            if name == "qiss":
                monkeypatch.setattr(settings, "qiss_decompose", False)
            else:
                monkeypatch.setattr(module, "amplitude_encode", lambda x, dim: (x, 1.0))
                monkeypatch.setattr(
                    module, "swap_test_fidelities", lambda q, ds, **kw: np.ones(len(ds))
                )
    return strategy


@pytest.mark.asyncio
@pytest.mark.parametrize("lab", [True, False], ids=["lab", "answer"])
@pytest.mark.parametrize(
    "name",
    [
        "naive_vector",
        "contextual_vector",
        "qna_pairs",
        "metadata_filtered",
        "temporal",
        "bm25",
        "splade",
        "raptor",
        "knowledge_graph",
        "lightrag",
        "hybrid",
        "pageindex",
        "rerank_vector",
        "late_interaction",
        "qiss",
        "sqr",
        "http_retriever",
    ],
)
async def test_answer_generation_is_skipped_only_inside_the_lab(name, lab, monkeypatch):
    calls = []

    async def fake_call(self, *args, **kwargs):
        calls.append(args)
        return LLMResponse(text="final answer", input_tokens=3, output_tokens=2, cost_usd=0.001)

    monkeypatch.setattr(LLMClient, "_call", fake_call)
    strategy = _strategy(name, monkeypatch)
    strategy._llm = object.__new__(LLMClient)
    # Direct query also covers PageIndex's answer site while _retrieve_only
    # continues refusing its model-driven traversal.
    with _PatchLLMClient() if lab else nullcontext():
        result = await strategy.query("What is the documentation?", top_k=1)

    assert result.retrieval.retrieved
    assert result.answer == ("" if lab else "final answer")
    assert len(calls) == (0 if lab else 1)
