"""Optimizer orchestration — run_optimize and the dry-run planner.

Execution seams (document load, question load, per-trial scoring) are
monkeypatched so the loop is exercised with zero ChromaDB/Neo4j/network I/O.
"""

from __future__ import annotations

import json

import pytest

from kb_arena.benchmark import optimizer as opt
from kb_arena.models.benchmark import GroundTruth


class _Q:
    def __init__(self, qid):
        self.id = qid
        self.question = f"q-{qid}"
        self.expected_chunks = []
        self.ground_truth = GroundTruth(answer="a", source_refs=["doc"])


@pytest.fixture
def patched(monkeypatch, tmp_path):
    monkeypatch.setattr(opt, "load_documents", lambda corpus, **kwargs: ["doc"])
    monkeypatch.setattr(opt, "load_questions", lambda corpus: [_Q(1), _Q(2)])

    # Score: top_k=10 is best for naive_vector, baseline (top_k=5) mid, top_k=3 worst.
    async def fake_score(strategy, cfg, documents, questions, metric, baseline, corpus="all"):
        from kb_arena.benchmark.optimizer import TrialResult

        table = {3: 0.20, 5: 0.40, 10: 0.62}
        per_q = [table.get(cfg.top_k, 0.10)] * len(questions)
        return TrialResult(
            cfg=cfg, per_question_scores=per_q, per_question_latency_ms=[10.0] * len(questions)
        )

    monkeypatch.setattr(opt, "_score_trial", fake_score)
    return tmp_path


@pytest.mark.asyncio
async def test_run_optimize_writes_report_with_best_and_delta(patched):
    code = await opt.run_optimize(
        "aws-compute",
        "naive_vector",
        top_ks=[3, 5, 10],
        chunk_sizes=[],
        embedding_providers=[],
        reranker_backends=[],
        metric="ndcg",
        out_dir=str(patched),
    )
    assert code == 0
    report = json.loads((patched / "optimize.json").read_text())
    nv = report["strategies"]["naive_vector"]
    assert nv["best_config"]["top_k"] == 10
    assert nv["best_score"] == 0.62
    assert nv["baseline_score"] == 0.40
    assert round(nv["delta"], 4) == 0.22
    assert nv["improved"] is True


@pytest.mark.asyncio
async def test_run_optimize_auto_uses_development_split_and_records_it(patched, monkeypatch):
    development = _Q(1)
    development.split = "development"
    holdout = _Q(2)
    holdout.split = "holdout"
    monkeypatch.setattr(opt, "load_questions", lambda corpus: [development, holdout])

    code = await opt.run_optimize(
        "aws-compute",
        "naive_vector",
        top_ks=[5],
        out_dir=str(patched),
    )

    assert code == 0
    report = json.loads((patched / "optimize.json").read_text())
    assert report["question_split"] == "development"


@pytest.mark.asyncio
async def test_run_optimize_aborts_without_report_on_trial_failure(patched, monkeypatch, capsys):
    async def fail_trial(*args, **kwargs):
        raise opt.OptimizationTrialError("retrieval backend unavailable")

    monkeypatch.setattr(opt, "_score_trial", fail_trial)

    code = await opt.run_optimize(
        "aws-compute",
        "naive_vector",
        top_ks=[5],
        out_dir=str(patched),
    )

    assert code == 1
    assert not (patched / "optimize.json").exists()
    assert "No recommendation report was written" in capsys.readouterr().out


@pytest.mark.parametrize("include_scored", [True, False])
async def test_optimizer_excludes_questions_without_ground_truth(
    patched, monkeypatch, include_scored
):
    unscored = _Q(1)
    unscored.ground_truth.source_refs = []
    questions = [unscored, _Q(2)] if include_scored else [unscored]
    monkeypatch.setattr(opt, "load_questions", lambda corpus: questions)
    seen = []

    async def score(strategy, cfg, documents, questions, metric, baseline, corpus="all"):
        seen.extend(q.id for q in questions)
        return opt.TrialResult(cfg=cfg, per_question_scores=[0.7], per_question_latency_ms=[10.0])

    monkeypatch.setattr(opt, "_score_trial", score)
    code = await opt.run_optimize("demo", "bm25", top_ks=[5], out_dir=str(patched))

    assert seen == ([2] if include_scored else [])
    assert code == (0 if include_scored else 1)
    assert (patched / "optimize.json").exists() == include_scored


@pytest.mark.asyncio
async def test_dry_run_plans_without_scoring(monkeypatch, tmp_path):
    monkeypatch.setattr(opt, "load_documents", lambda corpus, **kwargs: ["doc"])
    monkeypatch.setattr(opt, "load_questions", lambda corpus: [_Q(1)])

    called = False

    async def boom(*a, **k):
        nonlocal called
        called = True
        return 0.0

    monkeypatch.setattr(opt, "_score_trial", boom)

    plan = opt.plan_optimize(
        ["naive_vector", "bm25"],
        top_ks=[3, 5, 10],
        chunk_sizes=[256, 512],
        embedding_providers=["openai", "bge"],
        reranker_backends=[],
        method="grid",
        max_trials=0,
    )
    assert called is False
    by_strategy = {p["strategy"]: p for p in plan}
    # bm25 sweeps only top_k -> 3 trials, ZERO rebuilds (top_k is query-time;
    # all trials match the persistent index's config on rebuild dims).
    assert by_strategy["bm25"]["n_trials"] == 3
    assert by_strategy["bm25"]["n_rebuilds"] == 0
    # naive_vector: 3 top_k x 2 chunk x 2 emb = 12 trials. Baseline matches
    # 3 of them (one per top_k value, at chunk=512, emb=openai). 12-3=9 rebuilds.
    assert by_strategy["naive_vector"]["n_trials"] == 12
    assert by_strategy["naive_vector"]["n_rebuilds"] == 9

    llm_built_plan = opt.plan_optimize(
        ["qna_pairs", "raptor"],
        top_ks=[3, 5, 10],
        chunk_sizes=[256, 512],
        embedding_providers=["openai", "bge"],
        reranker_backends=[],
    )
    assert all(item["dims"] == ["top_k"] for item in llm_built_plan)
    assert all(item["n_rebuilds"] == 0 for item in llm_built_plan)


@pytest.mark.asyncio
async def test_run_optimize_dry_run_returns_zero_and_skips_scoring(patched, capsys):
    code = await opt.run_optimize(
        "aws-compute",
        "naive_vector",
        top_ks=[3, 5],
        chunk_sizes=[],
        embedding_providers=[],
        reranker_backends=[],
        dry_run=True,
        out_dir=str(patched),
    )
    assert code == 0
    assert not (patched / "optimize.json").exists()
