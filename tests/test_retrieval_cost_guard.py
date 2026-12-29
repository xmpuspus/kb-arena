"""Paid retrieval calls stop at the same boundary in the lab and optimizer."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from kb_arena.benchmark import optimizer, retriever_lab, runner
from kb_arena.chatbot.router import IntentRouter
from kb_arena.llm.client import CostMeter, LLMClient, LLMResponse, _cost_meter
from kb_arena.models.benchmark import GroundTruth, Question
from kb_arena.models.retrieval import RetrievalTrace
from kb_arena.settings import settings
from kb_arena.strategies.base import AnswerResult


class TwoCalls:
    name = "bm25"

    async def query(self, question, top_k, corpus="all"):
        client = object.__new__(LLMClient)
        await client.generate(question, "", "rewrite", purpose="retrieval")
        await client.extract(question, "extract terms", purpose="retrieval")
        return AnswerResult(answer="", strategy=self.name, retrieval=RetrievalTrace(query=question))


@pytest.mark.parametrize("entry_point", ["lab", "optimize"])
async def test_cap_blocks_second_call_within_the_only_question(monkeypatch, tmp_path, entry_point):
    call = AsyncMock(return_value=LLMResponse(text="rewrite", input_tokens=5, cost_usd=0.01))
    monkeypatch.setattr(LLMClient, "_call", call)
    monkeypatch.setattr(settings, "benchmark_cost_cap_usd", 0.01)
    monkeypatch.setattr(settings, "results_path", str(tmp_path))
    questions = [
        Question(
            id="q1",
            tier=1,
            hops=1,
            type="factoid",
            question="How do I update billing?",
            ground_truth=GroundTruth(answer="From settings.", source_refs=["billing"]),
        )
    ]
    if entry_point == "lab":
        monkeypatch.setattr(runner, "_load_strategies", lambda _: [TwoCalls()])
        monkeypatch.setattr(retriever_lab, "load_questions", lambda *args, **kwargs: questions)
        exit_code = await retriever_lab.run_retriever_lab("demo", "bm25")
        report = json.loads(next(tmp_path.glob("run_*/retriever_lab.json")).read_text())
        [row] = report["questions"]
        assert row["retrieval_tokens"] == 5
        assert row["retrieval_cost_usd"] == pytest.approx(0.01)
        assert row["execution_error"]["type"] == "CostCapReachedError"
    else:
        monkeypatch.setattr("kb_arena.strategies.get_strategy", lambda _: TwoCalls())
        monkeypatch.setattr(optimizer, "load_questions", lambda _: questions)
        monkeypatch.setattr(optimizer, "load_documents", lambda *args, **kwargs: [])
        exit_code = await optimizer.run_optimize("demo", "bm25", top_ks=[5], out_dir=str(tmp_path))
        report = json.loads((tmp_path / "optimize.json").read_text())
        assert report["strategies"] == {}
    call.assert_awaited_once()
    assert exit_code == 1
    assert report["stopped_by_cost_cap"] is True
    assert report["retrieval_cost_usd"] == pytest.approx(0.01)


async def test_parallel_calls_started_before_the_cap_report_all_spend(monkeypatch):
    ready = asyncio.Event()
    started = 0

    async def fake_call(*args, **kwargs):
        nonlocal started
        started += 1
        if started == 2:
            ready.set()
        await ready.wait()
        return LLMResponse(text="rewritten", cost_usd=0.01)

    monkeypatch.setattr(LLMClient, "_call", fake_call)
    client = object.__new__(LLMClient)

    class Parallel(TwoCalls):
        async def query(self, question, top_k, corpus="all"):
            await asyncio.gather(
                client.generate(question, "", "rewrite", purpose="retrieval"),
                client.extract(question, "extract terms", purpose="retrieval"),
            )
            return AnswerResult(
                answer="", strategy=self.name, retrieval=RetrievalTrace(query=question)
            )

    meter = CostMeter(cap=0.01)
    token = _cost_meter.set(meter)
    try:
        trace = await asyncio.wait_for(retriever_lab._retrieve_only(Parallel(), "q", 5), timeout=2)
    finally:
        _cost_meter.reset(token)
    assert trace.retrieval_cost_usd == pytest.approx(0.02)
    assert meter.spent == pytest.approx(0.02)
    assert not meter.stopped


@pytest.mark.parametrize("reply", ["", "unsupported", "factoid or relational"])
async def test_router_refuses_an_invalid_class_in_a_retrieval_run(monkeypatch, reply):
    monkeypatch.setattr(LLMClient, "_call", AsyncMock(return_value=LLMResponse(text=reply)))
    router = IntentRouter(llm=object.__new__(LLMClient))

    with (
        retriever_lab._PatchLLMClient(),
        pytest.raises(ValueError, match="allowed retrieval class"),
    ):
        await router.classify("Lambda memory ceiling")

    assert await router.classify("Lambda memory ceiling") == "factoid"
