"""Paid retrieval calls stop at the same boundary in the lab and optimizer."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from kb_arena.benchmark import optimizer, retriever_lab, runner
from kb_arena.chatbot.router import IntentRouter
from kb_arena.llm.client import CostCapReachedError, CostMeter, LLMClient, LLMResponse, _cost_meter
from kb_arena.models.benchmark import GroundTruth, Question
from kb_arena.models.retrieval import RetrievalTrace
from kb_arena.settings import settings
from kb_arena.strategies.agentic import AgenticStrategy
from kb_arena.strategies.base import AnswerResult
from kb_arena.strategies.quantum.qiss import QISSStrategy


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


async def test_lab_skips_unmarked_judges_and_streamed_answers(monkeypatch):
    client = object.__new__(LLMClient)
    call = AsyncMock(side_effect=AssertionError("Provider called in retrieval-only mode"))
    monkeypatch.setattr(LLMClient, "_call", call)
    with retriever_lab._PatchLLMClient():
        assert (await client.judge("answer", "ref", "judge")).text == ""
        assert [item async for item in client.stream("q", "c", "answer")] == []
        assert [item async for item in client.stream("q", "c", "answer", True)] == [
            LLMResponse(text="")
        ]
    call.assert_not_awaited()


async def test_retrieval_purpose_judge_charges_and_stops_at_the_cap(monkeypatch):
    meter = CostMeter(cap=0.01)
    token = _cost_meter.set(meter)
    call = AsyncMock(return_value=LLMResponse(text="{}", cost_usd=0.01))
    monkeypatch.setattr(LLMClient, "_call", call)
    client = object.__new__(LLMClient)
    try:
        with retriever_lab._PatchLLMClient():
            await client.judge("answer", "ref", "judge", purpose="retrieval")
            with pytest.raises(CostCapReachedError):
                await client.judge("answer", "ref", "judge", purpose="retrieval")
    finally:
        _cost_meter.reset(token)
    assert meter.spent == pytest.approx(0.01)
    call.assert_awaited_once()


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("generate", ("q", "c", "s")),
        ("judge", ("a", "r", "s")),
        ("classify", ("q", "s")),
        ("extract", ("t", "s")),
    ],
)
async def test_invalid_purpose_stops_before_the_provider(monkeypatch, method, args):
    call = AsyncMock(side_effect=AssertionError("Invalid model call reached the provider"))
    monkeypatch.setattr(LLMClient, "_call", call)
    with retriever_lab._PatchLLMClient(), pytest.raises(ValueError, match="purpose"):
        await getattr(object.__new__(LLMClient), method)(*args, purpose="retreival")
    call.assert_not_awaited()


@pytest.mark.parametrize(
    "reply",
    ["unavailable", "{}", '{"enough": "false"}', '{"enough": false, "refined_query": " "}'],
)
async def test_agentic_lab_refuses_an_invalid_judge_reply(monkeypatch, reply):
    call = AsyncMock(return_value=LLMResponse(text=reply, cost_usd=0.01))
    monkeypatch.setattr(LLMClient, "_call", call)
    strategy = AgenticStrategy(llm_client=object.__new__(LLMClient))
    monkeypatch.setattr(strategy, "_retrieve", AsyncMock(return_value=[]))
    with (
        retriever_lab._PatchLLMClient(),
        pytest.raises(retriever_lab.RetrievalExecutionError, match="invalid verdict") as error,
    ):
        await retriever_lab._retrieve_only(strategy, "question", 5)
    assert error.value.retrieval_cost_usd == pytest.approx(0.01)


async def test_qiss_lab_refuses_an_empty_rewrite(monkeypatch):
    monkeypatch.setattr(settings, "qiss_decompose", True)
    monkeypatch.setattr(LLMClient, "_call", AsyncMock(return_value=LLMResponse(text=" - ")))
    strategy = QISSStrategy(llm_client=object.__new__(LLMClient))
    with retriever_lab._PatchLLMClient(), pytest.raises(ValueError, match="no usable"):
        await strategy._maybe_decompose("question")
    assert await strategy._maybe_decompose("question") == ["question"]
    monkeypatch.setattr(LLMClient, "_call", AsyncMock(return_value=LLMResponse(text="IAM")))
    with retriever_lab._PatchLLMClient():
        assert await strategy._maybe_decompose("IAM") == ["IAM"]


def test_sequential_paid_calls_stop_at_the_decimal_cap():
    meter = CostMeter(cap=0.10)
    for _ in range(10):
        assert not meter.full
        meter.spent += 0.01
    assert meter.full
